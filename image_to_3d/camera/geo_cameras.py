"""Camera of each view from a feed-forward 3D geometry model — VGGT or MapAnything (run with the
geometry environment: runtime/envs/geo/bin/python).

usage: geo_cameras.py <model> <views_dir> <out.json> [view files ...]
       geo_cameras.py <model> <views_dir> --each <out_dir> <view files ...>   each view on its own (the model loaded once):
                                                                             <out_dir>/<view>.json (+ _geo.npz) per view
  model   vggt (VGGT-1B-Commercial) | mapanything     (default views: view00_azim000.png view01_azim090.png)
env:    DEVICE (cuda | cpu, default cuda when free)

Licences (checked 2026-10-04 against each repository's LICENSE): vggt = facebook/VGGT-1B-Commercial only (VGGT License:
commercial use allowed except military; gated, application form — the non-commercial facebook/VGGT-1B is not used);
mapanything = facebook/map-anything-apache (Apache 2.0). The non-commercial comparison models (VGGT-1B, MASt3R, DUSt3R)
were taken out 10-18.

Out: per view its camera-to-world rotation in the first view's camera frame (OpenCV axes: x right, y down, z forward),
as yaw (about the image's vertical), pitch (about its horizontal) and roll (about the line of sight) in degrees, and
the horizontal field of view the model reads. A perfect turnaround pair is yaw ±90, pitch 0, roll 0.
"""
import json
import os
import sys
import time

import numpy as np

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from image_to_3d import paths as i3d_paths  # noqa: E402  (the models' fp16 copies, 11-02; `paths` is the image list here)

# no autocast weight cache (10-15 VRAM): the models run bf16 autocast over fp32 weights and the cache keeps a bf16 copy
# of every weight beside them — MapAnything peaked at 7.65 GB with it; uncached each layer's copy is made for its op and
# dropped (the same casts, the same results)
torch.set_autocast_cache_enabled(False)

_MODELS = {}       # loaded once per process (--each: several views, one load)


def euler(R):
    """Camera-to-reference rotation → (yaw about y, pitch about x, roll about z) in degrees, R = Ry Rx Rz."""
    yaw = np.degrees(np.arctan2(R[0, 2], R[2, 2]))
    pitch = np.degrees(np.arcsin(-np.clip(R[1, 2], -1, 1)))
    roll = np.degrees(np.arctan2(R[1, 0], R[1, 1]))
    return float(yaw), float(pitch), float(roll)


def white(paths, tmp):
    """The views on white (the models read photographs; the transparent background as black reads as a black wall)."""
    out = []
    for p in paths:
        im = Image.open(p).convert('RGBA')
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        q = os.path.join(tmp, os.path.basename(p)[:-4] + '_w.png')
        bg.convert('RGB').save(q)
        out.append(q)
    return out


def run_vggt(paths, dev):
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    # only the commercial checkpoint (2026-10-04, owner's decision): never the non-commercial facebook/VGGT-1B
    try:
        key = ('vggt', dev)
        from image_to_3d import tick
        tick('vggt imports', key='g')
        # VGGT_DTYPE (bf16 | fp32, default bf16 on the GPU): the aggregator's weights themselves in bf16 (10-15: fp32
        # weights under autocast peaked at 7.9 GB on the device; bf16 with the unused track head left out: 5.1 GB,
        # angles within 1.2° and points within 0.1 % of the object of the CPU fp32 run, 160 s → 3 s)
        wdt = torch.bfloat16 if (dev == 'cuda' and os.environ.get('VGGT_DTYPE', 'bf16') == 'bf16') else None
        if key not in _MODELS:
            m_ = i3d_paths.built(lambda: VGGT.from_pretrained(i3d_paths.model('facebook/VGGT-1B-Commercial')))   # (11-18: 25 → 3 s, same weights)
            m_.track_head = None        # (only used with query points, never given here — its weights not carried)
            if wdt:
                # the aggregator's linear and conv weights only (most of the model): its heads run part of their work
                # with autocast off (fp32), and the norms stay fp32 as autocast computes them
                for mod in m_.aggregator.modules():
                    if isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d)):
                        mod.to(wdt)
            _MODELS[key] = m_.to(dev).eval()
        model = _MODELS[key]
    except Exception as e:
        if 'gated' in str(e).lower() or '403' in str(e) or 'GatedRepo' in type(e).__name__:
            raise SystemExit('VGGT-1B-Commercial: access not granted yet on this Hugging Face account (gated, '
                             'application pending) — not falling back to the non-commercial checkpoint')
        raise
    tick('vggt model load (once per process)', key='g')
    imgs = load_and_preprocess_images(paths).to(dev)
    dt = torch.bfloat16 if dev == 'cuda' else torch.float32
    # on the GPU: bf16 autocast as VGGT's own demo, without the autocast weight cache — its bf16 copies of the fp32
    # weights (≈ 2 GB beside 4) overflowed the 8 GB card (2026-10-04); uncached, one layer's copy at a time
    with torch.no_grad(), torch.autocast(device_type=dev, dtype=dt, enabled=dev == 'cuda', cache_enabled=False):
        pred = model(imgs)
    tick(f'vggt inference ({len(paths)} view(s) on {dev})', key='g', sync=dev == 'cuda')
    ext, intr = pose_encoding_to_extri_intri(pred['pose_enc'], imgs.shape[-2:])
    ext, intr = ext[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
    W = imgs.shape[-1]
    cams = []
    for e, k in zip(ext, intr):
        R = e[:3, :3].T                                      # world(= cam 0) from camera
        cams.append(dict(R=R.tolist(), t=(-R @ e[:3, 3]).tolist(), focal=float(k[0, 0]), size=int(W),
                         fov=float(np.degrees(2 * np.arctan(W / 2 / k[0, 0])))))
    conf = pred.get('depth_conf')
    geo = dict(pts=pred['world_points'][0].float().cpu().numpy(), conf=pred['world_points_conf'][0].float().cpu().numpy(),
               img=pred['images'][0].float().permute(0, 2, 3, 1).cpu().numpy() if 'images' in pred else imgs.permute(0, 2, 3, 1).cpu().numpy())
    return cams, {'depth_conf_mean': float(conf.float().mean()) if conf is not None else None, '_geo': geo}


def run_mapanything(paths, dev):
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images
    model = i3d_paths.built(lambda: MapAnything.from_pretrained(i3d_paths.model('facebook/map-anything-apache'))).to(dev).eval()
    views = load_images(paths)
    with torch.no_grad():
        preds = model.infer(views, memory_efficient_inference=True, use_amp=dev == 'cuda', amp_dtype='bf16',
                            apply_mask=True, mask_edges=True)
    P0 = preds[0]['camera_poses'][0].float().cpu().numpy()
    cams = []
    for p in preds:
        P = p['camera_poses'][0].float().cpu().numpy()
        K = p['intrinsics'][0].float().cpu().numpy()
        W = p['img_no_norm'].shape[2]
        Q = np.linalg.inv(P0) @ P
        cams.append(dict(R=Q[:3, :3].tolist(), t=Q[:3, 3].tolist(), focal=float(K[0, 0]), size=int(W),
                         fov=float(np.degrees(2 * np.arctan(W / 2 / K[0, 0])))))
    inv0 = np.linalg.inv(P0)
    pts = [p['pts3d'][0].float().cpu().numpy() @ inv0[:3, :3].T + inv0[:3, 3] for p in preds]
    geo = dict(pts=np.stack(pts), conf=np.stack([p['conf'][0].float().cpu().numpy() for p in preds]),
               img=np.stack([p['img_no_norm'][0].float().cpu().numpy() for p in preds]))
    return cams, {'conf_mean': [float(p['conf'].float().mean()) for p in preds], '_geo': geo}


def main():
    from image_to_3d import tick
    tick('geo_cameras start-up (interpreter, imports)', key='g')
    model, vdir = sys.argv[1:3]
    dev = os.environ.get('DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
    if sys.argv[3] == '--each':
        # each view read on its own, as separate runs would (stage 3's witnesses: read together, VGGT loses a biplane's
        # side and plan) — only the loading shared
        out_dir = sys.argv[4]
        os.makedirs(out_dir, exist_ok=True)
        for f in sys.argv[5:]:
            one(model, vdir, os.path.join(out_dir, f[:-4] + '.json'), [f], dev)
        return
    one(model, vdir, sys.argv[3], sys.argv[4:] or ['view00_azim000.png', 'view01_azim090.png'], dev)


def one(model, vdir, out, files, dev):
    tmp = os.path.join(os.path.dirname(os.path.abspath(out)), f'_geo_{model}')
    os.makedirs(tmp, exist_ok=True)
    paths = white([os.path.join(vdir, f) for f in files], tmp)
    t = time.time()
    if model == 'vggt':
        cams, extra = run_vggt(paths, dev)
    elif model == 'mapanything':
        cams, extra = run_mapanything(paths, dev)
    else:
        raise SystemExit(f'unknown model {model}')
    for c in cams:
        c['yaw'], c['pitch'], c['roll'] = euler(np.array(c['R']))
    geo = extra.pop('_geo', None)
    if geo is not None:
        # the object's mask at the model's resolution (the inputs are square, so a plain resize)
        Hh, Ww = geo['pts'].shape[1:3]
        masks = []
        for f in files:
            mp = os.path.join(vdir, f[:-4] + '_mask.png')
            if os.path.exists(mp):                           # a panel as drawn, its object mask beside it
                al = np.asarray(Image.open(mp).convert('L'))
            else:
                al = np.asarray(Image.open(os.path.join(vdir, f)).convert('RGBA'))[..., 3]
            masks.append(np.asarray(Image.fromarray(al).resize((Ww, Hh), Image.NEAREST)) > 127)
        from image_to_3d.npz_io import save_npz            # (11-18) whole or not at all
        save_npz(out[:-5] + '_geo.npz', pts=geo['pts'].astype(np.float32), conf=geo['conf'].astype(np.float32),
                            mask=np.stack(masks), img=np.clip(geo['img'], 0, 1).astype(np.float16))
    res = dict(model=model, views=files, device=dev, seconds=round(time.time() - t, 1), cameras=cams, **extra)
    json.dump(res, open(out, 'w'), indent=1)
    print(f'[geo] {model}: ' + '; '.join(f'{f}: yaw {c["yaw"]:.1f} pitch {c["pitch"]:.1f} roll {c["roll"]:.1f} fov {c["fov"]:.1f}'
                                       for f, c in zip(files, cams)) + f' ({res["seconds"]} s)', flush=True)


if __name__ == '__main__':
    main()
