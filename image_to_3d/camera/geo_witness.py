"""
Stage 3's depth witnesses: each drawn view's depth from one more model, saved alike for relations.py to fit (scale and
shift per view, on our fitted camera's rays) and vote with. Commercial-use weights only (model cards checked
2026-10-06): MapAnything (facebook/map-anything-apache, Apache 2.0), Depth Anything 3 BASE (Apache 2.0),
MoGe-2 (Ruicheng/moge-2-vitl-normal, MIT). VGGT-1B-Commercial runs through geo_cameras.py (one view at a time).

  mapanything  the drawn views together, GIVEN our fitted cameras (intrinsics + OpenCV cam-to-world poses): its depth
               is read in our cameras' geometry — a relation witness
  da3          Depth Anything 3 BASE, the views together, given our cameras (pose-conditioned depth) — a relation witness
  moge2        MoGe-2 one view at a time, told our field of view — depth and normals, the order inside a view

usage: geo_witness.py <model>[,<model>…] <views_fit dir> <out dir>   (several models: one after another in this process,
       one on the GPU at a time — the start-up shared; '{model}' in <out dir> is each model's name)
       geo_witness.py <model> <views dir> <out dir> <views dir 2> <out dir 2> …   (11-17: one model, several view sets —
       the ballot's transformed views after the drawn ones; the model loaded once, 25 s of MapAnything's 30 a set)
       (mapanything: runtime/envs/geo/bin/python; da3, moge2: runtime/envs/mono/bin/python)
(10-26: DA3 MONO-LARGE taken out — its depth was VGGT's and MoGe-2's again, rank correlation 0.87–0.92 over 35 views)
→ <out dir>/<view>.npz: depth (H, W) — z along the camera's axis; conf (H, W); normal (H, W, 3) when the model gives one
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from image_to_3d import paths  # noqa: E402  (the models' fp16 copies, 11-02)
from image_to_3d.npz_io import save_npz

# no autocast weight cache (10-15 VRAM): the models run bf16 autocast over fp32 weights and the cache keeps a bf16 copy
# of every weight beside them — MapAnything peaked at 7.65 GB with it; uncached each layer's copy is made for its op and
# dropped (the same casts, the same results)
torch.set_autocast_cache_enabled(False)


def views_and_cams(vdir):
    vj = json.load(open(os.path.join(vdir, 'views.json')))
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    fr = {f['file_path']: np.array(f['transform_matrix']) for f in meta['frames']}
    fov = float(meta['camera_angle_x'])
    out = []
    for f in vj['real']:
        im = Image.open(os.path.join(vdir, f)).convert('RGBA')
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255))   # on white: the models read photographs
        bg.alpha_composite(im)
        rgb = np.asarray(bg.convert('RGB'))
        S = rgb.shape[1]
        K = np.array([[S / 2 / np.tan(fov / 2), 0, S / 2], [0, S / 2 / np.tan(fov / 2), S / 2], [0, 0, 1]], np.float32)
        c2w_cv = fr[f] @ np.diag([1.0, -1.0, -1.0, 1.0])          # OpenGL camera → OpenCV (x right, y down, z forward)
        out.append(dict(file=f, rgb=rgb, K=K, c2w=c2w_cv.astype(np.float32), fov=fov))
    return out


def save(out, f, depth, conf=None, normal=None):
    d = dict(depth=np.asarray(depth, np.float32))
    d['conf'] = np.asarray(conf, np.float32) if conf is not None else np.ones_like(d['depth'])
    if normal is not None:
        d['normal'] = np.asarray(normal, np.float32)
    save_npz(os.path.join(out, f[:-4] + '.npz'), **d)       # (11-18) whole or not at all


def run_mapanything(sets):
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs
    # 1.23 B parameters (4.9 GB in fp32): with the views at 518 px the activations filled the 8 GB card and spilled into
    # shared memory — 16 min for four views (10-06); the weights in bf16 break its index_put. The views at MA_SIZE
    # (336) instead: a third of the tokens
    from image_to_3d import tick
    tick('witness MapAnything imports', key='w')
    with paths.no_init():                       # (11-18: built without random weights — the file's, bit for bit; 43 → ~4 s)
        model = MapAnything.from_pretrained(paths.model('facebook/map-anything-apache'))
    model = model.to('cuda').eval()
    tick('witness MapAnything model load', key='w', sync=True)
    for vs, out in sets:
        views = [dict(img=torch.tensor(v['rgb']), intrinsics=torch.tensor(v['K']), camera_poses=torch.tensor(v['c2w']),
                      is_metric_scale=torch.tensor([False])) for v in vs]
        with torch.no_grad():
            # one view at a time through the heads (minibatch 1): left to choose, it filled the 8 GB card and spilled
            # into shared memory — 16 min for four views (10-06)
            preds = model.infer(preprocess_inputs(views, resize_mode='square', size=int(os.environ.get('MA_SIZE', '336'))),
                                memory_efficient_inference=True, minibatch_size=1, use_amp=True,
                                amp_dtype='bf16', apply_mask=True, mask_edges=True)
        for v, p in zip(vs, preds):
            save(out, v['file'], p['depth_z'][0, ..., 0].float().cpu().numpy(), p['conf'][0].float().cpu().numpy())
        del preds


def run_da3(sets):
    from depth_anything_3.api import DepthAnything3
    from image_to_3d import tick
    tick('witness DepthAnything3 imports', key='w')
    model = paths.built(lambda: DepthAnything3.from_pretrained(paths.model('depth-anything/DA3-BASE'))).to('cuda')
    tick('witness DepthAnything3 model load', key='w', sync=True)
    for vs, out in sets:
        ext = np.stack([np.linalg.inv(v['c2w']) for v in vs])            # OpenCV world-to-camera
        # (11-01) our cameras only from three views on: DA3 aligns its camera path to ours (Umeyama), and two camera
        # centres leave the turn about their line free — "degenerate point set" (a two-view sheet, the wrecking ball).
        # Its depth is fitted per view by scale and shift downstream either way
        cams = dict(extrinsics=ext, intrinsics=np.stack([v['K'] for v in vs])) if len(vs) >= 3 else {}
        pr = model.inference([Image.fromarray(v['rgb']) for v in vs], **cams)
        for k, v in enumerate(vs):
            save(out, v['file'], pr.depth[k], pr.conf[k] if pr.conf is not None else None)


def run_moge2(sets):
    from moge.model.v2 import MoGeModel
    from image_to_3d import tick
    tick('witness MoGeModel imports', key='w')
    model = paths.built(lambda: MoGeModel.from_pretrained(paths.model('Ruicheng/moge-2-vitl-normal', 'model.pt'))).to('cuda').eval()
    tick('witness MoGeModel model load', key='w', sync=True)
    for vs, out in sets:
        for v in vs:
            x = torch.tensor(v['rgb'], dtype=torch.float32, device='cuda').permute(2, 0, 1) / 255
            with torch.no_grad():
                o = model.infer(x, fov_x=float(np.degrees(v['fov'])))
            dep = o['depth'].float().cpu().numpy()
            msk = o['mask'].cpu().numpy().astype(bool) if 'mask' in o else np.isfinite(dep)
            save(out, v['file'], np.where(msk, dep, np.nan), msk.astype(np.float32) * 2.0,
                 o['normal'].float().cpu().numpy() if 'normal' in o else None)


def main():
    from image_to_3d import tick
    tick('witness start-up (interpreter, imports)', key='w')
    models, pairs = sys.argv[1], sys.argv[2:]
    if len(pairs) < 2 or len(pairs) % 2 or (len(pairs) > 2 and ',' in models):
        raise SystemExit('usage: geo_witness.py <model>[,<model>…] <views dir> <out dir> [<views dir 2> <out dir 2> …  (one model)]')
    loaded = [(views_and_cams(pairs[i]), pairs[i + 1]) for i in range(0, len(pairs), 2)]
    for model in models.split(','):
        sets = [(vs, out_.replace('{model}', model)) for vs, out_ in loaded]
        for _, out in sets:
            os.makedirs(out, exist_ok=True)
        one(model, sets)
        import gc
        gc.collect()
        torch.cuda.empty_cache()


def one(model, sets):
    t = time.time()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    if model == 'mapanything':
        run_mapanything(sets)
    elif model == 'da3':
        run_da3(sets)
    elif model == 'moge2':
        run_moge2(sets)
    else:
        raise SystemExit(f'unknown model {model}')
    from image_to_3d import tick
    tick(f'witness {model} inference + save', key='w', sync=True)
    print(f'[witness] {model}: {" + ".join(str(len(vs)) for vs, _ in sets)} views → {", ".join(o for _, o in sets)} '
          f'({time.time() - t:.1f} s, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB '
          f'allocated / {torch.cuda.max_memory_reserved() / 1e9:.2f} reserved, {base / 1e9:.2f} held before)', flush=True)


if __name__ == '__main__':
    main()
