"""Four posed views for Pixal3D's multi-view inference, cut from one turnaround sheet.

usage: runtime/envs/main/bin/python image_to_3d/views/prepare_views.py <sheet.png> <out_dir> <front> <right> [<rear> <left>]
       runtime/envs/main/bin/python image_to_3d/views/prepare_views.py <sheet.png> <out_dir> front=<box> right=<box> [rear= left= top=]
       each panel box as x0,y0,x1,y1 in sheet pixels (the panel's picture only, without its caption), with ",flip"
       appended to mirror it left–right (a sheet whose side views both point the bow right: see below); a missing
       rear / left is taken as the mirror of front / right
       a box written <picture>@x0,y0,x1,y1[,flip] is cut from that picture instead of the sheet (10-21 user: one
       picture per view — a front, a side, … each its own file; the background removed per picture as per panel)

Pixal3D's default rig (assets/mv_images/example/transforms.json): four cameras on a circle at eye level, 90° apart,
20° field of view, looking at the origin; world Z up; the first view is the canonical front (camera at −Y). Seen from
its camera, the frame shows the unit cube around the object at 1 / (2·d·tan 10°) = 91 % of the frame width.

The views are never cropped or rescaled by the model, so they are framed here the way those cameras see the object:
  - background removed (image_to_3d/views/mask.py: the sheet's alpha when it has one, else BiRefNet general)
  - every view scaled to the same object height (height is the one extent all four views share); the object's
    longest extent (the side's length, the height, or the front's width — whichever is largest) set to 91 % of the frame
  - the object's box centred in the frame (the cameras look at the object's centre)

Which side panel is which camera, worked out from the rig: at 90° the camera stands at +X looking −X with +Y to the
right of its image, so the bow (−Y, towards the front camera) is on the image's LEFT; at 270° it is on the RIGHT.
The caller passes the side panel whose bow points left as `right` (the 90° view) and the other as `left` (270°).
"""
import json
import os
import sys

import numpy as np
from PIL import Image

S = 1024
FILL = 1 / (2 * 3.1192049980163574 * np.tan(np.radians(10)))  # 0.909


def cached_mask(panel: Image.Image, M):
    """mask.object_mask of an (unflipped) panel, kept in MASK_CACHE by the panel's own pixels and the judge (10-18
    optimisation: the views made again at another framing — make_asset's size decision — or a mirrored side cut from
    the same panel no longer run BiRefNet again, ~25 s and 8 GB of RAM each on the CPU)."""
    import hashlib
    d = os.environ.get('MASK_CACHE')
    key = hashlib.sha1(panel.tobytes() + f'{panel.mode}{panel.size}birefnet-general'.encode()).hexdigest()[:20]
    f = os.path.join(d, key + '.npz') if d else None
    if f and os.path.exists(f):
        z = np.load(f)
        return z['mask'], json.loads(str(z['info']))
    m, info = M.object_mask(panel)
    if f:
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(f, mask=m, info=json.dumps(info))
    return m, info


def cut(sheet: Image.Image, box: str):
    """The panel's object on a transparent background (image_to_3d/views/mask.py: the sheet's alpha when it has one,
    else BiRefNet general alone). → (RGBA image cropped to the object, info)."""
    parts = box.split(',')
    x0, y0, x1, y1 = map(int, parts[:4])
    crop = sheet.crop((x0, y0, x1, y1))
    from image_to_3d.views import mask as M
    m, info = cached_mask(crop, M)
    if len(parts) > 4 and parts[4] == 'flip':
        crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        m = m[:, ::-1]                        # the flipped panel's mask = the panel's mask flipped (one run, exact mirror)
    a = np.asarray(crop.convert('RGB')).astype(np.float32)
    al = np.asarray(crop.convert('RGBA'))[..., 3] if info.get('source') == 'alpha' else None
    alpha = np.where(m, al if al is not None else 255, 0).astype(np.uint8)
    if not m.any():
        raise SystemExit(f'no object found in panel {box}')
    ys, xs = np.nonzero(m)
    rgba = Image.fromarray(np.dstack([a.clip(0, 255).astype(np.uint8), alpha]), 'RGBA')
    return rgba.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)), info


def main():
    sheet_path, out = sys.argv[1], sys.argv[2]
    # boxes positional (front right [rear left]) or named (front= right= rear= left= top=)
    named = [a for a in sys.argv[3:] if '=' in a]
    boxes = dict(a.split('=', 1) for a in named) if named else dict(zip(['front', 'right', 'rear', 'left'], sys.argv[3:7]))
    real = [k for k in ('front', 'right', 'rear', 'left', 'top') if k in boxes]
    # a sheet without a rear / left view: the mirror of the front / right one stands in (symmetric hulls) — written
    # for the 4-camera rig, but only the views really drawn are given to the generator (views.json 'real')
    flip = lambda b: b[:-5] if b.endswith(',flip') else b + ',flip'
    boxes.setdefault('rear', flip(boxes['front']))
    if 'right' in boxes:                             # (the front alone, 10-16: no side, so no mirrored side)
        boxes.setdefault('left', flip(boxes['right']))
    pics = {}
    src = lambda b: b.rsplit('@', 1)[0] if '@' in b else sheet_path             # (the picture a box is cut from)
    pic = lambda b: pics[src(b)] if src(b) in pics else pics.setdefault(src(b), Image.open(src(b)))
    cuts = {k: cut(pic(b), b.rsplit('@', 1)[-1]) for k, b in boxes.items()}
    views = {k: c[0] for k, c in cuts.items()}
    # one object height for all views, the length at 91 % of the frame
    # the object's longest extent, in units of its height: the side's length (a vessel), its height (a person, an owl:
    # 1) or the front's width — whichever is largest goes to 91 % of the frame (the cameras' view of the unit cube)
    sides = [views[k] for k in ('right', 'left') if k in views]
    hs = max(s_.height for s_ in sides) if sides else views['front'].height
    length = max(max((s_.width for s_ in sides), default=0) / hs, 1.0, views['front'].width / views['front'].height)
    height_px = FILL * float(os.environ.get('FILL_SCALE', 1)) * S / length   # FILL_SCALE < 1: a chunky object smaller in frame
    # THICKEN (px in the 1024 frame, default 2.5; 0 = off): lines thinner than that once scaled are drawn that wide, so
    # the generator sees them (a 2 px wire at scale 0.5 is a faint 1 px line, then resized again by the model); the
    # pixels added are written as view*_added.png, and the uncut object at full resolution as view*_src.png — lines.py
    # rebuilds the lines at their real width from those
    tw = float(os.environ.get('THICKEN', '2.5'))
    from image_to_3d.views import thin as T
    os.makedirs(out, exist_ok=True)
    info = {}
    names = {'front': 'view00_azim000.png', 'right': 'view01_azim090.png', 'rear': 'view02_azim180.png', 'left': 'view03_azim270.png',
             'top': 'view04_top.png'}
    # each view's scale and top-left in the frame: one object height, centred (VIEW_FRAME=height, the default) — or
    # those refitted so the views agree in 3D under the cameras (VIEW_FRAME=coherent, frame_fit.py; 10-21 experiment)
    place = {}
    for k, im in views.items():
        f = height_px / im.height
        if k == 'top':
            # a plan has no height to share: its longest extent at the object's longest (cameras.py fits it on the box)
            f = FILL * float(os.environ.get('FILL_SCALE', 1)) * S / max(im.width, im.height)
        w, h = max(1, round(im.width * f)), max(1, round(im.height * f))
        place[k] = [f, (S - w) // 2, (S - h) // 2]
    frame_rec = {'mode': 'height'}
    if os.environ.get('VIEW_FRAME', 'height') == 'coherent':
        from image_to_3d.views import frame_fit
        place, frame_rec = frame_fit.fit(views, place, names, real, S)
        frame_rec['mode'] = 'coherent'
    for k, im in views.items():
        f = place[k][0]
        base = names[k][:-4]
        im.save(os.path.join(out, base + '_src.png'))
        rgb = np.asarray(im.convert('RGB')).copy()
        msk = np.asarray(im)[..., 3] > 127
        rgb, msk2, added = T.thicken(rgb, msk, tw / f) if tw > 0 else (rgb, msk, np.zeros_like(msk))
        al = np.where(added, 255, np.asarray(im)[..., 3]).astype(np.uint8)
        im2 = Image.fromarray(np.dstack([rgb, al]), 'RGBA')
        w, h = max(1, round(im.width * f)), max(1, round(im.height * f))
        ox, oy = int(round(place[k][1])), int(round(place[k][2]))
        canvas = Image.new('RGBA', (S, S), (0, 0, 0, 0))
        canvas.paste(im2.resize((w, h), Image.Resampling.LANCZOS), (ox, oy))
        canvas.save(os.path.join(out, names[k]))
        if added.any():
            ad = Image.new('L', (S, S), 0)
            ad.paste(Image.fromarray((added * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR), (ox, oy))
            ad.save(os.path.join(out, base + '_added.png'))
        info[k] = {'file': names[k], 'real': k in real, 'panel': boxes[k].rsplit('@', 1)[-1], 'source': src(boxes[k]), 'mask': cuts[k][1], 'cut': list(im.size), 'placed': [w, h], 'offset': [ox, oy],
                   'scale': round(f, 5), 'thickened_px': int(added.sum())}
        print(f'{k:6s} panel {boxes[k]} ({cuts[k][1]}) → object {im.width}×{im.height} px → {w}×{h} in {S}²'
              f'{f", lines widened: {int(added.sum())} px" if added.any() else ""}', flush=True)
    # the shipped rig, pointing at these files
    # the frames: the views really drawn first (front first — the generator's main view), then the stand-ins
    rig = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'camera', 'rig_4views.json')))
    frames = {f['file_path']: f for f in rig['frames']}
    d = float(np.linalg.norm(np.array(rig['frames'][0]['transform_matrix'])[:3, 3]))
    frames['view04_top.png'] = {'file_path': 'view04_top.png', 'name': 'top',
                                'transform_matrix': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, d], [0, 0, 0, 1]]}
    # the cameras' elevations the coherent framing fitted (VIEW_FRAME=coherent with FRAME_PITCH=1): stage 0 starts here
    if frame_rec.get('pitch'):
        from image_to_3d.camera.cameras import camera
        for k, pd in frame_rec['pitch'].items():
            fn = names[k]
            frames[fn] = dict(frames[fn], transform_matrix=camera(np.array(frames[fn]['transform_matrix']), pitch=pd).tolist())
    order = [names[k] for k in real] + [names[k] for k in ('rear', 'left') if k not in real and k in boxes]
    rig['frames'] = [frames[n] for n in order]
    json.dump(rig, open(os.path.join(out, 'transforms.json'), 'w'), indent=1)
    json.dump({'sheet': sheet_path, 'views': info, 'real': [names[k] for k in real], 'fill': FILL, 'thicken': tw, 'frame': frame_rec},
              open(os.path.join(out, 'views.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
