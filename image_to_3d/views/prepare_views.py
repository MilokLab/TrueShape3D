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
from scipy import ndimage

S = 1024
FILL = 1 / (2 * 3.1192049980163574 * np.tan(np.radians(10)))  # 0.909
# of the box's longer side, each way (panel_mask). 11-04, 65 panels of 25 sheets: 3 % already brought back both bears'
# blocks; 6 % left as much green in the mask as no margin (0.24 % of its pixels, 0.26 %), 25 % far more (0.43 %, a crane's
# lattice: the model sees the panel smaller, its gaps close)
PANEL_MARGIN = float(os.environ.get('PANEL_MARGIN', 0.06))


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


def margin_box(sheet: Image.Image, box):
    """The panel box with PANEL_MARGIN of the sheet around it, within the sheet: the crop panel_mask reads."""
    x0, y0, x1, y1 = box
    pad = round(PANEL_MARGIN * max(x1 - x0, y1 - y0))
    return max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, sheet.width), min(y1 + pad, sheet.height)


def panel_mask(sheet: Image.Image, box, M):
    """The object's mask around a panel box. → (crop with PANEL_MARGIN of the sheet around the box, its mask, info).

    The box is the sheet-wide mask's outline, without a margin. A crop that tight showed the model almost no background
    (11-04 user: a bear printed on a wooden domino and on stacked blocks — the wood filling the crop was taken for the
    background, the bear kept), and nothing outside the box could ever be recovered. So the sheet's own pixels around
    the box go in with it, and of the mask the pieces that overlap the box stay: another panel or a caption in the
    margin goes, an end the box had cut stays. A piece reaching the crop's edge in the margin runs on past what was
    looked at (a background taken for object, a neighbour joined on) — of that one, only what is inside the box."""
    x0, y0, x1, y1 = box
    cx0, cy0, cx1, cy1 = margin_box(sheet, box)
    crop = sheet.crop((cx0, cy0, cx1, cy1))
    m, info = cached_mask(crop, M)
    inside = np.zeros_like(m)
    inside[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = True
    lab, _ = ndimage.label(m, np.ones((3, 3)))
    edges = []                                   # the crop's edges that lie in the margin (not the sheet's own edge)
    if cy0 < y0 and cy0 > 0:
        edges.append(lab[0])
    if cy1 > y1 and cy1 < sheet.height:
        edges.append(lab[-1])
    if cx0 < x0 and cx0 > 0:
        edges.append(lab[:, 0])
    if cx1 > x1 and cx1 < sheet.width:
        edges.append(lab[:, -1])
    runs_on = np.unique(np.concatenate(edges)) if edges else np.array([0])
    held = np.setdiff1d(np.unique(lab[inside]), np.r_[0, runs_on])
    return crop, (np.isin(lab, held) | (m & inside)), info


def cut(sheet: Image.Image, box: str):
    """The panel's object on a transparent background (image_to_3d/views/mask.py: the sheet's alpha when it has one,
    else BiRefNet general alone; panel_mask: with a margin of the sheet around the box). → (RGBA image cropped to the
    object, info)."""
    parts = box.split(',')
    from image_to_3d.views import mask as M
    crop, m, info = panel_mask(sheet, tuple(map(int, parts[:4])), M)
    if 'flip' in parts[4:]:
        crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        m = m[:, ::-1]                        # the flipped panel's mask = the panel's mask flipped (one run, exact mirror)
    # ",rot90" / ",rot180" / ",rot270": turned counter-clockwise (10-27 user: the plan view's turn chosen in the web page
    # where the 1:3 judgment is unsure — a bear's top photo taken upside down)
    rot = next((int(p_[3:]) for p_ in parts[4:] if p_ in ('rot90', 'rot180', 'rot270')), 0)
    if rot:
        crop = crop.transpose({90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}[rot])
        m = np.rot90(m, rot // 90)
    a = np.asarray(crop.convert('RGB')).astype(np.float32)
    # (11-23 user) the picture as a person sees it: off the object nothing — a sheet whose transparent background hides
    # colours under alpha ≈ 0 (a background tool's colour bleed: the paraglider's 46 % of pixels half-transparent, the
    # biplane's 32 %) showed them to whatever read the RGB alone; view*_src.png carried them into stage 5–6's drawing
    # lines (zoom_check.sheet_lines: 12–34 % of its lines off the object)
    a[~m] = 0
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
    # (11-22) each view's own width over its own height: every elevation is scaled to one height, so the widest of
    # them in those units sets the frame — a second side drawn lower than the first (the ferry's) came out longer
    # than the frame and was cut at both edges when the length was the first side's width over the taller height
    length = max([1.0] + [views[k].width / views[k].height for k in ('front', 'right', 'rear', 'left') if k in views])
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
    for k, im in views.items():
        f = height_px / im.height
        if k == 'top':
            # a plan has no height to share: its longest extent at the object's longest (cameras.py fits it on the box)
            f = FILL * float(os.environ.get('FILL_SCALE', 1)) * S / max(im.width, im.height)
        base = names[k][:-4]
        im.save(os.path.join(out, base + '_src.png'))
        rgb = np.asarray(im.convert('RGB')).copy()
        msk = np.asarray(im)[..., 3] > 127
        rgb, msk2, added = T.thicken(rgb, msk, tw / f) if tw > 0 else (rgb, msk, np.zeros_like(msk))
        al = np.where(added, 255, np.asarray(im)[..., 3]).astype(np.uint8)
        im2 = Image.fromarray(np.dstack([rgb, al]), 'RGBA')
        w, h = max(1, round(im.width * f)), max(1, round(im.height * f))
        ox, oy = (S - w) // 2, (S - h) // 2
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
    order = [names[k] for k in real] + [names[k] for k in ('rear', 'left') if k not in real and k in boxes]
    rig['frames'] = [frames[n] for n in order]
    json.dump(rig, open(os.path.join(out, 'transforms.json'), 'w'), indent=1)
    json.dump({'sheet': sheet_path, 'views': info, 'real': [names[k] for k in real], 'fill': FILL, 'thicken': tw},
              open(os.path.join(out, 'views.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
