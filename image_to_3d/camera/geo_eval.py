"""The geometry a 3D vision model built from a sheet's views — judged on its own, not through a finished asset
(runtime/envs/main/bin/python).

usage: geo_eval.py <geo.json> [out_prefix]      (geo.json and its _geo.npz from geo_cameras.py)

The model's per-pixel 3D points of every view (in the first view's camera frame: x right, y down, z forward), kept on
the object (its mask) and above the lowest 20 % confidence, fused. Checked:
  proportions  the cloud's span : height : length (2–98 % extents along the front camera's axes) against what the
               sheet shows — the front view's width / height, the side view's length / height (a plan's span / length
               when there is one); error as |ln(measured / drawn)| (0.1 ≈ 10 % off)
  consistency  each view's points projected into every other view with the model's own cameras: the share landing on
               that view's object (dilated 2 % of the frame) — two views building the same object in the same place
  structure    the cloud drawn (orthographic point splats, the pictures' colours) from the front, the side, above and a
               quarter view, for a person to see whether the parts are where they belong
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from image_to_3d.paths import label_font
from scipy import ndimage


def splat(P, C, ax_u, ax_v, n=360, flip_v=False):
    u, v = P[:, ax_u], P[:, ax_v]
    lo = np.array([u.min(), v.min()])
    span = max(u.max() - u.min(), v.max() - v.min(), 1e-9)
    iu = ((u - lo[0]) / span * (n - 8) + 4).astype(int)
    iv = ((v - lo[1]) / span * (n - 8) + 4).astype(int)
    if flip_v:
        iv = n - 1 - iv
    img = np.full((n, n, 3), 28, np.uint8)
    img[np.clip(iv, 0, n - 1), np.clip(iu, 0, n - 1)] = (C * 255).astype(np.uint8)
    return Image.fromarray(img)


def main():
    gj = sys.argv[1]
    outp = sys.argv[2] if len(sys.argv) > 2 else gj[:-5]
    meta = json.load(open(gj))
    g = np.load(gj[:-5] + '_geo.npz')
    pts, conf, mask, img = g['pts'], g['conf'], g['mask'], g['img'].astype(np.float32)
    V = len(pts)
    keep = []
    for i in range(V):
        c = conf[i][mask[i]]
        th = np.percentile(c, 20) if len(c) else 0
        keep.append(mask[i] & (conf[i] >= th) & np.isfinite(pts[i]).all(-1))
    P = np.concatenate([pts[i][keep[i]] for i in range(V)])
    C = np.concatenate([img[i][keep[i]] for i in range(V)])
    lo, hi = np.percentile(P, 2, 0), np.percentile(P, 98, 0)
    span, height, length = hi - lo                       # x, y (down), z (forward)
    def bbox_aspect(m):
        ys, xs = np.nonzero(m)
        return (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
    names = [os.path.splitext(v)[0] for v in meta['views']]
    drawn = {'span/height': bbox_aspect(mask[0])}
    if 'side' in names:
        drawn['length/height'] = bbox_aspect(mask[names.index('side')])
    if 'top' in names:
        # the plan's orientation on the sheet is not known: its aspect or the inverse, whichever the cloud is nearer
        a = bbox_aspect(mask[names.index('top')])
        ml = span / length
        drawn['span/length (plan)'] = a if abs(np.log(ml / a)) <= abs(np.log(ml * a)) else 1 / a
    meas = {'span/height': span / height, 'length/height': length / height, 'span/length (plan)': span / length}
    prop = {k: dict(drawn=round(float(drawn[k]), 3), cloud=round(float(meas[k]), 3), err=round(float(abs(np.log(meas[k] / drawn[k]))), 3))
            for k in drawn}
    # consistency with the model's own cameras (camera i → camera 0 frame: x0 = R x_i + t)
    cams = meta['cameras']
    cons = {}
    H, W = mask.shape[1:]
    for j in range(V):
        if 't' not in cams[j]:
            break
        R, t = np.array(cams[j]['R']), np.array(cams[j]['t'])
        f = cams[j]['focal'] * W / cams[j]['size']
        near = ndimage.binary_dilation(mask[j], iterations=max(1, int(0.02 * W)))
        for i in range(V):
            if i == j:
                continue
            Q = (pts[i][keep[i]] - t) @ R                       # into camera j
            z = Q[:, 2]
            ok = z > 1e-6
            u = (f * Q[ok, 0] / z[ok] + W / 2).astype(int)
            v = (f * Q[ok, 1] / z[ok] + H / 2).astype(int)
            inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            hit = np.zeros(ok.sum(), bool)
            hit[inside] = near[v[inside], u[inside]]
            cons[f'{names[i]}→{names[j]}'] = round(float(hit.mean()) if len(hit) else 0.0, 3)
    res = dict(model=meta['model'], views=names, points=int(len(P)), proportions=prop, consistency=cons,
               cameras=[dict(view=n, yaw=round(c['yaw'], 1), pitch=round(c['pitch'], 1), roll=round(c['roll'], 1), fov=round(c['fov'], 1))
                        for n, c in zip(names, cams)])
    json.dump(res, open(outp + '_eval.json', 'w'), indent=1, ensure_ascii=False)
    # structure: front (x, −y), side (z, −y), above (x, z), quarter (rotated 35° about y)
    Pc = P - (lo + hi) / 2
    a = np.radians(35)
    Rq = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Pq = Pc @ Rq.T
    tiles = [('정면', splat(Pc, C, 0, 1)), ('측면', splat(Pc, C, 2, 1)), ('위', splat(Pc, C, 0, 2, flip_v=True)), ('3/4', splat(Pq, C, 0, 1))]
    font = label_font(16)
    sheet = Image.new('RGB', (360 * 4, 360 + 60), (20, 20, 22))
    d = ImageDraw.Draw(sheet)
    for k, (lab, t_) in enumerate(tiles):
        sheet.paste(t_, (360 * k, 60))
        d.text((360 * k + 6, 64), lab, font=font, fill='yellow')
    txt = f'{meta["model"]} · {os.path.basename(os.path.dirname(gj))} · ' + '  '.join(f'{k} {v["cloud"]}/{v["drawn"]}' for k, v in prop.items())
    d.text((6, 6), txt, font=font, fill='white')
    d.text((6, 30), 'consistency ' + '  '.join(f'{k} {v:.2f}' for k, v in cons.items()), font=font, fill='white')
    sheet.save(outp + '_eval.png')
    print(f'[geo_eval] {txt} | consistency {cons}', flush=True)


if __name__ == '__main__':
    main()
