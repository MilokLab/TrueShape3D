"""The finished shape checked against what the drawings established (10-25, docs/PLAN_1025.md §4) — reported, not acted on.

Why camera_check alone did not catch the failures: it is the silhouette only (a wheel or a tail plate vanished inside
the outline does not change it much), measured at the very cameras the shape was made with (a wrong camera and the
shape made through it agree with each other), and nothing read it. Here, in order of weight:

  reproj     each structure the structure stage placed (structure.json: bands, contacts, plates — in the generator
             frame), its centre projected through every view that saw it (camera/rig.py): px to that view's outline
             (0 inside). Camera and structures agree, or one of them is off
  kept       each structure's share of its 64³ cells the shape's surface reaches (one cell of slack): a wheel, a tail
             plate, a strut that vanished shows here whatever the silhouette says. Every structure counts the same
  geometry   the contacts' lowest shape points on one plane (spread of their heights), the left–right mirror of the
             shape's cells (IoU about the structure frame's centre), the pieces (connected parts of the cells)
  silhouette camera_check's IoU per view — auxiliary only (10-21: fitting it was the failure)

score = reproj / 20 px + (1 − kept) + 0.5·geometry + 0.2·(1 − IoU): lower is better; a report for the A/B the user
runs, not a target to fit.

usage: python -m image_to_3d.camera.verify <mesh.ply> <views dir> <structure.json | -> <camera_check.json | -> <out.json>
"""
import json
import os
import sys

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from image_to_3d.camera import rig

FILES = {'front': 'view00_azim000.png', 'side': 'view01_azim090.png', 'rear': 'view02_azim180.png', 'top': 'view04_top.png'}


def cells_of(mesh, R=64):
    """The shape's surface cells on the generator's R³ grid ([-0.5, 0.5] per axis, struct_stage's indexing)."""
    pts, _ = trimesh.sample.sample_surface(mesh, 200000, seed=0)
    i = np.clip(np.floor((pts + 0.5) * R).astype(int), 0, R - 1)
    g = np.zeros((R, R, R), bool)
    g[i[:, 0], i[:, 1], i[:, 2]] = True
    return g


def main(mesh_p, vdir, struct_p, check_p, out):
    mesh = trimesh.load(mesh_p, process=False)
    cams = rig.load(vdir)
    S = json.load(open(struct_p)) if struct_p != '-' and os.path.exists(struct_p) else {}
    structs = S.get('structures', [])
    g = cells_of(mesh)
    gd = ndimage.binary_dilation(g, iterations=1)
    solid = ndimage.binary_fill_holes(gd)            # (a body's band is its inside too, not its skin alone)
    rec = dict(structures=len(structs))
    # reproj: each structure's centre in every view that saw it
    masks = {}
    dist = {}
    errs = []
    for s_ in structs:
        c = np.array([(s_['x0'] + s_['x1']) / 2, s_['y'], (s_['z0'] + s_['z1']) / 2])
        for v in s_.get('seen', []):
            f = FILES.get(v)
            if f not in cams or not os.path.exists(os.path.join(vdir, f)):
                continue
            if f not in dist:
                masks[f] = np.asarray(Image.open(os.path.join(vdir, f)).convert('RGBA'))[..., 3] > 127
                dist[f] = ndimage.distance_transform_edt(~masks[f])
            uv, _ = rig.project(cams[f], rig.gen_to_world(c))
            u, w = int(np.clip(round(uv[0]), 0, rig.S - 1)), int(np.clip(round(uv[1]), 0, rig.S - 1))
            errs.append(float(dist[f][w, u]))
    rec['reproj_px'] = dict(median=round(float(np.median(errs)), 2) if errs else None, p90=round(float(np.percentile(errs, 90)), 2) if errs else None,
                            n=len(errs))
    # kept: each structure's cells reached by the surface
    kept = []
    for s_ in structs:
        lo = np.array([min(s_['x0'], s_['x1']) - 0.01, s_['y'] - max(s_.get('thick', 0.03) / 2, 0.015), min(s_['z0'], s_['z1']) - 0.01])
        hi = np.array([max(s_['x0'], s_['x1']) + 0.01, s_['y'] + max(s_.get('thick', 0.03) / 2, 0.015), max(s_['z0'], s_['z1']) + 0.01])
        i0 = np.clip(np.floor((lo + 0.5) * 64).astype(int), 0, 63)
        i1 = np.clip(np.ceil((hi + 0.5) * 64).astype(int), 0, 63)
        box = solid[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1, i0[2]:i1[2] + 1]
        kept.append(dict(kind=s_['kind'], share=round(float(box.mean()) if box.size else 0.0, 3)))
    rec['kept'] = dict(mean=round(float(np.mean([k['share'] for k in kept])), 3) if kept else None,
                       lost=[f'S{i:02d}_{k["kind"]}' for i, k in enumerate(kept) if k['share'] < 0.1], per_structure=kept)
    # geometry
    geo = {}
    contacts = [s_ for s_ in structs if s_['kind'] == 'contact']
    if len(contacts) >= 2:
        V = np.asarray(mesh.vertices)
        lows = []
        for c in contacts:
            near = (np.abs(V[:, 2] - c['z']) < 0.05) & (np.abs(np.abs(V[:, 0]) - max(abs(c['x0']), abs(c['x1']))) < 0.08)
            if near.any():
                lows.append(float(V[near, 1].min()))
        geo['contact_height_spread'] = round(float(np.ptp(lows)), 4) if len(lows) >= 2 else None
    cx = (S.get('frame') or {}).get('centre', [0.0])[0]
    k = int(round((cx + 0.5) * 64))
    lo_, hi_ = max(0, 2 * k - 63), min(63, 2 * k)
    if hi_ > lo_:
        part = g[lo_:hi_ + 1]
        geo['mirror_iou'] = round(float((part & part[::-1]).sum() / max((part | part[::-1]).sum(), 1)), 3)
    lab, n = ndimage.label(gd)
    sizes = np.bincount(lab.ravel())[1:]
    geo['pieces'] = int((sizes >= 0.002 * sizes.sum()).sum()) if n else 0
    rec['geometry'] = geo
    if check_p != '-' and os.path.exists(check_p):
        ck = json.load(open(check_p))
        rec['silhouette_iou'] = {r['view']: r['iou'] for r in ck}
    iou_m = float(np.mean(list(rec['silhouette_iou'].values()))) if rec.get('silhouette_iou') else 1.0
    gpen = (geo.get('contact_height_spread') or 0.0) / 0.05 + max(0, geo['pieces'] - 1) * 0.25
    rec['score'] = round((rec['reproj_px']['median'] or 0.0) / 20 + (1 - (rec['kept']['mean'] if rec['kept']['mean'] is not None else 1.0))
                         + 0.5 * gpen + 0.2 * (1 - iou_m), 4)
    rec['note'] = ('mirror_iou is reported, not scored (an asymmetric object is not wrong); lower score = better; '
                   'a report for A/B, not a target')
    json.dump(rec, open(out, 'w'), indent=1, ensure_ascii=False)
    print(f'[verify] score {rec["score"]} — reproj {rec["reproj_px"]}, kept {rec["kept"]["mean"]} (lost {rec["kept"]["lost"]}), '
          f'geometry {geo}, silhouette {rec.get("silhouette_iou")}', flush=True)
    return rec


if __name__ == '__main__':
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    main(*sys.argv[1:6])
