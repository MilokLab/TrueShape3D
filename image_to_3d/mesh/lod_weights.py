"""How far a LOD lies from the master it was cut from (make_asset's lod step records it in lod<i>.ply.json).

usage: python -m image_to_3d.mesh.lod_weights deviation <final.ply> <lod.ply> <weights.npz | -> <out.json> [metres per unit]

deviation — surface samples of each against the other (both ways), in metres: p50 / p99 / max, and the master's share
  farther than 1 % of the size from the cut (what the cut lost); with a weights file (11-02 … 12-18, Blender's protected
  collapse) also the protected region's.
(12-19 user) the per-vertex protection weights this module made for Blender's collapse are gone with it: the LODs are
reduced by mesh/reduce.py, which keeps the folds as lines and the thin walls by importance itself.
"""
import json
import os
import sys

import numpy as np
import torch
import trimesh


def deviation(master_path, lod_path, wpath, out, mpu=1.0, n=300000):
    from image_to_3d.mesh.bvh import BVH
    from scipy.spatial import cKDTree
    M = trimesh.load(master_path, force='mesh', process=False)
    C = trimesh.load(lod_path, force='mesh', process=False)
    size = float(np.ptp(np.asarray(M.vertices), 0).max())

    def dist(src, dst, k):
        p = trimesh.sample.sample_surface(src, k, seed=0)[0]
        b = BVH(torch.tensor(np.asarray(dst.vertices), dtype=torch.float32, device='cuda'),
                torch.tensor(np.asarray(dst.faces), dtype=torch.int32, device='cuda'))
        d, _, _ = b.unsigned_distance(torch.tensor(p, dtype=torch.float32, device='cuda'))
        return p, d.cpu().numpy().astype(np.float64)

    pm, dm = dist(M, C, n)                                     # the master's surface: how far the cut is from it
    _, dc = dist(C, M, n)                                      # the cut's surface: how far it is from the master
    st = lambda d: dict(p50=round(float(np.median(d)) * mpu, 4), p99=round(float(np.quantile(d, 0.99)) * mpu, 4),
                        max=round(float(d.max()) * mpu, 4))
    rec = dict(unit='m', master_to_cut=st(dm), cut_to_master=st(dc),
               lost_share=round(float((dm > 0.01 * size).mean()), 4))
    if wpath and os.path.exists(wpath):
        z = np.load(wpath)
        prot = z['w'][cKDTree(z['pos']).query(pm, workers=-1)[1]] > 0.45
        if prot.any():
            rec['protected_master_to_cut'] = st(dm[prot])
            rec['protected_lost_share'] = round(float((dm[prot] > 0.01 * size).mean()), 4)
        rec['weights'] = json.loads(str(z['rec']))
    json.dump(rec, open(out, 'w'), indent=1)
    print(f'[lod_weights] deviation {os.path.basename(lod_path)}: {rec}', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'deviation':
        deviation(a[1], a[2], a[3], a[4], float(a[5]) if len(a) > 5 else 1.0)
    else:
        sys.exit(__doc__)
