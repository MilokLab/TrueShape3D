"""How much a LOD's collapse should spare each vertex of the master, and how far a cut LOD lies from it (11-02 user: the
crane cut from 690k faces to 10k in one collapse lost its thin parts and folds; reduce with the boundaries and thin
structures protected).

usage: python -m image_to_3d.mesh.lod_weights weights <final.ply> <faces target> <out.npz> [shape.pt]
       python -m image_to_3d.mesh.lod_weights deviation <final.ply> <lod.ply> <weights.npz> <out.json> [metres per unit]

weights — per master vertex 0…CAP (blender_fix.py puts them in a vertex group the collapse reads inverted: a weight
  spares the vertex; measured on Blender 5.0, 11-02: a weight of exactly 1 locks it — the rest of a half-protected grid
  went to one vertex at any factor — and 0.3 / 0.6 / 0.9 at factor 1 kept the protected half 6 / 9 / 10 times denser,
  so the weights stop at CAP = 0.9):
    thin      the wall's thickness along the inward normal (a ray to the first face it leaves through) against the
              target's mean edge L: 1 at ≤ 0.5 L, 0 from 2 L — what the target is too coarse to keep two sides of
    fold      the sharpest dihedral angle at the vertex: 0 below 20°, 1 from 45°
    edge      an open boundary's vertices
    part      stage 6's part boundaries (shape.pt's sibling shape_parts.npz; an imported glb has none)
  the vertex's weight the largest of them × CAP.
deviation — surface samples of each against the other (both ways), in metres: p50 / p99 / max, the protected region's
  p99, and the master's share farther than 1 % of the size from the cut (what the cut lost).
"""
import json
import os
import sys

import numpy as np
import torch
import trimesh

CAP = float(os.environ.get('LOD_WEIGHT_CAP', '0.9'))


def ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def weights(mesh_path, target, out, shape_pt=None):
    from image_to_3d.mesh.bvh import BVH
    m = trimesh.load(mesh_path, force='mesh', process=False)
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    N = np.asarray(m.vertex_normals, np.float64)
    L = float(np.sqrt(4 * m.area / (np.sqrt(3) * max(target, 1))))         # the target's mean edge (equilateral)
    size = float(np.ptp(V, 0).max())
    # thin: inward rays from just inside each vertex; the first face left through (its normal along the ray)
    Vt, Ft = torch.tensor(V, dtype=torch.float32, device='cuda'), torch.tensor(F, dtype=torch.int32, device='cuda')
    bvh = BVH(Vt, Ft)
    T = Vt[Ft.long()]
    FN = torch.nn.functional.normalize(torch.linalg.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), dim=1)
    d = -torch.tensor(N, dtype=torch.float32, device='cuda')
    eps = 1e-4 * size
    thick = np.full(len(V), np.inf)
    for s in range(0, len(V), 1 << 20):
        o = Vt[s:s + (1 << 20)] + eps * d[s:s + (1 << 20)]
        _, f, t = bvh.ray_trace(o, d[s:s + (1 << 20)])
        f = f.long()
        ok = (f >= 0) & ((FN[f.clamp_min(0)] * d[s:s + (1 << 20)]).sum(1) > 0)
        thick[s:s + (1 << 20)] = np.where(ok.cpu().numpy(), (t + eps).cpu().numpy(), np.inf)
    thin = 1.0 - ramp(thick, 0.5 * L, 2.0 * L)
    # fold: the sharpest dihedral at the vertex
    fold = np.zeros(len(V))
    if len(m.face_adjacency):
        ang = np.degrees(m.face_adjacency_angles)
        e = m.face_adjacency_edges
        np.maximum.at(fold, e[:, 0], ang)
        np.maximum.at(fold, e[:, 1], ang)
    fold = ramp(fold, 20.0, 45.0)
    # open boundary: edges of one face
    edges = np.sort(m.edges, axis=1)
    _, inv, cnt = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    edge = np.zeros(len(V))
    one = edges[cnt[inv.reshape(-1)] == 1]
    edge[one.reshape(-1)] = 1.0
    # stage 6's part boundaries
    part = np.zeros(len(V))
    how_part = 'none'
    sp = os.path.join(os.path.dirname(shape_pt or ''), 'shape_parts.npz')
    if shape_pt and os.path.exists(shape_pt) and os.path.exists(sp):
        from scipy.spatial import cKDTree
        Vs = torch.load(shape_pt, weights_only=False)['vertices'].float().numpy()
        vp = np.load(sp)['vpart'].astype(np.int64)
        if len(vp) == len(Vs):
            lab = vp[cKDTree(Vs).query(V, workers=-1)[1]]
            eu = m.edges_unique
            diff = lab[eu[:, 0]] != lab[eu[:, 1]]
            part[eu[diff].reshape(-1)] = 1.0
            how_part = 'stage 6 parts'
    w = CAP * np.max(np.stack([thin, fold, edge, part]), 0)
    rec = dict(target=int(target), mean_edge=round(L, 6), cap=CAP, parts=how_part,
               share=dict(thin=round(float((thin > 0.5).mean()), 4), fold=round(float((fold > 0.5).mean()), 4),
                          edge=round(float((edge > 0.5).mean()), 4), part=round(float((part > 0.5).mean()), 4),
                          protected=round(float((w > 0.45).mean()), 4)))
    np.savez(out, pos=V.astype(np.float32), w=w.astype(np.float32), rec=json.dumps(rec))
    print(f'[lod_weights] {len(V):,} vertices → {out}: {rec}', flush=True)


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
    if a[0] == 'weights':
        weights(a[1], int(a[2]), a[3], a[4] if len(a) > 4 else None)
    elif a[0] == 'deviation':
        deviation(a[1], a[2], a[3], a[4], float(a[5]) if len(a) > 5 else 1.0)
    else:
        sys.exit(__doc__)
