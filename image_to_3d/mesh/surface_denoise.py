"""The closed surface's voxel-scale stair taken out, its larger shape and its folds kept — no learned component
(runtime/envs/main/bin/python). Test stage (10-28 user: the generator's own fine stair along every edge, at its 768
grid, where Meshy's are straight; dual contouring stopped the closing from enlarging it, this takes it away).

usage: surface_denoise.py <in.ply> <out.ply> <voxel>
env:   SD_SIGMA_S (1.5 voxels: the spatial scale — shapes smaller than it are the stair), SD_SIGMA_R (0.3: the normal
       difference |n_i − n_j| at which a neighbour's say falls to e^−½), SD_ITERS (5), SD_VITERS (15: vertex updates),
       SD_MAX (0.5 voxel: no vertex moves farther), SD_K (24 neighbouring faces)

Rolling guidance normal filtering (Wang et al. 2015), then the vertices moved to fit the normals (Sun et al. 2007):
the guidance starts as the normals blurred over SD_SIGMA_S, then each round filters the ORIGINAL normals jointly by
the last round's — what is smaller than the scale never comes back, an edge larger than it is restored round by round.
A neighbour on a thin plate's far side (its normal facing away) has no say. On the shuttle, after dual contouring
and the face reduction: vertices moved 0.012 voxel (median), 0.39 (p99); within p99 0.27 / local 0.50 voxel of the
closed surface. Tried beside it and dropped (10-28): guided normal filtering (Zhang et al. 2015, a simplified patch
measure) and fold lines straightened first — both rougher (p99 0.44).
"""
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

SS = float(os.environ.get('SD_SIGMA_S', '1.5'))
SR = float(os.environ.get('SD_SIGMA_R', '0.3'))
IT = int(os.environ.get('SD_ITERS', '5'))
VIT = int(os.environ.get('SD_VITERS', '15'))
MAXV = float(os.environ.get('SD_MAX', '0.5'))
K = int(os.environ.get('SD_K', '24'))


def face_geo(V, F):
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = torch.cross(p1 - p0, p2 - p0, dim=1)
    A = n.norm(dim=1)
    return n / A.clamp(min=1e-20)[:, None], A, (p0 + p1 + p2) / 3


def joint(n_in, guide, A, nb, ws, chunk=1 << 19):
    """One joint bilateral pass: each face's normal from its neighbours' n_in, weighted by area, space and how close
    their GUIDANCE normals are to its own."""
    out = torch.empty_like(n_in)
    for s0 in range(0, len(n_in), chunk):
        sl = slice(s0, s0 + chunk)
        j = nb[sl]
        d2 = ((guide[sl][:, None, :] - guide[j]) ** 2).sum(-1)
        w = A[j] * ws[sl] * torch.exp(-d2 / (2 * SR ** 2))
        m = (w[..., None] * n_in[j]).sum(1)
        out[sl] = m / m.norm(dim=1, keepdim=True).clamp(min=1e-20)
    return out


def vertex_update(V, F, n, V0, cap):
    cnt = torch.zeros(len(V), device=V.device).index_add_(0, F.reshape(-1), torch.ones(F.numel(), device=V.device))
    for _ in range(VIT):
        _, _, c = face_geo(V, F)
        acc = torch.zeros_like(V)
        for j in range(3):
            acc.index_add_(0, F[:, j], n * ((n * (c - V[F[:, j]])).sum(1, keepdim=True)))
        V = V + acc / cnt.clamp(min=1)[:, None]
        d = V - V0
        V = V0 + d * (cap / d.norm(dim=1, keepdim=True).clamp(min=1e-20)).clamp(max=1.0)
    return V


def denoise(V, F, voxel, sigma_s=SS, k=K, max_voxels=MAXV):
    """V [n, 3] float32 cuda, F [m, 3] long cuda → V moved (rolling guidance, then the vertex update), and the record."""
    global SS
    SS = sigma_s
    V0 = V.clone()
    cap = max_voxels * voxel
    n0, A, c = face_geo(V, F)
    _, nbn = cKDTree(c.cpu().numpy()).query(c.cpu().numpy(), k=k, workers=-1)
    nb = torch.tensor(nbn.astype(np.int32), device='cuda').long()
    ws = torch.empty(nb.shape, device='cuda')
    for s0 in range(0, len(nb), 1 << 19):
        j = nb[s0:s0 + (1 << 19)]
        ws[s0:s0 + (1 << 19)] = torch.exp(-((c[s0:s0 + (1 << 19)][:, None, :] - c[j]) ** 2).sum(-1) / (2 * (SS * voxel) ** 2))
    g = torch.empty_like(n0)                                    # the start: a plain spatial blur
    for s0 in range(0, len(n0), 1 << 19):
        j = nb[s0:s0 + (1 << 19)]
        side = ((n0[j] * n0[s0:s0 + (1 << 19)][:, None, :]).sum(-1) > 0).float()
        q = ((A[j] * ws[s0:s0 + (1 << 19)] * side)[..., None] * n0[j]).sum(1)
        g[s0:s0 + (1 << 19)] = q / q.norm(dim=1, keepdim=True).clamp(min=1e-20)
    for _ in range(IT):
        g = joint(n0, g, A, nb, ws)
    V = vertex_update(V, F, g, V0, cap)
    mv = (V - V0).norm(dim=1) / voxel
    return V, dict(sigma_s=sigma_s, sigma_r=SR, iters=IT, k=k, max_voxels=max_voxels,
                   moved_voxels={'median': round(float(mv.median()), 3),
                                 'p99': round(float(torch.quantile(mv[torch.randperm(len(mv), device='cuda')[:1000000]], 0.99)), 3)})


def main():
    src, out, voxel = sys.argv[1], sys.argv[2], float(sys.argv[3])
    t0 = time.time()
    msh = trimesh.load(src, force='mesh', process=False)
    V = torch.tensor(np.asarray(msh.vertices), dtype=torch.float32, device='cuda')
    F = torch.tensor(np.asarray(msh.faces), dtype=torch.long, device='cuda')
    V, rec = denoise(V, F, voxel)
    trimesh.Trimesh(V.cpu().numpy(), np.asarray(msh.faces), process=False).export(out)
    rec.update(faces=int(len(F)), seconds=round(time.time() - t0, 1))
    print(f'[surface_denoise] {json.dumps(rec)}', flush=True)


if __name__ == '__main__':
    main()
