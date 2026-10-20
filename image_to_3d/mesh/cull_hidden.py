"""Remove the faces no outside view can see (run with runtime/envs/main/bin/python).

usage: cull_hidden.py <in.ply> <out.ply> [views, default 642] [resolution, default 2048]

o_voxel's remesh contours the unsigned distance around the generated surface, so every wall comes out as a thin skin:
an outer surface and, ~0.0002 of the unit cube behind it (≈ 4 mm on a 20 m hull), an inner one facing the other way.
The inner one is never seen, yet holds about half the faces — and it makes every wall "thin" for any thickness test.
The mesh is rendered (orthographic, face ids) from directions spread evenly over the sphere; a face that shows in any
of them is kept. What can be seen through an opening (a cabin through a window hole) stays.
"""
import sys
import time

import numpy as np
import torch
import trimesh
from image_to_3d import raster as dr


def fibonacci(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    a = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


def main():
    src, out = sys.argv[1], sys.argv[2]
    nv = int(sys.argv[3]) if len(sys.argv) > 3 else 642
    res = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
    t0 = time.time()
    m = trimesh.load(src, process=False)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces)
    ctr = (V.max(0) + V.min(0)) / 2
    half = np.linalg.norm(V.max(0) - V.min(0)) / 2 * 1.02
    v = torch.tensor((V - ctr) / half, dtype=torch.float32, device='cuda')
    f = torch.tensor(F, dtype=torch.int32, device='cuda')
    ctx = dr.RasterizeCudaContext()
    seen = torch.zeros(len(F) + 1, dtype=torch.bool, device='cuda')
    # a face counts only when seen from its front: an inner-skin face that leaks through at a grazing angle shows its
    # back (its normal points into the solid, away from any outside camera)
    fn = torch.tensor(np.asarray(m.face_normals), dtype=torch.float32, device='cuda')
    for d in fibonacci(nv):
        d = d / np.linalg.norm(d)
        up = np.array([0, 1, 0]) if abs(d[1]) < 0.9 else np.array([1, 0, 0])
        r = np.cross(up, d); r /= np.linalg.norm(r)
        u = np.cross(d, r)
        # camera out at +d looking back along −d: depth = −(v·d), nearer = smaller, scaled into the clip range
        M = torch.tensor(np.stack([r, u, -d]), dtype=torch.float32, device='cuda')
        p = v @ M.T
        clip = torch.cat([p[:, :2], p[:, 2:3] * 0.5, torch.ones_like(p[:, :1])], 1)
        rast, _ = dr.rasterize(ctx, clip[None].contiguous(), f, (res, res))
        ids = rast[0, ..., 3].long().flatten()
        ids = torch.unique(ids[ids > 0])
        front = (fn[ids - 1] @ torch.tensor(d, dtype=torch.float32, device='cuda')) > 0.02
        seen[ids[front]] = True
    keep = seen[1:].cpu().numpy()
    k = trimesh.Trimesh(V, F[keep], process=False)
    k.remove_unreferenced_vertices()
    k.export(out)
    print(f'[cull] {len(F):,} → {keep.sum():,} faces seen from {nv} directions at {res}² ({time.time() - t0:.0f} s) → {out}', flush=True)


if __name__ == '__main__':
    main()
