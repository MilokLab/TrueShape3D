"""A generated mesh made into one closed, single-layer surface (runtime/envs/main/bin/python).

usage: solidify.py <in.ply | raw.pt> <out.ply> [grid, default 1024] [thickness in voxels, default 0.75]
env:   MIRROR (1 | 0, default 1): the distance grid's +X half (the side the side view saw) copied onto −X about the
       box's mid-plane — the result symmetric, as blender_fix.py's symmetrize made it

The generator's surfaces come as double skins — two sheets ~0.0002 apart — and open shells. Smoothing and adaptive
remeshing assume one closed surface: on the double skin they push the two sheets through each other (patchy
shading) and wipe thin parts as noise. So the mesh is turned into a solid first:
  1 unsigned distance from the points of a voxel grid over the model's box (GPU BVH) — a voxel within `thickness`
    voxels of the surface is solid: every sheet becomes a slab at least one voxel thick, the two skins one slab
  2 enclosed cavities filled (binary fill holes): a closed hull becomes solid; and (SOLID_FILL=close, default) the
    slab's own gaps closed by SOLID_CLOSE voxels first, so a hollow body whose skin has small gaps is filled too
  3 the zero level of (distance − thickness), cavities counted as inside, contoured once (marching cubes): the level
    falls between grid points where the offset surface really is — one watertight surface without stair steps.
    Contoured at SOLID_LEVEL voxels (default 1.25; 0 = at the thickness, as before 10-21) and moved back in to the
    thickness along the distance's gradient: under one voxel off the surface the unsigned distance's fold is inside the
    grid edges and the surface came in bands like contour lines (a car's bonnet; neighbour-face angle mean 5.9° → 2.9°)
Axes and scale unchanged.
(The silhouette edit against the pictures, --silhouette, experimental since 10-01 and off, taken out 10-27.)
"""
import os
import sys
import time

import numpy as np
import torch
import trimesh
import cumesh
from scipy import ndimage
from skimage import measure


def main():
    src, out = sys.argv[1], sys.argv[2]
    R = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    th = float(sys.argv[4]) if len(sys.argv) > 4 else 0.75
    t0 = time.time()
    if src.endswith('.pt'):
        r = torch.load(src, weights_only=False)
        m = trimesh.Trimesh(r['vertices'].float().numpy(), r['faces'].numpy(), process=False)
    else:
        m = trimesh.load(src, process=False)
    V = np.asarray(m.vertices, np.float64)
    h = 1.0 / R
    vlo, vhi = V.min(0), V.max(0)
    lo = vlo - 3 * h
    n = np.ceil((vhi + 3 * h - lo) / h).astype(int)
    bvh = cumesh.cuBVH(torch.tensor(V, dtype=torch.float32, device='cuda'),
                       torch.tensor(np.asarray(m.faces), dtype=torch.int32, device='cuda'))
    dist = np.zeros(n, np.float32)
    xs = torch.arange(n[1], device='cuda', dtype=torch.float32)
    zs = torch.arange(n[2], device='cuda', dtype=torch.float32)
    gy, gz = torch.meshgrid(xs, zs, indexing='ij')
    for i in range(n[0]):                                  # one x-slab of the grid at a time
        p = torch.stack([torch.full_like(gy, float(i)), gy, gz], -1).reshape(-1, 3) * h + torch.tensor(lo, dtype=torch.float32, device='cuda')
        d, _, _ = bvh.unsigned_distance(p, return_uvw=True)
        dist[i] = d.reshape(n[1], n[2]).cpu().numpy()
    t1 = time.time()
    if __import__('os').environ.get('MIRROR', '1') == '1':
        cxi = ((V[:, 0].min() + V[:, 0].max()) / 2 - lo[0]) / h          # the mid-plane, in grid index
        src_i = np.clip(np.round(2 * cxi - np.arange(n[0])).astype(int), 0, n[0] - 1)
        lower = np.arange(n[0]) < cxi
        dist[lower] = dist[src_i[lower]]
    solid = dist < th * h
    filled = ndimage.binary_fill_holes(solid)
    t2 = time.time()
    if os.environ.get('SOLID_FILL', 'close') == 'close':
        # the skin's own gaps closed (gaps up to 2 × SOLID_CLOSE voxels bridged), its inside filled (10-18, the user's
        # pick of five on the green owl: "much cleaner" than the skin alone). Tried and dropped the same day: inside by
        # ray parity (the generator's inner partitions flipped it — a rough mass grew past the skin) and carving the
        # solid by the drawings' visual hull (a hollow shell carved is cut away). SOLID_FILL=none: the skin alone
        ins = ndimage.binary_fill_holes(ndimage.binary_closing(solid, iterations=int(os.environ.get('SOLID_CLOSE', '3'))))
        n_fill = int((ins & ~filled).sum())
        filled |= ins
        print(f'[solidify] the skin gaps closed and filled: +{n_fill:,} voxels ({time.time() - t2:.0f} s)', flush=True)
    # the distance itself, offset by the slab half-thickness, is the field (negative inside): contouring it lands
    # between grid points where the surface really is — no stair steps (a 0/1 grid, even blurred, leaves them as
    # diagonal ribs, and QEM then sees no flat panel anywhere); filled cavities count as deep inside
    # the level contoured at least SOLID_LEVEL voxels off the surface, then the vertices moved back in to `th` (10-21,
    # a car's bonnet in bands like contour lines): the unsigned distance folds at the surface, and a level under one
    # voxel off it has grid edges whose inner end lies past the fold — the crossing shifts with where the grid falls
    lv = max(th, float(os.environ.get('SOLID_LEVEL', '1.25')))
    field = np.where(filled & ~solid, -h, dist - lv * h).astype(np.float32)
    verts, faces, _, _ = measure.marching_cubes(field, 0.0)
    verts = verts * h + lo
    out_m = trimesh.Trimesh(verts, faces[:, ::-1], process=True)   # (skimage winds inward for a filled solid)
    if out_m.volume < 0:
        out_m.invert()
    if lv > th:
        # moved back in to `th` along the distance's own gradient (unit length, unfolded at the level contoured —
        # the mesh's vertex normals on marching-cubes slivers turned faces over), read at each vertex by central
        # differences of the grid; the filled cavity's flat -h and the slab are not where these vertices sit
        g = (out_m.vertices - lo) / h
        e = np.eye(3)
        grad = np.stack([ndimage.map_coordinates(dist, (g + 0.5 * e[k]).T, order=1, mode='nearest')
                         - ndimage.map_coordinates(dist, (g - 0.5 * e[k]).T, order=1, mode='nearest') for k in range(3)], 1) / h
        nrm = np.linalg.norm(grad, axis=1, keepdims=True)
        ok = nrm[:, 0] > 0.5                       # (a ridge of the distance: two surfaces equally near — left as it is)
        step = np.where(ok[:, None], grad / np.maximum(nrm, 1e-9), 0.0)
        out_m.vertices = out_m.vertices - step * ((lv - th) * h)
    out_m.export(out)
    print(f'[solidify] grid {n.tolist()} (voxel {h:.5f}), solid {solid.sum():,} → filled {filled.sum():,} voxels '
          f'({t1 - t0:.0f} s distance); {len(out_m.faces):,} faces, watertight {out_m.is_watertight} '
          f'({time.time() - t0:.0f} s) → {out}', flush=True)


if __name__ == '__main__':
    main()
