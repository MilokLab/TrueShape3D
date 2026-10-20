"""A generated mesh made into one closed, single-layer surface (runtime/envs/main/bin/python).

usage: solidify.py <in.ply | raw.pt> <out.ply> [grid, default 1024] [thickness in voxels, default 0.75]
env:   VIEWS=<views dir> (image_to_3d/views/prepare_views.py's, with transforms.json): the model checked against the input pictures
       (silhouette edit, see below); VIEW_IDS (default "0,1": the views the generator was given)
       MIRROR (1 | 0, default 1): the distance grid's +X half (the side the side view saw) copied onto −X about the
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

Silhouette edit (VIEWS given) — the input pictures are the reference, the model is made to agree with them as a whole,
not part by part. Every voxel is projected into each view with the generator's own cameras (transforms.json; the
generator frame (x, y, z) is the cameras' world (x, −z, y), measured: 93 % / 99 % of a daysailer's vertices inside the
front / side alpha):
  carve   solid where any view's picture is empty (alpha dilated 4 px against edge error) → removed: what the
          generator made up, or bent out of the drawn outline
  add     inside every view's picture (the visual hull of the views) and seen in at least one view where the model
          covers nothing (missing pixels in pieces of ≥ 40 px) → filled in: what the generator dropped — a mast is the
          column where the front and side views' vertical lines cross, a sail the thin plate where the side view's
          triangle meets the front view's sliver — thinned to its middle ±1 voxel along the line of sight of the
          view that alone shows it (two views cannot tell its depth; the hull allows a wedge 30 cm thick)
  colour  the added voxels' colours read from the view that sees them most squarely → <out>_added.npz (positions,
          rgb) for bake.py, whose colour volume has nothing there
The grid is grown to hold the visual hull (sails above the hull) before the distance is computed.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh
import cumesh
from scipy import ndimage
from skimage import measure


def load_views(vdir, ids):
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    out = []
    for i in ids:
        fr = meta['frames'][i]
        a = np.asarray(__import__('PIL.Image', fromlist=['Image']).open(os.path.join(vdir, fr['file_path'])).convert('RGBA'))
        out.append(dict(alpha=a[..., 3] > 127, rgb=a[..., :3].astype(np.float32) / 255, S=a.shape[0],
                        w2c=np.linalg.inv(np.array(fr['transform_matrix'], np.float64)),
                        c2w=np.array(fr['transform_matrix'], np.float64), fov=meta['camera_angle_x']))
    return out


def project(v, P):
    """Generator-frame points (N, 3) → pixel (u, v) in view v (torch, on the GPU)."""
    W = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
    w2c = torch.tensor(v['w2c'], dtype=torch.float32, device=P.device)
    c = W @ w2c[:3, :3].T + w2c[:3, 3]
    f = (v['S'] / 2) / np.tan(v['fov'] / 2)
    return v['S'] / 2 + f * c[:, 0] / -c[:, 2], v['S'] / 2 - f * c[:, 1] / -c[:, 2]


def inside(v, mask, P):
    u, w = project(v, P)
    S = v['S']
    ok = (u >= 0) & (u < S) & (w >= 0) & (w < S)
    res = torch.zeros(len(P), dtype=torch.bool, device=P.device)
    res[ok] = mask[w[ok].long(), u[ok].long()]
    return res


def hull_box(views, k=160):
    """The box of the views' visual hull, sampled on a k³ grid over the unit cube (generator frame)."""
    g = torch.linspace(-0.5, 0.5, k, device='cuda')
    P = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    keep = torch.ones(len(P), dtype=torch.bool, device='cuda')
    for v in views:
        keep &= inside(v, torch.tensor(v['alpha'], device='cuda'), P)
    q = P[keep].cpu().numpy()
    pad = 2.0 / k
    return q.min(0) - pad, q.max(0) + pad


def silhouette_edit(views, solid, lo, h, n, out):
    t = time.time()
    lo_t = torch.tensor(lo, dtype=torch.float32, device='cuda')
    gy, gz = torch.meshgrid(torch.arange(n[1], device='cuda', dtype=torch.float32),
                            torch.arange(n[2], device='cuda', dtype=torch.float32), indexing='ij')
    slab = lambda i: torch.stack([torch.full_like(gy, float(i)), gy, gz], -1).reshape(-1, 3) * h + lo_t
    alpha = [torch.tensor(v['alpha'], device='cuda') for v in views]
    dil = [torch.tensor(ndimage.binary_dilation(v['alpha'], iterations=4), device='cuda') for v in views]
    # what the model covers in each view
    cov = [torch.zeros_like(a) for a in alpha]
    for i in range(n[0]):
        s = torch.tensor(solid[i].ravel(), device='cuda')
        if not s.any():
            continue
        P = slab(i)[s]
        for v, c in zip(views, cov):
            u, w = project(v, P)
            ok = (u >= 0) & (u < v['S']) & (w >= 0) & (w < v['S'])
            c[w[ok].long(), u[ok].long()] = True
    missing = []
    for v, c in zip(views, cov):
        mm = v['alpha'] & ~ndimage.binary_dilation(c.cpu().numpy(), iterations=2)
        lab, k = ndimage.label(mm)
        if k:
            sizes = ndimage.sum(np.ones_like(lab), lab, range(1, k + 1))
            mm = np.isin(lab, 1 + np.nonzero(sizes >= 40)[0])
        missing.append(torch.tensor(mm, device='cuda'))
    # the axis each view looks along, in the generator frame (world x, y, z = frame x, −z, y)
    axes = []
    for v in views:
        f = -v['c2w'][:3, 2]
        axes.append([0, 2, 1][int(np.argmax(np.abs(f)))])
    adds = [np.zeros(n, bool) for _ in views]
    carved = np.zeros(n, bool)
    for i in range(n[0]):
        P = slab(i)
        hull = torch.ones(len(P), dtype=torch.bool, device='cuda')
        out_any = torch.zeros(len(P), dtype=torch.bool, device='cuda')
        miss = []
        for v, a, d, ms in zip(views, alpha, dil, missing):
            hull &= inside(v, a, P)
            out_any |= ~inside(v, d, P)
            miss.append(inside(v, ms, P))
        s_ = torch.tensor(solid[i].ravel(), device='cuda')
        for k, mk in enumerate(miss):
            adds[k][i] = (hull & mk & ~s_).reshape(n[1], n[2]).cpu().numpy()
        carved[i] = (s_ & out_any).reshape(n[1], n[2]).cpu().numpy()
    # two views cannot tell a part's depth along a view's line of sight: what a view alone shows is a thin part
    # (a sail, a mast, a keel) — kept as its middle ±1 voxel along that view's axis, not the wedge the hull allows
    added = np.zeros(n, bool)
    for k, A in enumerate(adds):
        ax = axes[k]
        other = 1 if ax != 1 else 0
        for j0 in range(0, n[other], 64):
            sl = [slice(None)] * 3
            sl[other] = slice(j0, j0 + 64)
            B = A[tuple(sl)]
            if not B.any():
                continue
            shape = [1, 1, 1]
            shape[ax] = B.shape[ax]
            idx = np.arange(B.shape[ax], dtype=np.float32).reshape(shape)
            cnt = B.sum(ax, keepdims=True)
            mid = (B * idx).sum(ax, keepdims=True) / np.maximum(cnt, 1)
            added[tuple(sl)] |= B & (np.abs(idx - mid) <= 1.0)
    solid = (solid & ~carved) | added
    # colours of the added voxels from the view that faces them most squarely (the view's own colour where it sees them)
    idx = np.argwhere(added)
    if len(idx):
        P = torch.tensor(idx * h + lo, dtype=torch.float32, device='cuda')
        rgb = torch.zeros(len(P), 3, device='cuda')
        got = torch.zeros(len(P), dtype=torch.bool, device='cuda')
        for v, ms in sorted(zip(views, missing), key=lambda t: -int(t[1].sum())):
            u, w = project(v, P)
            ok = (u >= 0) & (u < v['S']) & (w >= 0) & (w < v['S']) & ~got
            ok[ok.clone()] &= torch.tensor(v['alpha'], device='cuda')[w[ok].long(), u[ok].long()]
            rgb[ok] = torch.tensor(v['rgb'], device='cuda')[w[ok].long(), u[ok].long()]
            got |= ok
        np.savez_compressed(out[:-4] + '_added.npz', pos=P.cpu().numpy(), rgb=rgb.cpu().numpy())
    print(f'[solidify] silhouette edit: carved {carved.sum():,}, added {added.sum():,} voxels; missing px per view '
          f'{[int(m.sum()) for m in missing]} ({time.time() - t:.0f} s)', flush=True)
    return solid, added, carved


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
    vdir = os.environ.get('VIEWS')
    views = load_views(vdir, [int(i) for i in os.environ.get('VIEW_IDS', '0,1').split(',')]) if vdir else []
    vlo, vhi = V.min(0), V.max(0)
    if views:
        hl, hh = hull_box(views)
        vlo, vhi = np.minimum(vlo, hl), np.maximum(vhi, hh)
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
    added = carved = None
    if views:
        solid, added, carved = silhouette_edit(views, solid, lo, h, n, out)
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
    if added is not None:
        field[added] = np.minimum(field[added], -0.5 * h)
        field[carved] = np.maximum(field[carved], 0.5 * h)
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
