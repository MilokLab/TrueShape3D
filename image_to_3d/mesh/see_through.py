"""How much a shape opens up against another: the views through holes (runtime/envs/main/bin/python).

usage: see_through.py <reference raw.pt | .ply> <candidate raw.pt | .ply> [directions, 162] [resolution, 512] [cells, 2]
       [views dir: count only where the drawings hold the reference's surface]

Both shapes rendered (orthographic depth, the same frame) from directions spread over the sphere; where the reference
shows its surface and the candidate's nearest surface lies more than `cells` structure cells (1/32 of the unit cube)
deeper, the candidate is seen into — a hole (10-18: stage 4's regeneration opened the green owl's back, bottom and
sides where stage 1's shape was closed; the counts of open edges and of filled cavities could not see it, the generated
skins being open sheets either way). A carve that only moves the surface in by a cell is not counted.
→ share of the reference's covered pixels seen into, over all directions (and the worst direction's share).
"""
import sys

import numpy as np
import torch
from image_to_3d import raster as dr


def load(path):
    if path.endswith('.pt'):
        r = torch.load(path, weights_only=False)
        return np.asarray(r['vertices'], np.float64), np.asarray(r['faces'], np.int64)
    import trimesh
    m = trimesh.load(path, force='mesh', process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def fibonacci(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    a = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


def depths(V, F, ctr, half, dirs, res):
    """Per direction the nearest surface's depth on a res² orthographic picture (inf where nothing)."""
    ctx = dr.RasterizeCudaContext()
    v = torch.tensor((V - ctr) / half, dtype=torch.float32, device='cuda')
    f = torch.tensor(F, dtype=torch.int32, device='cuda')
    out = []
    for d in dirs:
        up = np.array([0, 1, 0]) if abs(d[1]) < 0.9 else np.array([1, 0, 0])
        r = np.cross(up, d); r /= np.linalg.norm(r)
        u = np.cross(d, r)
        M = torch.tensor(np.stack([r, u, -d]), dtype=torch.float32, device='cuda')
        p = v @ M.T
        clip = torch.cat([p[:, :2], p[:, 2:3] * 0.5, torch.ones_like(p[:, :1])], 1)
        rast, _ = dr.rasterize(ctx, clip[None].contiguous(), f, (res, res))
        z = torch.where(rast[0, ..., 3] > 0, rast[0, ..., 2] * 2, torch.full_like(rast[0, ..., 2], float('inf')))
        out.append(z)
    return out


def hull_test(views_dir, tol_px=6):
    """points (generator frame) → inside every drawn view's outline (dilated by tol_px at 512, the carve's own
    tolerance — stage4_prep CARVE_TOL)."""
    from PIL import Image
    from scipy import ndimage
    from image_to_3d.parts import part_split as PS
    vl, fov = PS.views_of(views_dir)
    masks = []
    for f, c2w in vl:
        a = np.asarray(Image.open(f'{views_dir}/{f}').convert('RGBA').resize((PS.R, PS.R), Image.BILINEAR))[..., 3] > 127
        masks.append((c2w, ndimage.binary_dilation(a, iterations=tol_px)))

    def inside(P):
        ok = np.ones(len(P), bool)
        for c2w, m in masks:
            uv = PS.project(P, c2w, fov).astype(int)
            inb = (uv[:, 0] >= 0) & (uv[:, 0] < PS.R) & (uv[:, 1] >= 0) & (uv[:, 1] < PS.R)
            ok &= inb & m[np.clip(uv[:, 1], 0, PS.R - 1), np.clip(uv[:, 0], 0, PS.R - 1)]
        return ok
    return inside


def see_through(ref, cand, n=162, res=512, cells=2.0, views_dir=None):
    """(share of the reference's surface pixels seen into, worst direction's share). ref / cand: (V, F). With views_dir
    a pixel counts only where the reference's surface there lies inside every drawn view's outline: a part the
    drawings do not have, taken away (stage 4's purpose — a biplane's extra head wing), shows what was behind it
    rightly; a surface the drawings hold, gone, is a hole."""
    Va, Fa = ref
    ctr = (Va.max(0) + Va.min(0)) / 2
    half = np.linalg.norm(Va.max(0) - Va.min(0)) / 2 * 1.05
    dirs = fibonacci(n)
    za = depths(Va, Fa, ctr, half, dirs, res)
    zb = depths(*cand, ctr, half, dirs, res)
    tol = cells / 32 / half
    inside = hull_test(views_dir) if views_dir else None
    px = (torch.arange(res, device='cuda', dtype=torch.float32) + 0.5) / (res / 2) - 1   # pixel centres (raster.py)
    seen_into, cover, worst = 0, 0, 0.0
    for d, a, b in zip(dirs, za, zb):
        on = torch.isfinite(a)
        k = on & (b > a + tol)                       # (b inf: nothing at all where the reference has a surface — also a hole)
        if inside is not None and k.any():
            up = np.array([0, 1, 0]) if abs(d[1]) < 0.9 else np.array([1, 0, 0])
            r = np.cross(up, d); r /= np.linalg.norm(r)
            u = np.cross(d, r)
            iy, ix = torch.nonzero(k, as_tuple=True)
            x, y, z = px[ix].cpu().numpy(), px[iy].cpu().numpy(), a[iy, ix].cpu().numpy()
            P = ctr + half * (x[:, None] * r + y[:, None] * u - z[:, None] * d)      # the reference's surface point
            keep = torch.tensor(inside(P), device='cuda')
            k2 = torch.zeros_like(k)
            k2[iy[keep], ix[keep]] = True
            k = k2
        seen_into += int(k.sum()); cover += int(on.sum())
        worst = max(worst, float(k.sum()) / max(int(on.sum()), 1))
    return seen_into / max(cover, 1), worst


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 162
    res = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    cells = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
    vd = sys.argv[6] if len(sys.argv) > 6 else None
    s, w = see_through(a, b, n, res, cells, vd)
    print(f'[see_through] {sys.argv[2]} against {sys.argv[1]}: {s:.4f} of the surface seen into (worst direction {w:.4f})', flush=True)


if __name__ == '__main__':
    main()
