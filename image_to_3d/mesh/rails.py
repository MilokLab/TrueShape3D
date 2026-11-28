"""Find the railings on a culled mesh, take them out, and describe them as straight paths (runtime/envs/main/bin/python).

usage: rails.py <in.ply> <out.ply> <rails.json> [debug.glb] [solid]
  solid: the input is one closed surface (solidify.py) — there every open sheet is a slab ~1.5 voxels thick, as thin
         as a tube, so "thin" is not enough: a face counts as thin only where the solid behind it is a tube, not a
         slab (tube_frac: from the middle of its thickness, rays along the surface in 8 directions; in a tube two
         thirds of them meet the wall within the thickness, in a slab almost none do)

Lengths quoted below are unit-cube values for the 20 m yacht; in the solid mode the code holds them in metres and
converts through MPU (env: metres per unit = the vessel's length / the model's length extent), so a 6 m daysailer and
a 240 m tanker get the same physical thresholds (tube < 0.12 m thick, 0.06 m clear of the body, 1.2 m stanchion pitch).

The generator draws railings as blobby, bent tubes (a rail that should run straight sags or bows). They are found
without any hand-given place, from the mesh alone:
  1 thickness past the skin: each face's inward ray, skipping the other side of its own skin (≤ 0.001), to the next
    wall — tubes are thin (< 0.004), hull walls are not, open sheets have nothing behind
  2 free-standing: thin faces farther than 0.003 from the thick body (a rail stands in the air above a deck; a hull
    crease or a window frame is thin too but lies on the body)
  3 connected thin regions holding enough free-standing faces (≥ 12 %), long, flat (horizontal extent ≥ 1.5 ×
    vertical: masts and antennas are left alone), tube-like (area / extent < 0.03: plates are left alone) and with open
    space on their inboard side (horizontal rays toward the middle of the boat travel ≥ 0.006: a strake on the hull
    has the hull right behind it) and a deck close below (≥ half their top within 0.07 of a surface straight down)
    are railings
  Not found: railings finer than the remesh skin (≈ 2 cm) — their two skins are all there is, nothing behind them.
Each railing becomes one path: points binned along it, the top of each bin kept, the plan smoothed (5-bin moving
average), the height a quadratic of the distance along it (fitted twice, points off by 2σ dropped), simplified into
straight runs (Ramer–Douglas–Peucker, 0.0025) and tidied (bends under 10° merged, spikes over 90° next to a short
run removed): straight where the rail runs straight, bent only where it turns; stanchions along the
path down to the deck. Paths on the +X side (the side the side view saw) are kept and mirrored (a −X-only one is mirrored
over; one found on both sides counts once); paths crossing the centre line are cut at x = 0 and mirrored. Axes: the ply's (x beam, y up, z length), unit cube.
"""
import json
import sys

import numpy as np
import torch
import trimesh
import cumesh
from image_to_3d.mesh.bvh import BVH
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import os
MPU = float(os.environ.get('MPU', 20))   # metres per unit of the unit cube (the hull's length / its extent); 20 = the yacht
m2u = lambda metres: metres / MPU       # a length in metres → in the unit cube
THIN, FREE, SKIN = 0.004, 0.003, 0.001  # (the double-skin mode, unit cube, tuned on the 20 m yacht)


def thickness(bvh, c, n):
    hp, fid, t = bvh.ray_trace(c - n * 1e-5, -n)
    skin = (fid >= 0) & (t < SKIN)
    _, fid2, t2 = bvh.ray_trace(hp - n * 1e-5, -n)
    far = torch.full_like(t, 9.0)
    return torch.where(skin, torch.where(fid2 >= 0, t + t2, far), torch.where(fid >= 0, t, far)).cpu().numpy()


def tube_frac(bvh, c, n, t, k=8, chunk=500000):
    """Share of k directions along the surface in which a ray from the middle of the thickness meets a wall within it."""
    out = torch.zeros(len(c), device='cuda')
    tt = torch.tensor(t, dtype=torch.float32, device='cuda').clamp(max=m2u(1.0))
    for s in range(0, len(c), chunk):
        cc, nn, th = c[s:s + chunk], n[s:s + chunk], tt[s:s + chunk]
        a = torch.where(nn[:, :1].abs() < 0.9, torch.tensor([[1.0, 0, 0]], device='cuda'), torch.tensor([[0, 1.0, 0]], device='cuda'))
        u = torch.nn.functional.normalize(torch.cross(nn, a, dim=1), dim=1)
        w = torch.cross(nn, u, dim=1)
        mid = cc - nn * (th / 2)[:, None]
        hits = torch.zeros(len(cc), device='cuda')
        for j in range(k):
            ang = np.pi * j / k                                  # (a direction and its opposite behave alike)
            d = u * np.cos(ang) + w * np.sin(ang)
            _, fid, dd = bvh.ray_trace(mid, d)
            hits += ((fid >= 0) & (dd < th)).float()
        out[s:s + chunk] = hits / k
    return out.cpu().numpy()


def rdp(p, eps):
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    ab = b - a
    L = np.linalg.norm(ab) + 1e-12
    q = p - a
    d = np.abs(ab[0] * q[:, 1] - ab[1] * q[:, 0]) / L          # (the 2D cross product; np.cross on 2D vectors is deprecated)
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([rdp(p[:i + 1], eps)[:-1], rdp(p[i:], eps)])
    return np.vstack([a, b])


def rdp3(p, eps):
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(1e-12, ab @ ab), 0, 1)
    d = np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([rdp3(p[:i + 1], eps)[:-1], rdp3(p[i:], eps)])
    return np.vstack([a, b])


def tidy(p, min_turn=10.0, spike=90.0):
    """Vertices turning less than min_turn° dropped (their neighbours joined by one straight run); a vertex turning more
    than spike° with a short run (< 3 % of the path) on either side dropped too — a spike, not a corner."""
    p = np.asarray(p, float)
    changed = True
    while changed and len(p) > 2:
        changed = False
        seg = np.diff(p, axis=0)
        L = np.linalg.norm(seg, axis=1)
        u = seg / (L[:, None] + 1e-12)
        turn = np.degrees(np.arccos(np.clip((u[:-1] * u[1:]).sum(1), -1, 1)))
        short = np.minimum(L[:-1], L[1:]) < 0.03 * L.sum()
        bad = (turn < min_turn) | ((turn > spike) & short)
        if bad.any():
            i = int(np.argmin(np.where(bad, turn if (turn[bad] < min_turn).any() else -turn, np.inf))) + 1
            p = np.delete(p, i, axis=0)
            changed = True
    return p


def path_of(P, bvh=None):
    """P: (N, 3) points of one railing (x, y up, z). → top-rail polyline (M, 3): the plan smoothed and folded into
    straight runs, the height a smooth quadratic along it."""
    xz = P[:, [0, 2]]
    ctr = xz.mean(0)
    u, s, vt = np.linalg.svd(xz - ctr, full_matrices=False)
    if s[0] > 3 * s[1]:                                  # an elongated run: order along its main direction
        par = (xz - ctr) @ vt[0]
    else:                                                # a bow or stern arc: order by angle around its centre,
        par = np.arctan2(xz[:, 1] - ctr[1], xz[:, 0] - ctr[0])        # starting at the arc's open side (widest gap)
        srt = np.sort(par)
        gaps = np.diff(np.r_[srt, srt[0] + 2 * np.pi])
        start = srt[(int(np.argmax(gaps)) + 1) % len(srt)]
        par = (par - start) % (2 * np.pi)
    nb = 30
    edges = np.linspace(par.min(), par.max(), nb + 1)
    top = []
    for i in range(nb):
        sel = (par >= edges[i]) & (par <= edges[i + 1])
        if sel.sum() < 3:
            continue
        q = P[sel]
        hi = q[q[:, 1] >= np.percentile(q[:, 1], 80)]
        top.append(np.median(hi, 0))
    top = np.array(top)
    if len(top) < 2:
        return None
    # the generated tops zigzag (stanchion heads, lumps): the plan smoothed by a moving average over 5 bins (ends kept)
    k = 5
    if len(top) > k:
        pad = np.r_[np.repeat(top[:1], k // 2, 0), top, np.repeat(top[-1:], k // 2, 0)]
        sm = np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode='valid') for j in range(3)], 1)
        sm[0], sm[-1] = top[0], top[-1]
        top = sm
    # the height: a smooth quadratic of the distance along the rail (a deck's sheer is a gentle curve), fitted, the
    # points more than 2σ off dropped, fitted again — the rail does not bob with the lumps of the generated one (the
    # deck straight below was tried: at a deck edge the ray hits the deck or the hull side below by turns, a sawtooth)
    sarc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(top[:, [0, 2]], axis=0), axis=1))]
    if len(top) >= 4:
        keep = np.ones(len(top), bool)
        for _ in range(2):
            c = np.polyfit(sarc[keep], top[keep, 1], 2)
            r = top[:, 1] - np.polyval(c, sarc)
            keep = np.abs(r) <= 2 * (r[keep].std() + 1e-9)
        top[:, 1] = np.polyval(c, sarc)
    # straight runs: Ramer–Douglas–Peucker (0.0025), then shallow bends merged and spikes removed
    return tidy(rdp3(top, m2u(0.05)))


def halves(path):
    """The part of a path on x ≥ 0 (a path on −X only is mirrored over first; a crossing one is cut at x = 0)."""
    if (path[:, 0] < 0).sum() > (path[:, 0] >= 0).sum():
        path = path * [-1, 1, 1]
    keep = path[:, 0] >= 0
    pts = []
    for i in range(len(path)):
        if keep[i]:
            pts.append(path[i])
        if i + 1 < len(path) and keep[i] != keep[i + 1]:
            a, b = path[i], path[i + 1]
            pts.append(a + a[0] / (a[0] - b[0]) * (b - a))
    return np.array(pts)


def symmetric(halfs):
    """Near-duplicate halves (the same railing found on both sides) dropped; each half and its mirror image, joined
    through the centre line when the half ends there."""
    uniq = []
    for h in sorted(halfs, key=len, reverse=True):
        if len(h) < 2:
            continue
        dup = False
        for u in uniq:
            d = np.linalg.norm(h[:, None] - u[None], axis=2).min(1).mean()
            if d < m2u(0.08):
                dup = True
                break
        if not dup:
            uniq.append(h)
    out = []
    for h in uniq:
        mir = h * [-1, 1, 1]
        if abs(h[0, 0]) < 1e-6:
            out.append(np.vstack([mir[::-1], h[1:]]))
        elif abs(h[-1, 0]) < 1e-6:
            out.append(np.vstack([h, mir[::-1][1:]]))
        else:
            out += [h, mir]
    return out


def main():
    src, out, js = sys.argv[1:4]
    dbg = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != 'solid' else None
    solid = 'solid' in sys.argv[4:]
    m = trimesh.load(src, process=False)
    V = np.asarray(m.vertices)
    F = np.asarray(m.faces)
    v = torch.tensor(V, dtype=torch.float32, device='cuda')
    f = torch.tensor(F, dtype=torch.int32, device='cuda')
    c = torch.tensor(np.asarray(m.triangles_center), dtype=torch.float32, device='cuda')
    n = torch.tensor(np.asarray(m.face_normals), dtype=torch.float32, device='cuda')
    bvh0 = BVH(v, f)
    if solid:
        _, fid, t = bvh0.ray_trace(c - n * 1e-5, -n)
        t = torch.where(fid >= 0, t, torch.full_like(t, 9.0)).cpu().numpy()
        thin = (t < m2u(0.12)) & (tube_frac(bvh0, c, n, t) >= 0.4)
    else:
        t = thickness(bvh0, c, n)
        thin = t < THIN
    print(f'[rails] thin (tube) faces: {thin.sum():,} of {len(F):,}', flush=True)
    dist, _, _ = BVH(v, torch.tensor(F[~thin], dtype=torch.int32, device='cuda')).unsigned_distance(c, return_uvw=True)
    free = thin & (dist.cpu().numpy() > (m2u(0.06) if solid else FREE))
    adj = m.face_adjacency
    at = adj[thin[adj[:, 0]] & thin[adj[:, 1]]]
    _, tlab = connected_components(coo_matrix((np.ones(len(at)), (at[:, 0], at[:, 1])), shape=(len(F), len(F))), directed=False)
    bvh_all = BVH(v, f)
    area = m.area_faces
    ctr_xz = V[:, [0, 2]].mean(0)
    rail = np.zeros(len(F), bool)
    halfs = []
    for k in np.unique(tlab[free]):
        idx = np.nonzero((tlab == k) & thin)[0]
        P = V[np.unique(F[idx].ravel())]
        ext = P.max(0) - P.min(0)
        horiz, vert = np.hypot(ext[0], ext[2]), ext[1]
        E = np.linalg.norm(ext)
        if not (len(idx) >= 20 and E > m2u(0.3) and free[idx].mean() > 0.12 and horiz > 1.5 * vert and area[idx].sum() / E < m2u(0.6)):
            continue
        # a railing has open space on its inboard side (the deck it guards); a strake or crease on the hull has the
        # hull right there: horizontal rays from its top toward the middle of the boat
        top = P[P[:, 1] >= np.percentile(P[:, 1], 70)]
        d = np.c_[ctr_xz[0] - top[:, 0], np.zeros(len(top)), ctr_xz[1] - top[:, 2]]
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        o = torch.tensor(top + d * m2u(0.05), dtype=torch.float32, device='cuda')
        _, hid, hd = bvh_all.ray_trace(o, torch.tensor(d, dtype=torch.float32, device='cuda'))
        hd = torch.where(hid >= 0, hd, torch.full_like(hd, 9.0)).cpu().numpy()
        if np.median(hd) < m2u(0.12):
            continue
        # and it stands on a deck: straight down from its top there is a surface close below (a chine strake low on
        # the hull has air under it, the hull narrowing away)
        dn = torch.tensor([[0, -1, 0]] * len(top), dtype=torch.float32, device='cuda')
        _, did, dd = bvh_all.ray_trace(torch.tensor(top - [0, m2u(0.05), 0], dtype=torch.float32, device='cuda'), dn)
        on_deck = ((did >= 0) & (dd < m2u(1.4))).float().mean().item()
        if on_deck < 0.5:
            continue
        rail[idx] = True
        p = path_of(P, bvh_all)
        if p is not None:
            halfs.append(halves(p))
    paths = [q.tolist() for q in symmetric(halfs)]
    # the −X side's own railings go too (the mirrored +X ones replace them)
    # the holes left (by the railings' feet, by the culled skin) closed here on the GPU: Blender's fill takes minutes
    cm = cumesh.CuMesh()
    cm.init(v, torch.tensor(F[~rail], dtype=torch.int32, device='cuda'))
    cm.fill_holes(max_hole_perimeter=0.02)
    kv, kf = cm.read()
    kept = trimesh.Trimesh(kv.cpu().numpy(), kf.cpu().numpy(), process=False)
    kept.remove_unreferenced_vertices()
    kept.export(out)
    json.dump({'axes': 'x beam, y up, z length (ply)', 'paths': paths}, open(js, 'w'))
    # the faces taken out, as a mesh of their own: cut_near.py takes the same railings out of a denser version
    trimesh.Trimesh(V, F[rail], process=False).export(out[:-4] + '_removed.ply')
    print(f'[rails] {rail.sum():,} railing faces taken out of {len(F):,}; {len(paths)} straight paths → {js}', flush=True)
    if dbg:
        col = np.tile([200, 200, 200, 255], (len(F), 1)).astype(np.uint8)
        col[rail] = [230, 40, 40, 255]
        trimesh.Trimesh(V, F, face_colors=col, process=False).export(dbg)


if __name__ == '__main__':
    main()
