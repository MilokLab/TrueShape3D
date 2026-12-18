"""A surface reduced to a face count the way hand-made meshes are laid out (12-19 user, chosen against Meshy 7's g80 at
100 k faces): triangles gathered where the surface bends, large and long along the grain where it does not. The
master (post_mesh's hull, from the dense surface) and each LOD (make_asset's lod step, from the master) are made by it.

usage: python -m image_to_3d.mesh.reduce <in.ply> <out.ply> <faces> <voxel> [sym=0|1] [ref=<the fitted surface, in.ply>]
  → out.ply (not yet guarded: post_mesh --guard after it, as before), out.ply.json its record

  1 half       a mirror-symmetric object (sym=1, make_asset's mirror()) cut at the box's middle x (blender_fix's plane):
               the +X half reduced, the −X made from it at the end — the two sides one mesh's
  2 importance how far a vertex's surroundings bend: the unit normals within 1.5 target mean edges L summed (the
               generator's stair first eased over 3 source edges), 1 − |mean| from 0.003 (0.1) to 0.04 (1) — the
               wheels, handles and creases 1, wide panels 0.1; a thin wall (thicker than 0.5 L inward: 1, from 2 L: 0,
               lod_weights' measure before) 1 too
  3 reduce     pmp's quadric decimation (runtime/bin/pmp_reduce, setup/pmp_reduce): a collapse's error × the removed
               vertex's importance; folds over 40° kept as lines; a new edge refused where the reference normals at
               its ends differ by more than 10° (the grain — long along a surface that does not bend, short across one
               that does; edges under 1.5 L exempt, none over 8 L), eased ×1.25 while the face count is not reached
               — the face count is the input, the angle follows it
  4 fit        each vertex onto a quadric fitted to the reference surface within its own triangles' mean edge (ripples
               shorter than its triangles out, the bends kept); a vertex whose move makes faces cross put back
  5 mirror     the half and its mirror image, the plane's vertices shared
(12-19 tests, test/lodtest_1218: the sedan at 100 k — its large triangles' length / width 2.88 against g80's 2.89, the
seams between them bent less than g80's; part boundaries held as lines left zigzags along the windows, so they are
not used — a part boundary is a fold the 40° lines keep.)
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp
import trimesh

from image_to_3d import paths

TOOL = os.environ.get('PMP_REDUCE', os.path.join(paths.HOME, 'bin', 'pmp_reduce'))
GRAIN = float(os.environ.get('REDUCE_GRAIN', '10'))      # the grain limit's start, degrees


def available():
    return os.path.exists(TOOL)


def mean_edge(area, faces):
    """The mean edge of `faces` equilateral triangles over `area`."""
    return float(np.sqrt(4 * area / (np.sqrt(3) * max(faces, 1))))


def thinness(V, F, L):
    """Per vertex 0…1: 1 where the wall inward is thinner than 0.5 L, 0 from 2 L (a ray along the inward normal to the
    first face it leaves through — lod_weights.py's measure, 11-02)."""
    import torch
    from image_to_3d.mesh.bvh import BVH
    N = np.asarray(trimesh.Trimesh(V, F, process=False).vertex_normals, np.float64)
    Vt, Ft = torch.tensor(V, dtype=torch.float32, device='cuda'), torch.tensor(F, dtype=torch.int32, device='cuda')
    bvh = BVH(Vt, Ft)
    T = Vt[Ft.long()]
    FN = torch.nn.functional.normalize(torch.linalg.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), dim=1)
    d = -torch.tensor(N, dtype=torch.float32, device='cuda')
    eps = 1e-4 * float(np.ptp(V, 0).max())
    thick = np.full(len(V), np.inf)
    for s in range(0, len(V), 1 << 20):
        o = Vt[s:s + (1 << 20)] + eps * d[s:s + (1 << 20)]
        _, f, t = bvh.ray_trace(o, d[s:s + (1 << 20)])
        f = f.long()
        ok = (f >= 0) & ((FN[f.clamp_min(0)] * d[s:s + (1 << 20)]).sum(1) > 0)
        thick[s:s + (1 << 20)] = np.where(ok.cpu().numpy(), (t + eps).cpu().numpy(), np.inf)
    del bvh, Vt, Ft, T, FN, d
    torch.cuda.empty_cache()
    return 1.0 - np.clip((thick - 0.5 * L) / (1.5 * L), 0, 1)


def importance(V, F, L, scale=1.5, flat=0.1, lo=0.003, hi=0.04, pre=3.0):
    """Per vertex: (importance flat…1 from how far its surroundings bend, the reference normal — the source's vertex
    normals eased over `pre` source edges)."""
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    fn = np.cross(e1, e2)
    fa = 0.5 * np.linalg.norm(fn, axis=1)
    vn = np.zeros_like(V)
    va = np.zeros(len(V))
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
        np.add.at(va, F[:, k], fa / 3)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    ei = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    ei = np.concatenate([ei, ei[:, ::-1]])
    A = sp.coo_matrix((va[ei[:, 1]], (ei[:, 0], ei[:, 1])), shape=(len(V), len(V))).tocsr() + sp.diags(va)
    A = sp.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A          # an area-weighted neighbour mean; radius ≈ edge·√steps
    el = float(np.linalg.norm(V[ei[:, 0]] - V[ei[:, 1]], axis=1).mean())
    n = vn.copy()
    for _ in range(int(round(pre ** 2))):
        n = A @ n
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    nref = n.copy()
    iters = int(min(4000, max(1, round((scale * L / el) ** 2))))
    for _ in range(iters):
        n = A @ n
    t = np.clip((1 - np.linalg.norm(n, axis=1) - lo) / (hi - lo), 0, 1)
    return flat + (1 - flat) * t, nref, dict(source_mean_edge=el, diffusion_steps=iters, detail_share=round(float((t > 0.5).mean()), 4))


def slice_half(V, F, cx):
    """The x ≥ cx side (new vertices on the plane, shared by the triangles beside them)."""
    sd = V[:, 0] - cx
    sd[np.abs(sd) < 1e-12] = 0.0
    keep = (sd[F] >= 0).all(1)
    cross = (sd[F] > 0).any(1) & (sd[F] < 0).any(1)
    Fc = F[cross]
    E = np.sort(np.stack([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]], 1).reshape(-1, 2), 1)
    ue, inv = np.unique(E, axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    a, b = ue[:, 0], ue[:, 1]
    den = sd[a] - sd[b]
    t = np.clip(sd[a] / np.where(den == 0, 1, den), 0, 1)
    P = V[a] + t[:, None] * (V[b] - V[a])
    P[:, 0] = cx
    nid = len(V) + np.arange(len(ue))
    out = [F[keep]]
    for fi, f in enumerate(Fc):
        poly = []
        for k in range(3):
            i, j = f[k], f[(k + 1) % 3]
            if sd[i] >= 0:
                poly.append(i)
            if sd[i] * sd[j] < 0:
                poly.append(nid[inv[fi, k]])
        out += [[poly[0], poly[k], poly[k + 1]] for k in range(1, len(poly) - 1)]
    FF = np.concatenate([out[0], np.asarray(out[1:], np.int64).reshape(-1, 3)])
    m = trimesh.Trimesh(np.concatenate([V, P]), FF, process=False)
    m.remove_unreferenced_vertices()
    m.merge_vertices()
    Fm = np.asarray(m.faces, np.int64)
    Fm = Fm[(Fm[:, 0] != Fm[:, 1]) & (Fm[:, 1] != Fm[:, 2]) & (Fm[:, 0] != Fm[:, 2])]
    m = trimesh.Trimesh(np.asarray(m.vertices), Fm, process=False)
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def fit(V, F, ref_V, ref_N, rad=1.0, cons=0.15, max_move=1.5 * (1 / 768)):
    """Each vertex onto a quadric height field fitted to the reference points within rad × its edges' mean length
    (weights: a Gaussian of the distance × the normals' agreement⁴); a place that folds within it (1 − R > cons) left."""
    from scipy.spatial import cKDTree
    VN = np.asarray(trimesh.Trimesh(V, F, process=False).vertex_normals)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    el = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    s, c = np.zeros(len(V)), np.zeros(len(V))
    for k in (0, 1):
        np.add.at(s, e[:, k], el)
        np.add.at(c, e[:, k], 1)
    r = rad * s / np.maximum(c, 1)
    out = V.copy()
    moved = 0
    for i, idx in enumerate(cKDTree(ref_V).query_ball_point(V, r, workers=8)):
        if len(idx) < 12:
            continue
        P, N = ref_V[idx], ref_N[idx]
        w = np.exp(-np.sum((P - V[i]) ** 2, 1) / (0.5 * r[i] ** 2)) * np.clip(N @ VN[i], 0, 1) ** 4
        if w.sum() <= 0:
            continue
        n = (N * w[:, None]).sum(0)
        if 1 - np.linalg.norm(n) / w.sum() > cons:
            continue
        n /= np.linalg.norm(n)
        t1 = np.cross(n, [1, 0, 0] if abs(n[0]) < 0.9 else [0, 1, 0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        d = P - V[i]
        x, y, z = d @ t1, d @ t2, d @ n
        A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
        sw = np.sqrt(w)
        out[i] = V[i] + float(np.clip(np.linalg.lstsq(A * sw[:, None], z * sw, rcond=None)[0][0], -max_move, max_move)) * n
        moved += 1
    return out, moved


def reduce(V, F, faces, voxel, sym=False, ref=None, work=None):
    """(V, F) reduced to about `faces` faces (steps 1–5 above); ref = (vertices, faces) of the surface the vertices are
    fitted to (the input when None). → (V, F, record)"""
    t0 = time.time()
    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    area = float(trimesh.Trimesh(V, F, process=False).area)
    L = mean_edge(area, faces)
    rec = dict(in_faces=int(len(F)), target=int(faces), mean_edge=round(L, 6), symmetric=bool(sym))
    thin = thinness(V, F, L)
    cx = float((V[:, 0].min() + V[:, 0].max()) / 2)
    if sym:
        from scipy.spatial import cKDTree
        Vh, Fh = slice_half(V, F, cx)
        thin = thin[cKDTree(V).query(Vh, workers=8)[1]]          # the cut's new vertices: their nearest's
        target = faces // 2
    else:
        Vh, Fh, target = V, F, faces
    Lh = mean_edge(float(trimesh.Trimesh(Vh, Fh, process=False).area), target)
    imp, nref, rec['importance'] = importance(Vh, Fh, Lh)
    imp = np.maximum(imp, thin)
    rec['thin_share'] = round(float((thin > 0.5).mean()), 4)
    if work is None:
        import tempfile
        work = tempfile.gettempdir()
    tmp = os.path.join(work, f'reduce_{os.getpid()}')
    with open(tmp + '.in.bin', 'wb') as f:
        np.array([len(Vh), len(Fh)], np.int64).tofile(f)
        Vh.astype(np.float64).tofile(f)
        Fh.astype(np.int32).tofile(f)
    imp.astype(np.float32).tofile(tmp + '.imp.f32')
    nref.astype(np.float32).tofile(tmp + '.nref.f32')
    try:
        r = subprocess.run([TOOL, tmp + '.in.bin', tmp + '.out.bin', str(target), tmp + '.imp.f32', tmp + '.nref.f32',
                            str(GRAIN), str(1.5 * Lh), str(8 * Lh), '40', '30', '10', '40'], capture_output=True, text=True)
        print(r.stderr.strip(), flush=True)
        if r.returncode:
            raise RuntimeError(f'pmp_reduce failed ({r.returncode})')
        with open(tmp + '.out.bin', 'rb') as f:
            nv, nf = np.fromfile(f, np.int64, 2)
            V2 = np.fromfile(f, np.float64, nv * 3).reshape(-1, 3)
            F2 = np.fromfile(f, np.int32, nf * 3).reshape(-1, 3).astype(np.int64)
    finally:
        for x in ('.in.bin', '.out.bin', '.imp.f32', '.nref.f32'):
            if os.path.exists(tmp + x):
                os.remove(tmp + x)
    rec['tool'] = [x for x in r.stderr.strip().splitlines() if x.startswith('[pmp_reduce]')]
    plane = np.zeros(len(V2), bool)
    if sym:
        hm = trimesh.Trimesh(V2, F2, process=False)
        be = hm.edges[trimesh.grouping.group_rows(hm.edges_sorted, require_count=1)]
        plane[be.ravel()] = True
        plane &= np.abs(V2[:, 0] - cx) < 1e-6 * float(np.ptp(V, 0).max())
        rec['plane_vertices'] = int(plane.sum())
    rV, rF = ref if ref is not None else (V, F)
    rm = trimesh.Trimesh(rV, rF, process=False)
    Vf, rec['fit_moved'] = fit(V2, F2, np.asarray(rm.vertices), np.asarray(rm.vertex_normals), max_move=1.5 * voxel)
    Vf[plane, 0] = cx

    def mirrored(X):
        if not sym:
            return X, F2
        M = X.copy()
        M[:, 0] = 2 * cx - M[:, 0]
        idx = np.arange(2 * len(X))
        idx[len(X):][plane] = np.nonzero(plane)[0]                # the plane's vertices one
        return np.concatenate([X, M]), idx[np.concatenate([F2, F2[:, ::-1] + len(X)])]
    from image_to_3d.mesh.post_mesh import uncrossed
    VB, FF = mirrored(V2)
    VA, _ = mirrored(Vf)
    VA, rec['fit_put_back'] = uncrossed(VB, VA, FF, voxel)
    m = trimesh.Trimesh(VA, FF, process=False)
    m.remove_unreferenced_vertices()
    rec.update(faces=int(len(m.faces)), seconds=round(time.time() - t0, 1))
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), rec


def main():
    src, out, faces, voxel = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    o = dict(x.split('=', 1) for x in sys.argv[5:])
    m = trimesh.load(src, force='mesh', process=False)
    m.merge_vertices()
    ref = None
    if o.get('ref') and os.path.abspath(o['ref']) != os.path.abspath(src):
        r_ = trimesh.load(o['ref'], force='mesh', process=False)
        ref = (np.asarray(r_.vertices), np.asarray(r_.faces))
    V, F, rec = reduce(m.vertices, m.faces, faces, voxel, sym=o.get('sym', '0') == '1', ref=ref,
                       work=os.path.dirname(os.path.abspath(out)))
    trimesh.Trimesh(V, F, process=False).export(out)
    json.dump(rec, open(out + '.json', 'w'), indent=1)
    print(f'[reduce] {os.path.basename(out)}: {json.dumps(rec)}', flush=True)


if __name__ == '__main__':
    main()
