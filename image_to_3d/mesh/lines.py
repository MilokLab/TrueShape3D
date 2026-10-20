"""Thin lines (wires, rigging, a paraglider's lines, thin struts) rebuilt from the pictures at their real width and
placed where the views agree (runtime/envs/main/bin/python).

usage: lines.py <run_dir> [mesh in, default final.ply] [mesh out, default final.ply]
  → <run_dir>/final_lines.ply (tubes, generator frame, vertex colours), lines.json; the mesh with the generator's own
    swollen copies of those lines taken out

Why: the generator's shape lives on a voxel grid (1/1024 of the longest side) and solidify.py makes every surface a
slab at least 1.5 voxels thick, so a 2 mm wire on a 15 m biplane comes out 2–3 cm thick — every line too fat — or,
thinner than the generator can see, not at all. Nothing in the pipeline knew where a line starts, where it ends, or
what it is attached to.

Stage 5's frames and missing struts are made here, not there (user 10-14: repair_merge.py had its own frame cylinders
and tubes — the same job as this file's lines and its wider dropped members, MISS_W).

How, for each view the generator was given (every drawn view of a turnaround sheet):
  1 the line pixels: the thin part of the picture at its own resolution (view*_src.png: the cut-out before scaling
    or widening) — the medial axis where the local width is under LINE_W (3 px of the 1024 frame by default), cut
    into straight pieces (probabilistic Hough on the axis, collinear overlapping pieces merged); its width is the
    median local width along it, its colour the median picture colour on it
  2 its place in 3D: rays through the piece into the generated shape — where the shape has the line (swollen) the
    first hits give its depth along the rays (a straight fit of depth against position, Theil–Sen); the 3D piece is
    kept when it lands inside the OTHER views' pictures (projected, ≥ 70 % of it within 3 px of the object there) —
    1:3 (10-14): with three other views or more, all but one of them must agree (a drawing that does not hold the
    others, a rear view drawn in perspective, cannot veto alone); with fewer, every other view
    Where the shape lacks it (the generator dropped it) the depths of its two ends are searched instead, on a grid
    across the object, for the placing the other view covers best — two views fix a straight line in 3D
  3 one line seen in both views is kept once (ends and direction alike)
  4 the generator's swollen copy taken out of the mesh: faces within reach of the line's axis that sit on something
    thin (a ray inward from the face meets the far side within that reach), not near the line's ends — the ends are
    where it is attached, and stay
  5 a tube along it, radius from the picture's width (never under MIN_R metres), the picture's colour
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy import ndimage

import cumesh  # noqa: E402
from image_to_3d.views import thin as T  # noqa: E402

S = 1024
LINE_W = float(os.environ.get('LINE_W', 3.0))          # px of the 1024 frame: thinner than this is a line
MIN_R = float(os.environ.get('MIN_R', 0.002))          # m


class View:
    def __init__(self, vdir, fr, fov, info, fitted):
        self.c2w = np.array(fr['transform_matrix'], np.float64)
        self.w2c = np.linalg.inv(self.c2w)
        self.fov = fov
        self.f = (S / 2) / np.tan(fov / 2)
        self.scale, (self.ox, self.oy) = info['scale'], info['offset']
        if fitted:                                      # cameras.py re-framed this picture
            self.scale *= fitted['scale']
            self.ox = self.ox * fitted['scale'] + fitted['dx']
            self.oy = self.oy * fitted['scale'] + fitted['dy']
        base = fr['file_path'][:-4]
        src = np.asarray(Image.open(os.path.join(vdir, base + '_src.png')).convert('RGBA'))
        self.rgb, self.mask = src[..., :3], src[..., 3] > 127
        a = np.asarray(Image.open(os.path.join(vdir, fr['file_path'])).convert('RGBA'))[..., 3] > 127
        self.near = ndimage.binary_dilation(a, iterations=3)       # the object in the 1024 frame, 3 px of slack

    def set_cover(self, V):
        """Where the generated shape covers this view (its vertices splatted, 3 px of slack)."""
        u, v = self.project(V)
        ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
        c = np.zeros((S, S), bool)
        c[v[ok].astype(int), u[ok].astype(int)] = True
        self.cover = ndimage.binary_dilation(ndimage.binary_closing(c, iterations=2), iterations=3)

    def to_px(self, xs, ys):                            # source picture → 1024 frame
        return self.ox + xs * self.scale, self.oy + ys * self.scale

    def rays(self, u, v):
        """Pixels of the 1024 frame → rays (origin, unit direction) in the generator frame."""
        d = np.stack([(u - S / 2) / self.f, -(v - S / 2) / self.f, -np.ones_like(u)], 1)
        d = d @ self.c2w[:3, :3].T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        o = np.repeat(self.c2w[:3, 3][None], len(u), 0)
        g = lambda w: np.stack([w[:, 0], w[:, 2], -w[:, 1]], 1)     # world (x, −z, y) of the generator frame
        return g(o), g(d)

    def project(self, P):
        W = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
        c = W @ self.w2c[:3, :3].T + self.w2c[:3, 3]
        return S / 2 + self.f * c[:, 0] / -c[:, 2], S / 2 - self.f * c[:, 1] / -c[:, 2]

    def covered(self, P):
        u, v = self.project(P)
        ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
        res = np.zeros(len(P), bool)
        res[ok] = self.near[v[ok].astype(int), u[ok].astype(int)]
        return res


def pieces(view):
    """The straight line pieces of a view's picture: (x0, y0, x1, y1, width px, rgb) in source pixels — the thin
    ones (under LINE_W), and the wider ones (under MISS_W) where the generated shape does not cover the picture: a
    part the generator dropped (a da Vinci glider's tail boom, 5 px wide, left the tail fan floating)."""
    max_w = LINE_W / view.scale
    skel, width = T.thin_skeleton(view.mask, max_w)
    if getattr(view, 'cover', None) is not None:
        sk2, w2 = T.thin_skeleton(view.mask, float(os.environ.get('MISS_W', 12.0)) / view.scale)
        ys, xs = np.nonzero(sk2)
        u, v = view.to_px(xs, ys)
        ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
        unc = np.zeros(len(ys), bool)
        unc[ok] = ~view.cover[v[ok].astype(int), u[ok].astype(int)]
        miss = np.zeros_like(sk2)
        miss[ys[unc], xs[unc]] = True
        # runs of ≥ 12 px only (an uncovered speck at an outline is not a dropped part)
        lab, n = ndimage.label(miss, np.ones((3, 3)))
        if n:
            sz = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
            keepm = np.zeros(n + 1, bool)
            keepm[1:] = sz >= 12
            miss = keepm[lab]
        skel = skel | miss
        width = np.where(miss & ~(width > 0), w2, width)
    if not skel.any():
        return []
    diag = np.hypot(*view.mask.shape)
    segs = cv2.HoughLinesP((skel * 255).astype(np.uint8), 1, np.pi / 360, threshold=10,
                           minLineLength=max(12, int(0.012 * diag)), maxLineGap=4)
    if segs is None:
        return []
    segs = [tuple(map(float, s)) for s in np.asarray(segs).reshape(-1, 4)]
    segs.sort(key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1]))
    kept = []
    for s in segs:                                      # collinear and overlapping a longer piece: the same line
        a = np.array(s[:2])
        b = np.array(s[2:])
        dup = False
        for k in kept:
            p, q = np.array(k[:2]), np.array(k[2:4])
            u = (q - p) / max(np.linalg.norm(q - p), 1e-6)
            if abs(np.cross(u, (b - a) / max(np.linalg.norm(b - a), 1e-6))) > np.sin(np.radians(3)):
                continue
            d = lambda x: abs(np.cross(u, x - p))
            t = lambda x: np.dot(x - p, u)
            if d(a) < 2.5 and d(b) < 2.5 and t(a) > -4 and t(b) > -4 and t(a) < np.linalg.norm(q - p) + 4 and t(b) < np.linalg.norm(q - p) + 4:
                dup = True
                break
        if not dup:
            kept.append(s)
    out = []
    ys_, xs_ = np.nonzero(skel)
    tree = None
    from scipy.spatial import cKDTree
    tree = cKDTree(np.stack([xs_, ys_], 1))
    for x0, y0, x1, y1 in kept:
        n = max(4, int(np.hypot(x1 - x0, y1 - y0) / 2))
        t = np.linspace(0, 1, n)
        pts = np.stack([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t], 1)
        d, i = tree.query(pts)
        ok = d < 2
        if ok.mean() < 0.7:
            continue
        w = float(np.median(width[ys_[i[ok]], xs_[i[ok]]]))
        rgb = np.median(view.rgb[ys_[i[ok]], xs_[i[ok]]].astype(np.float32), 0)
        out.append((x0, y0, x1, y1, w, rgb.tolist()))
    return out


def theil_sen(s, t):
    if len(s) < 2:
        return None
    i, j = np.triu_indices(len(s), 1)
    ds = s[j] - s[i]
    ok = np.abs(ds) > 1e-6
    if not ok.any():
        return float(np.median(t)), 0.0
    b = float(np.median((t[j] - t[i])[ok] / ds[ok]))
    a = float(np.median(t - b * s))
    return a, b


def covered_by(Bs, P):
    """The share of points the other views see on their objects (1:3: the second least of three or more). No other view: nothing to check
    against (1.0) — place() then trusts only the shape's own copy of the line, never the depth search."""
    if not Bs:
        return np.ones(P.shape[:-2]) if P.ndim > 2 else 1.0
    c = np.sort([B.covered(P.reshape(-1, 3)).reshape(P.shape[:-1]).mean(-1) for B in Bs], 0)
    return c[1] if len(Bs) >= 3 else c[0]                # 1:3 — all but one of three or more; else every one


def umeyama(X, Y):
    """Similarity (s, R, t) with Y ≈ s R X + t (least squares)."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    S_ = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S_[2, 2] = -1
    R = U @ S_ @ Vt
    s = np.trace(np.diag(D) @ S_) / Xc.var(0).sum()
    return s, R, my - s * R @ mx


class ModelGeo:
    """A 3D vision model's points for the run's views (geo_cameras.py on views/*.png; LINE_GEO=<that json>), put into
    the generator frame by a similarity fitted on the object pixels where the generated shape is hit (RANSAC)."""

    def __init__(self, gj, views, bvh):
        g = np.load(gj[:-5] + '_geo.npz')
        self.pts, self.conf, self.mask = g['pts'], g['conf'], g['mask']
        self.Wm = self.pts.shape[2]
        X, Y = [], []
        rng = np.random.default_rng(0)
        for i, A in enumerate(views[:len(self.pts)]):
            ys, xs = np.nonzero(self.mask[i])
            if not len(ys):
                continue
            k = rng.choice(len(ys), min(4000, len(ys)), replace=False)
            u, v = (xs[k] + 0.5) * S / self.Wm, (ys[k] + 0.5) * S / self.Wm
            o, d = A.rays(u, v)
            _, fid, dep = bvh.ray_trace(torch.tensor(o, dtype=torch.float32, device='cuda'), torch.tensor(d, dtype=torch.float32, device='cuda'))
            dep = dep.cpu().numpy()
            ok = np.isfinite(dep) & (dep < 50) & (fid.cpu().numpy() >= 0)
            X.append(self.pts[i][ys[k][ok], xs[k][ok]])
            Y.append(o[ok] + d[ok] * dep[ok, None])
        X, Y = np.concatenate(X), np.concatenate(Y)
        best, inl = None, None
        for _ in range(300):
            j = rng.choice(len(X), 4, replace=False)
            try:
                s, R, t = umeyama(X[j], Y[j])
            except np.linalg.LinAlgError:
                continue
            e = np.linalg.norm(s * X @ R.T + t - Y, axis=1)
            n = (e < 0.02).sum()
            if best is None or n > best:
                best, inl = n, e < 0.02
        self.s, self.R, self.t = umeyama(X[inl], Y[inl])
        self.fit_inliers = float(inl.mean())
        e = np.linalg.norm(self.s * X @ self.R.T + self.t - Y, axis=1)
        self.fit_err = float(np.median(e))

    def point(self, i, u, v):
        """The model's 3D point at 1024-frame pixel (u, v) of view i, in the generator frame (median of a 3×3)."""
        x, y = int(u * self.Wm / S), int(v * self.Wm / S)
        y0, y1, x0, x1 = max(0, y - 1), min(self.Wm, y + 2), max(0, x - 1), min(self.Wm, x + 2)
        p = self.pts[i][y0:y1, x0:x1].reshape(-1, 3)
        return self.s * self.R @ np.median(p, 0) + self.t



def attach_floating(V, F, views, mpu, min_share=0.002, max_share=0.45):
    """Pieces of the mesh floating free of the body (a nose wheel whose strut the generator dropped): for each, the
    closest pair of points between it and the body; where every view shows object along that gap (the picture has
    them joined), a strut along it — its radius from the views' local width there. → list of extra lines."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    g = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    k, lab = connected_components(g, directed=False)
    if k < 2:
        return []
    cnt = np.bincount(lab[F[:, 0]], minlength=k)          # faces per piece
    body = int(np.argmax(cnt))
    tot = cnt.sum()
    from scipy.spatial import cKDTree
    bv = np.nonzero(lab == body)[0]
    tree = cKDTree(V[bv])
    out = []
    for c in np.nonzero((cnt >= min_share * tot) & (cnt <= max_share * tot))[0]:
        if c == body:
            continue
        cv = np.nonzero(lab == c)[0]
        sub = cv[:: max(1, len(cv) // 4000)]
        d, j = tree.query(V[sub])
        i = int(np.argmin(d))
        p0, p1 = V[sub[i]], V[bv[j[i]]]
        gap = float(d[i])
        if gap < 2.0 / 1024 or gap > 0.6:
            continue
        P = p0[None] + (p1 - p0)[None] * np.linspace(0, 1, 16)[:, None]
        cov = covered_by(views, P)
        if cov < 0.8:
            continue
        # radius: the narrowest object width the views show across the gap, in generator units
        widths = []
        for A in views:
            u, v = A.project(P)
            ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
            if not ok.any():
                continue
            dt = getattr(A, '_dt', None)
            if dt is None:
                dt = A._dt = ndimage.distance_transform_edt(A.near)
            mid = ok.copy()
            mid[:4] = mid[-4:] = False                  # the middle of the gap: the ends sit in the wheel and the body
            if mid.any():
                widths.append(np.percentile(2 * dt[v[mid].astype(int), u[mid].astype(int)], 25) / (S * 0.909))
        r = max(min(widths) / 2 if widths else 2.0 / 1024, MIN_R / mpu)
        out.append(dict(p0=p0.tolist(), p1=p1.tolist(), r=float(r), rgb=[90, 90, 95], view='all', how='attach', cover=float(cov),
                        piece_faces=int(cnt[c]), gap=gap))
    return out


def place(seg, A, B, bvh, n=24, geo=None, ai=None):
    """One picture piece of view A → a 3D piece (P0, P1, how) that the other views B agree with, or None."""
    x0, y0, x1, y1 = seg[:4]
    s = np.linspace(0, 1, n)
    u, v = A.to_px(x0 + (x1 - x0) * s, y0 + (y1 - y0) * s)
    o, d = A.rays(u, v)
    ot, dt = torch.tensor(o, dtype=torch.float32, device='cuda'), torch.tensor(d, dtype=torch.float32, device='cuda')
    pos, fid, dep = bvh.ray_trace(ot, dt)
    dep = dep.cpu().numpy()
    hit = np.isfinite(dep) & (dep < 50) & (fid.cpu().numpy() >= 0)
    best = None
    if geo is not None:
        # the model's depth at the two ends (a little inside them, where the line is surely under the pixel)
        q0 = geo.point(ai, *A.to_px(x0 + (x1 - x0) * 0.08, y0 + (y1 - y0) * 0.08))
        q1 = geo.point(ai, *A.to_px(x0 + (x1 - x0) * 0.92, y0 + (y1 - y0) * 0.92))
        # back onto the rays through the ends (the picture fixes where they are seen; the model says how deep)
        t0 = float(np.dot(q0 - o[0], d[0]))
        t1 = float(np.dot(q1 - o[-1], d[-1]))
        tt = t0 + (t1 - t0) * s
        P = o + d * tt[:, None]
        cov = float(covered_by(B, P))
        if cov >= 0.6:
            return (P[0], P[-1], 'model', cov)
    if best is None:
        # the shape's own (swollen) copy of the line: along each ray the depth where the ray passes closest to the
        # shape — a thin generated line is easily missed by the ray itself; kept where it passes within 4 voxels
        dist0 = np.linalg.norm(A.c2w[:3, 3])
        dg = np.linspace(dist0 - 0.62, dist0 + 0.62, 125)
        Q = o[:, None] + d[:, None] * dg[None, :, None]
        ud, _, _ = bvh.unsigned_distance(torch.tensor(Q.reshape(-1, 3), dtype=torch.float32, device='cuda'), return_uvw=True)
        ud = ud.cpu().numpy().reshape(n, len(dg))
        j = ud.argmin(1)
        near_ok = ud[np.arange(n), j] < 4.0 / 1024
        if near_ok.sum() >= max(4, 0.5 * n):
            ab = theil_sen(s[near_ok], dg[j[near_ok]])
            if ab is not None:
                tt = ab[0] + ab[1] * s
                P = o + d * tt[:, None]
                cov = float(covered_by(B, P))
                if cov >= 0.6:
                    best = (P[0], P[-1], 'shape', cov)
    if best is None and B:
        # depth search: both ends along their rays across the object (the unit cube), for the placing B covers best
        dist = np.linalg.norm(A.c2w[:3, 3])
        grid = np.linspace(dist - 0.62, dist + 0.62, 49)
        T0, T1 = np.meshgrid(grid, grid, indexing='ij')
        T0, T1 = T0.ravel(), T1.ravel()
        tt = T0[:, None] * (1 - s[None]) + T1[:, None] * s[None]            # (candidates, n): depth roughly linear
        P = o[None] + d[None] * tt[..., None]
        cov = covered_by(B, P)
        inside = (np.abs(P) <= 0.55).all(2).mean(1)
        sc = cov + 0.01 * inside
        k = int(np.argmax(sc))
        if cov[k] >= 0.7:
            # near-ties (the other view's outline often covers a whole span of depths — a biplane's wires inside
            # the side view's wing outline): the placing whose ends sit on the shape (a line is attached at both
            # ends) and, after that, the one square to the view (no slant the other view does not ask for)
            top = np.nonzero(cov >= cov[k] - 0.03)[0]
            if len(top) > 1:
                ends = np.concatenate([P[top, 0], P[top, -1]])
                dd, _, _ = bvh.unsigned_distance(torch.tensor(ends, dtype=torch.float32, device='cuda'), return_uvw=True)
                dd = dd.cpu().numpy().reshape(2, -1).sum(0)
                k = int(top[np.argmin(dd + 0.3 * np.abs(T1[top] - T0[top]))])
            ends = torch.tensor(np.stack([P[k, 0], P[k, -1]]), dtype=torch.float32, device='cuda')
            de, _, _ = bvh.unsigned_distance(ends, return_uvw=True)
            # a line hangs between two things: both ends on the shape — within 0.03 for a long line (a bracing wire);
            # a SHORT guessed piece (< LINE_SHORT) must touch (LINE_END): within 0.03 let short pieces of a side / rear
            # drawing's wood float beside the shape — the orange stubs (10-15)
            seg_len = float(np.linalg.norm(P[k, -1] - P[k, 0]))
            tol_end = 0.03 if seg_len >= float(os.environ.get('LINE_SHORT', '0.08')) else float(os.environ.get('LINE_END', '0.006'))
            if float(de.max()) < tol_end:
                best = (P[k, 0], P[k, -1], 'search', float(cov[k]))
    return best


def main():
    run = sys.argv[1]
    mesh_in = os.path.join(run, sys.argv[2] if len(sys.argv) > 2 else 'final.ply')
    mesh_out = os.path.join(run, sys.argv[3] if len(sys.argv) > 3 else 'final.ply')
    rec = json.load(open(os.path.join(run, 'make_asset.json')))
    mpu = rec['mpu']
    vdir = os.path.join(run, rec.get('views_dir', 'views'))
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    vj = json.load(open(os.path.join(vdir, 'views.json')))
    std = {'front': 'view00_azim000.png', 'right': 'view01_azim090.png', 'rear': 'view02_azim180.png', 'left': 'view03_azim270.png', 'top': 'view04_top.png'}
    byfile = {v.get('file', std.get(k)): v for k, v in vj['views'].items()}
    fit = json.load(open(os.path.join(vdir, 'camera_fit.json'))) if os.path.exists(os.path.join(vdir, 'camera_fit.json')) else {}
    fit = fit.get('views', fit)                        # (coherent fits: no re-framing, nothing to read here)
    real = vj.get('real') or [f['file_path'] for f in meta['frames'][:2]]
    names, views = [], []
    for fr in meta['frames']:
        if fr['file_path'] not in real:
            continue
        fitted = fit.get(fr['file_path'], {}).get('reframe')
        names.append(fr.get('name', fr['file_path']))
        views.append(View(vdir, fr, float(fr.get('camera_angle_x', meta['camera_angle_x'])), byfile[fr['file_path']], fitted))
    m = trimesh.load(mesh_in, process=False)
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces)
    bvh = cumesh.cuBVH(torch.tensor(V, dtype=torch.float32, device='cuda'), torch.tensor(F, dtype=torch.int32, device='cuda'))
    for A in views:
        A.set_cover(V)
    geo = None
    if os.environ.get('LINE_GEO'):
        geo = ModelGeo(os.environ['LINE_GEO'], views, bvh)
        ok_fit = geo.fit_inliers >= 0.5 and geo.fit_err <= 0.02
        print(f'[lines] model geometry {os.environ["LINE_GEO"]}: fitted to the shape, {geo.fit_inliers:.0%} inliers, '
              f'median error {geo.fit_err:.4f} — ' + ('used' if ok_fit else 'NOT used: the model\'s cloud and the generated '
              'shape disagree (one of them is wrong — the depths it would give cannot be trusted)'), flush=True)
        if not ok_fit:
            geo = None
    lines = []
    for a in range(len(views)):
        A, B = views[a], [views[b] for b in range(len(views)) if b != a]
        segs = pieces(A)
        got = {'model': 0, 'shape': 0, 'search': 0, 'none': 0}
        for seg in segs:
            r = place(seg, A, B, bvh, geo=geo, ai=a)
            if r is None:
                got['none'] += 1
                continue
            got[r[2]] += 1
            # width: source px → 1024 px → generator units (the unit cube spans FILL of the frame at the object)
            # a line drawn 2 px wide or less is at the picture's limit: its real width is under a pixel, not 2 px
            # (a paraglider's 1–2 mm lines would come out 2 cm thick) — a fraction of a pixel then (SUBPX)
            w_px = seg[4] if seg[4] > 2.0 else float(os.environ.get('SUBPX', 0.6))
            w_units = w_px * A.scale / (S * 0.909)
            lines.append(dict(p0=r[0].tolist(), p1=r[1].tolist(), r=max(w_units / 2, MIN_R / mpu), rgb=seg[5],
                              view=names[a], how=r[2], cover=r[3]))
        print(f'[lines] {names[a]}: {len(segs)} pieces → placed by the model {got["model"]}, from the shape {got["shape"]}, '
              f'by search {got["search"]}, dropped {got["none"]}', flush=True)
    # one line seen in both views: kept once
    keep = []
    for L in sorted(lines, key=lambda L: -L['cover']):
        p0, p1 = np.array(L['p0']), np.array(L['p1'])
        dup = False
        for K in keep:
            q0, q1 = np.array(K['p0']), np.array(K['p1'])
            e = min(np.linalg.norm(p0 - q0) + np.linalg.norm(p1 - q1), np.linalg.norm(p0 - q1) + np.linalg.norm(p1 - q0))
            if e < 0.02:
                dup = True
                break
        if not dup:
            keep.append(L)
    lines = keep
    # pieces floating free of the body, joined where the pictures show them joined
    att = attach_floating(V, F, views, mpu)
    if att:
        print(f'[lines] {len(att)} floating pieces joined to the body (struts the pictures show): '
              + ', '.join(f'{a["piece_faces"]} faces, gap {a["gap"] * mpu:.2f} m' for a in att), flush=True)
    lines += att
    # the generator's swollen copies drawn in to the line's real width: vertices near a line's axis, on something thin
    # (a ray inward meets the far side within 8 voxels), pulled toward the axis down to the line's radius — no holes,
    # and the ends (where it is attached) eased out over the last stretch instead of cut
    Vt = torch.tensor(V, dtype=torch.float32, device='cuda')
    vn = torch.tensor(np.asarray(m.vertex_normals), dtype=torch.float32, device='cuda')
    vox = 1.0 / 1024
    moved = torch.zeros(len(V), dtype=torch.bool, device='cuda')
    newV = Vt.clone()
    _, _, thick = bvh.ray_trace(Vt - vn * 1e-4, -vn)
    thin_v = torch.isfinite(thick) & (thick < 8.0 * vox)
    for L in lines:
        p0 = torch.tensor(L['p0'], dtype=torch.float32, device='cuda')
        p1 = torch.tensor(L['p1'], dtype=torch.float32, device='cuda')
        ax = p1 - p0
        ln = ax.norm().clamp(min=1e-6)
        u = ax / ln
        reach = max(float(os.environ.get('REACH_VOX', 7)) * vox, 3.0 * L['r'])
        t = (Vt - p0) @ u
        foot = p0 + t[:, None] * u
        rad = Vt - foot
        dist = rad.norm(dim=1)
        sel = (dist < reach) & (dist > L['r']) & (t > 0) & (t < ln) & thin_v & ~moved
        if not sel.any():
            continue
        # full pull in the middle, none at the ends (over 3 reaches)
        w = torch.clamp(torch.minimum(t, ln - t) / (3 * reach), 0, 1)[sel]
        target = foot[sel] + rad[sel] / dist[sel, None] * L['r']
        newV[sel] = Vt[sel] * (1 - w[:, None]) + target * w[:, None]
        moved |= sel
    rm = moved.cpu().numpy()
    if mesh_in == mesh_out:
        os.replace(mesh_in, mesh_in[:-4] + '_gen.ply')
    out_m = trimesh.Trimesh(newV.cpu().numpy(), F, process=False)
    # (10-15, the stage-5 dashes) small loose pieces of the mesh lying along a line now rebuilt as a tube are the
    # generator's broken copy of it — dropped (stage 5 left them: until the tube exists they still cover the drawing)
    dashes = 0
    if lines and os.environ.get('LINE_DASHES', '1') == '1':
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
        _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False)
        flab = lab[F[:, 0]]
        size = np.bincount(flab)
        small = np.nonzero(size < 0.005 * len(F))[0]
        Vn = np.asarray(out_m.vertices)
        A_ = np.array([L['p0'] for L in lines]); B_ = np.array([L['p1'] for L in lines]); R_ = np.array([L['r'] for L in lines])
        drop = np.zeros(len(F), bool)
        for lb in small:
            fs = np.nonzero(flab == lb)[0]
            c = Vn[F[fs]].reshape(-1, 3).mean(0)
            ab = B_ - A_
            t = np.clip(((c - A_) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
            d = np.linalg.norm(A_ + t[:, None] * ab - c, axis=1)
            if (d <= R_ + 0.012).any():
                drop[fs] = True
                dashes += 1
        if drop.any():
            out_m = trimesh.Trimesh(Vn, F[~drop], process=False)
            out_m.remove_unreferenced_vertices()
    out_m.export(mesh_out)
    # tubes
    parts = []
    for L in lines:
        p0, p1 = np.array(L['p0']), np.array(L['p1'])
        if np.linalg.norm(p1 - p0) < 1e-4:
            continue
        c = trimesh.creation.cylinder(radius=L['r'], segment=np.stack([p0, p1]), sections=8)
        c.visual.vertex_colors = np.tile(np.r_[np.clip(L['rgb'], 0, 255), 255].astype(np.uint8), (len(c.vertices), 1))
        parts.append(c)
    out = os.path.join(run, 'final_lines.ply')
    if parts:
        trimesh.util.concatenate(parts).export(out)
    elif os.path.exists(out):
        os.remove(out)
    json.dump(dict(lines=lines, thinned_vertices=int(rm.sum()), dash_pieces_dropped=dashes, mpu=mpu), open(os.path.join(run, 'lines.json'), 'w'), indent=0)
    rs = [L['r'] * mpu * 1000 for L in lines]
    print(f'[lines] {len(lines)} lines kept (radius {np.min(rs) if rs else 0:.1f}–{np.max(rs) if rs else 0:.1f} mm), '
          f'{int(rm.sum()):,} vertices of the generated copies drawn in to it, {dashes} dash pieces along them dropped → {out}', flush=True)


if __name__ == '__main__':
    main()
