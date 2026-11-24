"""Thin lines (wires, rigging, a paraglider's lines, thin struts) rebuilt from the pictures at their real width and
placed where the views agree (runtime/envs/main/bin/python).

usage: lines.py <run_dir> [mesh in, default final.ply] [mesh out, default final.ply]
  → <run_dir>/final_lines.ply (tubes, generator frame, vertex colours), lines.json; the mesh with the generator's own
    swollen copies of those lines taken out

Why: the generator's shape lives on a voxel grid (1/1024 of the longest side) and solidify.py makes every surface a
slab at least 1.5 voxels thick, so a 2 mm wire on a 15 m biplane comes out 2–3 cm thick — every line too fat — or,
thinner than the generator can see, not at all. Nothing in the pipeline knew where a line starts, where it ends, or
what it is attached to.

A floating part one drawing does not have, at a place the drawings disagree on, is moved first (seat_floating).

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
  1b (11-24 user) one drawn line read as broken pieces is one line: collinear pieces of alike width with a short gap
    between them joined end to end (join_broken)
  2b (11-24 user) a plate seen edge-on is drawn as a line too: a piece whose 3D place has the shape's thin surface
    going on beside it, past its reach, along its middle is that plate's edge, not a line — left as the shape has it
    (beside_sheet)
  3 one line seen in both views is kept once (ends and direction alike)
  4 the generator's swollen copy taken out of the mesh: faces within reach of the line's axis that sit on something
    thin (a ray inward from the face meets the far side within that reach), not near the line's ends — the ends are
    where it is attached, and stay
  5 a tube along it, radius from the picture's width (never under floor_r), the picture's colour
  (11-17) between 3 and 4: a line stands only when both its ends meet the shape or another standing line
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

from image_to_3d.mesh.bvh import BVH  # noqa: E402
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
        # (11-21) axis_scale: the picture scaled along each axis apart — the source mapped with both
        self.sx, self.sy = info.get('scale_xy', [self.scale, self.scale])
        if fitted:                                      # cameras.py re-framed this picture
            self.scale *= fitted['scale']
            self.sx *= fitted['scale']
            self.sy *= fitted['scale']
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
        return self.ox + xs * self.sx, self.oy + ys * self.sy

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
    view.joined = 0                                     # (no line drawn: nothing joined)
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
    out, view.joined = join_broken(out, float(os.environ.get('LINE_GAP', 24.0)) / view.scale)
    return out


def join_broken(pcs, gap_max):
    """(11-24 user: the thin lines of a biplane or a paraglider read as broken pieces, not as lines — each piece
    rebuilt alone left floating stubs and the line was never whole) the pieces of one drawn line joined: collinear
    (within 4°, both ends of one within 2.5 px of the other's line), widths alike (within ×2.5), and the gap between
    their near ends no more than gap_max (source px) and no more than half the shorter piece. The joined piece runs
    from end to end; its width the pieces' length-weighted mean, its colour the longer one's. → (pieces, joins)"""
    P = [list(p) for p in pcs]
    n_join, sin4 = 0, np.sin(np.radians(4))
    merged = True
    while merged:
        merged = False
        P.sort(key=lambda p: -np.hypot(p[2] - p[0], p[3] - p[1]))
        for i in range(len(P)):
            a0, a1 = np.array(P[i][:2]), np.array(P[i][2:4])
            la = float(np.linalg.norm(a1 - a0))
            u = (a1 - a0) / max(la, 1e-6)
            for j in range(i + 1, len(P)):
                b0, b1 = np.array(P[j][:2]), np.array(P[j][2:4])
                lb = float(np.linalg.norm(b1 - b0))
                v_ = (b1 - b0) / max(lb, 1e-6)
                if abs(np.cross(u, v_)) > sin4 or abs(np.cross(u, b0 - a0)) > 2.5 or abs(np.cross(u, b1 - a0)) > 2.5:
                    continue
                wa, wb = P[i][4], P[j][4]
                if max(wa, wb) > 2.5 * max(min(wa, wb), 1e-6):
                    continue
                tb = sorted([float(np.dot(b0 - a0, u)), float(np.dot(b1 - a0, u))])
                gap = max(tb[0] - la, -tb[1])
                if gap > min(gap_max, 0.5 * min(la, lb)):
                    continue
                t0, t1 = min(0.0, tb[0]), max(la, tb[1])
                q0, q1 = a0 + u * t0, a0 + u * t1
                P[i] = [float(q0[0]), float(q0[1]), float(q1[0]), float(q1[1]), (wa * la + wb * lb) / max(la + lb, 1e-6), P[i][5]]
                del P[j]
                n_join += 1
                merged = True
                break
            if merged:
                break
    return [tuple(p) for p in P], n_join


def beside_sheet(p0, p1, reach, Vt, thin_v):
    """(11-24 user: a plate seen edge-on is drawn as a line — its edge was pulled in to a tube and the plate spoiled)
    True when the shape's thin surface goes on beside the line, 2–4 reaches from its axis, along most of its middle
    (14 of 20 stretches of the middle 70 %): the line is a plate's edge-on view. Posts or wires crossing it meet a few
    stretches only."""
    a = torch.tensor(p0, dtype=torch.float32, device='cuda')
    ax = torch.tensor(p1, dtype=torch.float32, device='cuda') - a
    ln = float(ax.norm())
    if ln < 1e-6:
        return False
    u = ax / ln
    t = (Vt - a) @ u
    rad = (Vt - a - t[:, None] * u).norm(dim=1)
    sel = thin_v & (t > 0.15 * ln) & (t < 0.85 * ln) & (rad > 2 * reach) & (rad < 4 * reach)
    if not bool(sel.any()):
        return False
    bins = torch.clamp(((t[sel] / ln - 0.15) / 0.7 * 20).long(), 0, 19)
    return int(torch.unique(bins).numel()) >= 14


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


def floor_r(mpu):
    """The least radius of a tube, in generator units: MIN_R metres, at most the generator's 2 voxels (11-04 user: 2 mm
    is nothing on a 14 m crane and a thick post on a 3 cm stone)."""
    return min(MIN_R / mpu, 2.0 / 1024)


def dash_pieces(V, F, lab, segs):
    """(10-15, the stage-5 dashes) The small loose pieces of the mesh (labels of lab) lying along segs, the lines: the
    generator's broken copy of a line."""
    if not segs:
        return set()
    flab = lab[F[:, 0]]
    size = np.bincount(flab)
    A_ = np.array([L['p0'] for L in segs]); B_ = np.array([L['p1'] for L in segs]); R_ = np.array([L['r'] for L in segs])
    ab = B_ - A_
    out = set()
    for lb in np.nonzero((size > 0) & (size < 0.005 * len(F)))[0]:
        c = V[F[flab == lb]].reshape(-1, 3).mean(0)
        t = np.clip(((c - A_) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        if (np.linalg.norm(A_ + t[:, None] * ab - c, axis=1) <= R_ + 0.012).any():
            out.add(int(lb))
    return out


def seat_floating(V, F, views, voxels=2.0 / 1024):
    """Pieces floating where one drawing says nothing is, moved as a whole to where every drawing has them (11-04 user).

    A sheet's views are drawn apart: each is rescaled to the object's whole extent, but its parts need not agree inside
    it (a 14 m crane's cab about 40 px further forward on the plan than on the side). A part the generator took from
    the plan then floats ahead of the cab, where the side view is empty, though every view by itself draws it beside the
    cab. Fitting the views to one another inside would distort them for any object; a piece that shares no vertex with
    the body can simply move — no other face changes (unlike stage 6's height move, which bent connected surface).

    A piece moves when exactly one view sees nothing of it (≤ 5 %) — 1:3, the others not all empty — within that view's
    image plane only (along its line of sight the move would not help it, and the other views keep the piece where they
    drew it), by the translation that moves the piece least in the other pictures among those this view then draws (≥ 95 %)
    with the others, all but one (covered_by),
    clear of the body by `voxels`, outside it, at most half as far from it as before, and towards where the body was nearest
    (within 60° in that plane: not on to another part that happens to be drawn there). Only if the body blocks every such
    place (a mirror whose width overlaps the cab wall): the same again with the smallest step aside along that line of
    sight, away from the body, up to half the first gap (11-04 user). No such place: it stays.
    → (V moved, list of {piece_v, translation, ...})."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    if len(views) < 3:                                 # one view against one is no majority
        return V, []
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False)
    if k < 2:
        return V, []
    cnt = np.bincount(lab[F[:, 0]], minlength=k)
    body = int(np.argmax(cnt))
    extent = float(np.ptp(V, axis=0).max())
    body_tree = None
    V, out = V.copy(), []
    for c in np.nonzero(cnt)[0]:
        if c == body:
            continue
        cv = np.nonzero(lab == c)[0]
        if np.ptp(V[cv], axis=0).max() < 0.01 * extent:        # (a crumb: stage 5's size, not a part)
            continue
        P = V[cv[:: max(1, len(cv) // 300)]]
        share = np.array([A.covered(P).mean() for A in views])
        if (share <= 0.05).sum() != 1:
            continue
        if body_tree is None:                                  # the body's surface, densely, with its side (outward)
            bm = trimesh.Trimesh(V, F[lab[F[:, 0]] == body], process=False)
            pts, fi = trimesh.sample.sample_surface(bm, 1_500_000, seed=0)
            body_tree, normals = cKDTree(pts), np.asarray(bm.face_normals)[fi]
        d_, i_ = body_tree.query(P)
        d0 = float(d_.min())
        if d0 <= voxels:
            continue
        toward = body_tree.data[i_[np.argmin(d_)]] - P[np.argmin(d_)]
        A = views[int(np.argmin(share))]
        to_gen = lambda w: np.array([w[0], w[2], -w[1]])       # world (x, −z, y) of the generator frame, View.project
        g = np.linspace(-3 * d0, 3 * d0, 49)
        a_, b_ = (x.ravel() for x in np.meshgrid(g, g, indexing='ij'))
        T_ = a_[:, None] * to_gen(A.c2w[:3, 0]) + b_[:, None] * to_gen(A.c2w[:3, 1])
        across = to_gen(A.c2w[:3, 2])                          # the view's line of sight: toward, within its plane
        toward = toward - across * (toward @ across)
        along = T_ @ (toward / max(np.linalg.norm(toward), 1e-9)) / np.maximum(np.linalg.norm(T_, axis=1), 1e-9)
        c0 = P.mean(0)
        outward = across * (1.0 if (c0 - pts.mean(0)) @ across >= 0 else -1.0)
        for side in np.arange(0, 0.5 * d0 + 1e-9, voxels):     # (the plane first; blocked: a step aside, away from the body)
            T = T_ + side * outward
            Q = P[None] + T[:, None]
            ok = (along >= 0.5) & (A.covered(Q.reshape(-1, 3)).reshape(len(T), -1).mean(1) >= 0.95) & (covered_by(views, Q) >= 0.95)
            shift = np.zeros(len(T))                           # how far each other picture sees the piece go, px
            for B in views:
                if B is not A:
                    u, v = B.project(c0[None] + T)
                    u0, v0 = B.project(c0[None])
                    shift += np.hypot(u - u0, v - v0)
            placed = False
            for j in np.lexsort((np.linalg.norm(T, axis=1), shift)):
                if not ok[j]:
                    continue
                d, i = body_tree.query(P + T[j])
                if d.min() < voxels or d.min() > 0.5 * d0 or (((P + T[j] - body_tree.data[i]) * normals[i]).sum(1) < 0).any():
                    continue
                V[cv] += T[j]
                out.append(dict(piece_v=int(cv[0]), faces=int(cnt[c]), translation=T[j].tolist(), sidestep=float(side),
                                gap_before=float(d0), gap_after=float(d.min()), cover_before=[round(float(s_), 3) for s_ in share]))
                placed = True
                break
            if placed:
                break
    return V, out


def attach_floating(V, F, views, mpu, min_share=0.002, max_share=0.45, seated=()):
    """Pieces of the mesh floating free of the body (a nose wheel whose strut the generator dropped): for each, the
    closest pair of points between it and the body; where every view shows object along that gap (the picture has
    them joined), a strut along it — its radius from the views' local width there. → list of extra lines, each with
    piece_v (a vertex of its piece) and held: whether a picture can testify to the join at all — some view sees the
    middle of the gap outside the body's own outline. Inside it in every view (a crumb on a stone: 11-04 user, a post
    4 mm wide) the body alone covers the gap, whatever the piece is joined to. seated: a vertex of each piece
    seat_floating moved (a part the pictures have, whatever its size)."""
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
    outlines = {}

    def seen_outside(A, P):
        """Any of the points outside the body's outline in view A (its faces drawn; once per view, only if needed)."""
        if id(A) not in outlines:
            u, v = A.project(V)
            xy = np.round(np.stack([u, v], 1)).astype(np.int32)
            im = np.zeros((S, S), np.uint8)
            for tri in xy[F[lab[F[:, 0]] == body]]:
                cv2.fillConvexPoly(im, tri, 1)
            outlines[id(A)] = im.astype(bool)
        u, v = A.project(P)
        ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
        return bool((~outlines[id(A)][v[ok].astype(int), u[ok].astype(int)]).any())
    pick = (cnt >= min_share * tot) & (cnt <= max_share * tot)
    seated_labs = {int(lab[v]) for v in seated}
    pick[list(seated_labs)] = True
    for c in np.nonzero(pick)[0]:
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
        r = max(min(widths) / 2 if widths else 2.0 / 1024, floor_r(mpu))
        if int(c) in seated_labs:                       # (beside the body the views' width is the body's: a stub, no disc)
            r = max(min(r, gap / 2), floor_r(mpu))
        out.append(dict(p0=p0.tolist(), p1=p1.tolist(), r=float(r), rgb=[90, 90, 95], view='all', how='attach', cover=float(cov),
                        piece_faces=int(cnt[c]), gap=gap, piece_v=int(sub[i]),
                        held=int(c) in seated_labs or any(seen_outside(A, P[4:-4]) for A in views)))
    return out


def place(seg, A, B, bvh, n=24):
    """One picture piece of view A → a 3D piece (P0, P1, how) that the other views B agree with, or None."""
    x0, y0, x1, y1 = seg[:4]
    s = np.linspace(0, 1, n)
    u, v = A.to_px(x0 + (x1 - x0) * s, y0 + (y1 - y0) * s)
    o, d = A.rays(u, v)
    best = None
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
    # (11-04 user) a part floating where one drawing has nothing, moved to where they all have it — before anything here
    # reads the shape; bake.py carries its colour along (seated.npz)
    seated_path = os.path.join(run, 'seated.npz')
    if os.path.exists(seated_path):
        os.remove(seated_path)
    seated = []
    if os.environ.get('SEAT_FLOATING', '1') == '1':
        V2, seated = seat_floating(V, F, views)
        if seated:
            mv = np.any(V2 != V, axis=1)
            np.savez(seated_path, source=V[mv].astype(np.float32), vertices=V2[mv].astype(np.float32))
            V = V2
            m = trimesh.Trimesh(V, F, process=False)
            print(f'[lines] {len(seated)} floating pieces moved to where every view has them: '
                  + ', '.join(f'{a["faces"]} faces {np.linalg.norm(a["translation"]) * mpu:.2f} m '
                              f'(gap {a["gap_before"] * mpu:.2f} → {a["gap_after"] * mpu:.2f} m)' for a in seated), flush=True)
    bvh = BVH(torch.tensor(V, dtype=torch.float32, device='cuda'), torch.tensor(F, dtype=torch.int32, device='cuda'))
    for A in views:
        A.set_cover(V)
    # the shape's thin surface (a ray inward meets the far side within 8 voxels): the generator's copies of lines, and
    # the plates an edge-on view draws as lines (beside_sheet)
    Vt = torch.tensor(V, dtype=torch.float32, device='cuda')
    vn = torch.tensor(np.asarray(m.vertex_normals), dtype=torch.float32, device='cuda')
    vox = 1.0 / 1024
    _, _, thick = bvh.ray_trace(Vt - vn * 1e-4, -vn)
    thin_v = torch.isfinite(thick) & (thick < 8.0 * vox)
    lines = []
    n_joined = n_plate = 0
    for a in range(len(views)):
        A, B = views[a], [views[b] for b in range(len(views)) if b != a]
        segs = pieces(A)
        n_joined += A.joined
        got = {'shape': 0, 'search': 0, 'none': 0, 'plate': 0}
        for seg in segs:
            r = place(seg, A, B, bvh)
            if r is None:
                got['none'] += 1
                continue
            # width: source px → 1024 px → generator units (the unit cube spans FILL of the frame at the object)
            # a line drawn 2 px wide or less is at the picture's limit: its real width is under a pixel, not 2 px
            # (a paraglider's 1–2 mm lines would come out 2 cm thick) — a fraction of a pixel then (SUBPX)
            w_px = seg[4] if seg[4] > 2.0 else float(os.environ.get('SUBPX', 0.6))
            w_units = w_px * A.scale / (S * 0.909)
            rr_ = max(w_units / 2, floor_r(mpu))
            if beside_sheet(r[0], r[1], max(float(os.environ.get('REACH_VOX', 7)) * vox, 3.0 * rr_), Vt, thin_v):
                got['plate'] += 1
                continue
            got[r[2]] += 1
            lines.append(dict(p0=r[0].tolist(), p1=r[1].tolist(), r=rr_, rgb=seg[5],
                              view=names[a], how=r[2], cover=r[3]))
        n_plate += got['plate']
        print(f'[lines] {names[a]}: {len(segs)} pieces ({A.joined} joins of broken pieces) → placed from the shape '
              f'{got["shape"]}, by search {got["search"]}, plates seen edge-on {got["plate"]}, dropped {got["none"]}', flush=True)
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
    # (11-17 user: fat tubes hung in the air beside a crane's boom, thin ones run out past a biplane's wing — 6 of the
    # crane's 7 lines placed by search met the shape at neither end, 11–19 voxels off it) no line of a real object
    # hangs in the air: a line stands only when both its ends meet something — the shape, within 3 voxels of the
    # tube's surface, or another line that stands (rigging tied to rigging); asked again until none goes.
    # LINE_ATTACHED=0: as before
    n_loose = 0
    if os.environ.get('LINE_ATTACHED', '1') == '1' and lines:
        vox_ = 1.0 / 1024
        ends = torch.tensor(np.array([[L['p0'], L['p1']] for L in lines]), dtype=torch.float32, device='cuda')
        d_shape = bvh.unsigned_distance(ends.reshape(-1, 3).contiguous(), return_uvw=True)[0].reshape(-1, 2).cpu().numpy()
        rr = np.array([L['r'] for L in lines])
        on_shape = d_shape - rr[:, None] <= 3 * vox_
        E = ends.cpu().numpy().astype(np.float64)
        # each end against every other line's axis
        a0, ab = E[:, 0], E[:, 1] - E[:, 0]
        ab2 = np.maximum((ab ** 2).sum(1), 1e-12)
        near = np.zeros((len(lines), 2, len(lines)), bool)
        for e_ in range(2):
            ap = E[:, e_][:, None, :] - a0[None]
            t_ = np.clip((ap * ab[None]).sum(2) / ab2[None], 0, 1)
            dl = np.linalg.norm(ap - t_[..., None] * ab[None], axis=2)
            near[:, e_] = dl - rr[:, None] - rr[None] <= 3 * vox_
        near[np.arange(len(lines)), :, np.arange(len(lines))] = False
        stand = np.ones(len(lines), bool)
        while True:
            held = on_shape | (near & stand[None, None, :]).any(2)
            nxt = stand & held.all(1)
            if (nxt == stand).all():
                break
            stand = nxt
        n_loose = int((~stand).sum())
        if n_loose:
            print(f'[lines] {n_loose} of {len(lines)} lines with an end meeting nothing dropped '
                  f'({sum(1 for L, k_ in zip(lines, stand) if not k_ and L["how"] == "search")} placed by search)', flush=True)
            lines = [L for L, k_ in zip(lines, stand) if k_]
    # pieces floating free of the body, joined where the pictures show them joined
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))), directed=False)
    use_dashes = os.environ.get('LINE_DASHES', '1') == '1'
    cand = attach_floating(V, F, views, mpu, seated=[a['piece_v'] for a in seated])
    # (11-04 user) a piece its own strut would make a dash goes, and no post is left there joining nothing; a piece no
    # picture can testify for gets no post either — it stays, unless it is such a dash
    along = dash_pieces(V, F, lab, lines + cand) if use_dashes and cand else set()
    kept = {int(lab[a['piece_v']]) for a in seated}    # (a part moved here is no dash, whatever lies along it)
    gone = ({int(lab[a['piece_v']]) for a in cand} & along) - kept
    att = [a for a in cand if a['held'] and int(lab[a['piece_v']]) not in gone]
    if att:
        print(f'[lines] {len(att)} floating pieces joined to the body (struts the pictures show): '
              + ', '.join(f'{a["piece_faces"]} faces, gap {a["gap"] * mpu:.2f} m' for a in att), flush=True)
    # (11-24 user: a rocket's fins generated apart from its body, the gap hidden behind the body in every picture) a
    # floating piece whose gap no view shows — inside the body's outline in every view — is joined as the pictures
    # have it: moved along its gap until it meets the body (a voxel short), not left floating, no strut
    join = [a for a in cand if not a['held'] and int(lab[a['piece_v']]) not in gone]
    if len(att) + len(join) < len(cand):
        print(f'[lines] {len(cand) - len(att) - len(join)} floating pieces neither strut nor joined, {len(gone)} crumbs dropped', flush=True)
    lines += att
    # the generator's swollen copies drawn in to the line's real width: vertices near a line's axis, on something thin
    # (a ray inward meets the far side within 8 voxels), pulled toward the axis down to the line's radius — no holes,
    # and the ends (where it is attached) eased out over the last stretch instead of cut
    moved = torch.zeros(len(V), dtype=torch.bool, device='cuda')
    newV = Vt.clone()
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
    Vp, n_back = newV.cpu().numpy().astype(np.float64), 0
    if rm.any():
        # (11-02: the pulls came after post_mesh's checks, none after them — the master could cross itself here) the
        # post-process's rule: the vertices of a face the pull makes cross another put back where they were
        from image_to_3d.mesh.post_mesh import uncrossed
        Vp, n_back = uncrossed(V, Vp, F, vox)
        rm = np.any(Vp != V, axis=1)                  # (the ones still moved)
    joined = []
    if join:
        src_, dst_ = [], []
        for a in join:
            sel = lab == int(lab[a['piece_v']])
            d_ = np.array(a['p1']) - np.array(a['p0'])
            g_ = float(np.linalg.norm(d_))
            if g_ <= vox:
                continue
            t_ = d_ * (g_ - vox) / g_
            src_.append(V[sel].copy())
            Vp[sel] = Vp[sel] + t_
            dst_.append(Vp[sel].copy())
            joined.append(dict(faces=a['piece_faces'], gap=a['gap'], move=[round(float(x), 5) for x in t_]))
        if joined:
            # (the bake carries their colour along, as seat_floating's moves)
            if os.path.exists(seated_path):
                z_ = np.load(seated_path)
                src_.insert(0, z_['source'])
                dst_.insert(0, z_['vertices'])
            np.savez(seated_path, source=np.concatenate(src_).astype(np.float32), vertices=np.concatenate(dst_).astype(np.float32))
            print(f'[lines] {len(joined)} floating pieces whose gap no view shows joined to the body: '
                  + ', '.join(f'{j_["faces"]} faces, gap {j_["gap"] * mpu:.3f} m' for j_ in joined), flush=True)
    if mesh_in == mesh_out:
        os.replace(mesh_in, mesh_in[:-4] + '_gen.ply')
    out_m = trimesh.Trimesh(Vp, F, process=False)
    # (10-15, the stage-5 dashes) small loose pieces of the mesh lying along a line now rebuilt as a tube are the
    # generator's broken copy of it — dropped (stage 5 left them: until the tube exists they still cover the drawing)
    dashes = 0
    if use_dashes:
        Vn = np.asarray(out_m.vertices)
        cuts = (dash_pieces(Vn, F, lab, lines) | gone) - kept
        dashes = len(cuts)
        if cuts:
            out_m = trimesh.Trimesh(Vn, F[~np.isin(lab[F[:, 0]], list(cuts))], process=False)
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
    json.dump(dict(lines=lines, seated=seated, thinned_vertices=int(rm.sum()), put_back_from_crossing=n_back, dash_pieces_dropped=dashes, unattached_lines_dropped=n_loose, broken_pieces_joined=n_joined, plates_seen_edge_on=n_plate, floating_joined=joined, mpu=mpu), open(os.path.join(run, 'lines.json'), 'w'), indent=0)
    rs = [L['r'] * mpu * 1000 for L in lines]
    print(f'[lines] {len(lines)} lines kept (radius {np.min(rs) if rs else 0:.1f}–{np.max(rs) if rs else 0:.1f} mm), '
          f'{int(rm.sum()):,} vertices of the generated copies drawn in to it, {dashes} dash pieces along them dropped → {out}', flush=True)


if __name__ == '__main__':
    main()
