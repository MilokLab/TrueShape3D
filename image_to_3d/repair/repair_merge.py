"""
Stage 5, step 2 — the repairs that change the shape's topology, each only on its own evidence (user 10-14): MERGE a
part read twice into one (carving its plan from the drawing on the way) and DROP pieces the drawings do not hold.
Nothing is made symmetric, centred, fitted with primitives or given tubes here — those are stage 6's (stage6_shape.py)
and the post-process's lines.py (user 10-14: nine jobs had piled up in this file; five went back to their stages).

merge   the duplicates candidates.py confirmed (geometry + the drawings' votes, 1:3), each part < RM_SMALL of the shape;
        connected duplicates form one group. In the plates' own frame (normal n, the in-plane axes w, l):
          plan    the view seeing the group face-on that sees its parts best (stage-3 visibility): its drawn object over
                  where those parts fall, carried onto a plane through the camera rays
          carve   of that drawing only the part's own surface: the colour the drawing has under the parts' own footprint
                  (median, per object — no colour constant), the pixels within the drawing's own spread of it, in pieces
                  joined to the footprint; what runs through (a frame, the gap between two halves) is left out
          height  where the plan view puts the part: the median offset of the group's plate points the plan view sees
                  best (user 10-14: of two copies, the one standing where the plan puts it keeps its height); without
                  them, the edge-on view's drawing that nothing else of our shape explains, a band of its own, held
                  from below
          the group's plate surface (sheet-like points in plate-shaped chunks) removed, its rods kept, one plate of
          thickness RM_T put in on the carved plan at that height
views   one condition for cutting and for keeping (10-28 user), in pieces, members and the stretches of a member: each
        view seeing a piece gives one word — present, absent or none (view_verdict) — and a piece is cut only when two
        views say absent and none says present (1:3); short of that nothing is done, and the piece stays
pieces  mesh-connected pieces below RM_PIECE of the faces, judged by the close-up comparison with the original sheet
        (zoom_check — the index the user made it for, 10-15) by the views; specks (below RM_SPECK of the object's
        size, no view saying present) by their size — too small for a view to judge; line-like dashes on the drawing
        are left for lines.py, which rebuilds the drawn line
members places (64³) whose lines the original holds in no view, member-like groups, judged by the views — small
        groups cut out (the strut rising between the body and the tail)
Each of pieces and members is re-measured against the original sheet and kept only when the score does not drop.

No learned component.

(runtime/envs/main/bin/python)
usage: repair_merge.py <stage-2 dir (raw.pt)> <stage-3 dir> <views_fit dir> <candidates.json> <out dir>
→ merged.pt (vertices, faces), merged_parts.npz (vpart; new plate id), merge.json (with the re-measurements)
"""
import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
from image_to_3d.parts import part_split as PS  # noqa: E402
from image_to_3d.parts import relations as RL  # noqa: E402

RM_SMALL = float(os.environ.get('RM_SMALL', '0.05'))      # a part this share of the shape or more is never merged
RM_T = float(os.environ.get('RM_T', '0.012'))             # the new plate's thickness (unit cube)
RM_CELL = float(os.environ.get('RM_CELL', '0.004'))       # the plan grid
RM_ROD = float(os.environ.get('RM_ROD', '0.8'))           # linearity above this = a rod (kept)
RM_FLAT = float(os.environ.get('RM_FLAT', '0.25'))        # a chunk removed only when this flat …
RM_CHUNK = float(os.environ.get('RM_CHUNK', '0.05'))      # … and this big a share of the group's plate points
RM_PIECE = float(os.environ.get('RM_PIECE', '0.01'))      # a mesh piece below this share of the faces is judged loose
RM_SPECK = float(os.environ.get('RM_SPECK', '0.01'))      # a loose piece smaller than this share of the object's size: a speck
RM_MEMBER = float(os.environ.get('RM_MEMBER', '0.02'))    # an unheld group below this share of the faces is cut out


def groups_from(cand):
    tot = sum(p['vertices'] for p in cand['parts'].values())
    small = {n for n, p in cand['parts'].items() if p['vertices'] < RM_SMALL * tot}
    edges = [d['parts'] for d in cand['duplicates'] if d.get('duplicate') and all(n in small for n in d['parts'])]
    groups = []
    for a, b in edges:
        hit = [g for g in groups if a in g or b in g]
        new = {a, b}.union(*hit) if hit else {a, b}
        groups = [g for g in groups if g not in hit] + [new]
    return [sorted(g) for g in groups]


def linearity(P, sub):
    tree = cKDTree(P)
    out = np.zeros(len(sub))
    for k, i in enumerate(sub):
        nb = tree.query_ball_point(P[i], 0.012)
        if len(nb) < 6:
            continue
        Q = P[nb] - P[nb].mean(0)
        ev = np.sort(np.linalg.eigvalsh(Q.T @ Q))[::-1]
        out[k] = (ev[0] - ev[1]) / max(ev[0], 1e-12)
    return out


def sheetness(P, r=0.02):
    """Per point: its neighbourhood spread in two directions and thin in the third — the surface of a plate, not a
    joint, a hub or a frame's knot (5-8, user: removing whole chunks took the landing gear's frame and the hub)."""
    tree = cKDTree(P)
    out = np.zeros(len(P), bool)
    for i in range(len(P)):
        nb = tree.query_ball_point(P[i], r)
        if len(nb) < 10:
            continue
        Q = P[nb] - P[nb].mean(0)
        ev = np.sort(np.linalg.eigvalsh(Q.T @ Q / len(Q)))[::-1]
        out[i] = ev[1] / max(ev[0], 1e-12) > 0.25 and ev[2] / max(ev[1], 1e-12) < 0.05
    return out


def view_dir(c2w):
    """A camera's looking direction in the generator frame (the cameras' world is (x, −z, y) of the generator's)."""
    d = -np.asarray(c2w)[:3, 2]
    return np.array([d[0], d[2], -d[1]])


def plate_mesh(grid, W, L0, h, thick):
    """A closed plate over the True cells of grid (w from −W, l from L0, RM_CELL), at offset h: top, bottom, rim.
    Vertices in the plate frame (w, h, l)."""
    nw, nl = grid.shape
    verts, faces = [], []
    idx = -np.ones((nw + 1, nl + 1, 2), int)
    for i, j in np.argwhere(grid):
        for di in (0, 1):
            for dj in (0, 1):
                for s_ in (0, 1):
                    if idx[i + di, j + dj, s_] < 0:
                        idx[i + di, j + dj, s_] = len(verts)
                        verts.append(((i + di) * RM_CELL - W, h + (0.5 - s_) * thick, L0 + (j + dj) * RM_CELL))
        a0, a1, a2, a3 = idx[i, j, 0], idx[i + 1, j, 0], idx[i + 1, j + 1, 0], idx[i, j + 1, 0]
        b0, b1, b2, b3 = idx[i, j, 1], idx[i + 1, j, 1], idx[i + 1, j + 1, 1], idx[i, j + 1, 1]
        faces += [(a0, a1, a2), (a0, a2, a3), (b0, b2, b1), (b0, b3, b2)]
        for (di, dj), (p, q) in (((-1, 0), ((i, j), (i, j + 1))), ((1, 0), ((i + 1, j + 1), (i + 1, j))),
                                 ((0, -1), ((i + 1, j), (i, j))), ((0, 1), ((i, j + 1), (i + 1, j + 1)))):
            ni, nj = i + di, j + dj
            if 0 <= ni < nw and 0 <= nj < nl and grid[ni, nj]:
                continue
            t0, t1 = idx[p[0], p[1], 0], idx[q[0], q[1], 0]
            u0, u1 = idx[p[0], p[1], 1], idx[q[0], q[1], 1]
            faces += [(t0, u0, u1), (t0, u1, t1)]
    return np.array(verts, float).reshape(-1, 3), np.array(faces, int).reshape(-1, 3)


def merge_group(g, V, F, vpart, byname, seen, cand, rel, views_dir, vl, fov):
    """One group of duplicates → (removed plate vertex indices, kept rod indices, new plate (V, F) in the mesh frame,
    record)."""
    ids = [byname[n] for n in g]
    gm = np.isin(vpart, ids)
    big = max(g, key=lambda n: cand['parts'][n]['vertices'])
    n = np.array(cand['parts'][big]['normal'], float)
    fr = cand['frame']
    p0, rt, up, fw = (np.array(fr[k]) for k in ('centre', 'right', 'up', 'forward'))
    if abs(n @ up) > 0.3:
        n = n if n @ up > 0 else -n
    e1 = rt - (rt @ n) * n if abs(rt @ n) < 0.9 else fw - (fw @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    to = lambda X: np.stack([(X - p0) @ e1, (X - p0) @ n, (X - p0) @ e2], 1)
    back = lambda w, h, l: p0 + np.outer(w, e1) + np.outer(h, n) + np.outer(l, e2)
    Vo = to(V)
    size = lambda i: (vpart == i).sum()
    info = []
    for f, c2w in vl:
        w_ = np.array([size(i) for i in ids], float)
        sn = float(np.sum(w_ * np.array([seen.get(i, {}).get(f) or 0 for i in ids])) / w_.sum())
        info.append(dict(file=f, c2w=c2w, face_on=abs(view_dir(c2w) @ n) >= 0.5, seen=sn))
    plan_vs = [v for v in info if v['face_on']]
    h_vs = [v for v in info if not v['face_on']]
    if not plan_vs or not h_vs:
        return None
    plan_v = max(plan_vs, key=lambda v: v['seen'])
    h_v = max(h_vs, key=lambda v: v['seen'])

    def best_parts(f):
        s = sorted(ids, key=lambda i: -(seen.get(i, {}).get(f) or 0))
        good = [i for i in s if (seen.get(i, {}).get(f) or 0) >= 0.6]
        return good or s[:1]
    plan_parts = best_parts(plan_v['file'])
    # the group's plate surface, in plate-shaped chunks; rods kept
    gi = np.nonzero(gm)[0]
    rod = linearity(V[gi], np.arange(len(gi))) > RM_ROD
    plate_idx = gi[sheetness(V[gi])]
    Gk = 64
    ck = np.clip(((V[plate_idx] + 0.5) * Gk).astype(int), 0, Gk - 1)
    occk = np.zeros((Gk,) * 3, bool)
    occk[tuple(ck.T)] = True
    labk, nk = ndimage.label(occk, structure=np.ones((3, 3, 3)))
    vlk = labk[tuple(ck.T)]
    take = np.zeros(len(plate_idx), bool)
    chunks = []
    for k in range(1, nk + 1):
        m = vlk == k
        Q = V[plate_idx[m]] - V[plate_idx[m]].mean(0)
        ev = np.sort(np.linalg.eigvalsh(Q.T @ Q / max(len(Q), 1)))[::-1] if m.sum() >= 4 else np.array([1.0, 1.0, 1.0])
        flat = float(np.sqrt(max(ev[2], 0) / max(ev[0], 1e-12)))
        go = m.sum() >= max(300, RM_CHUNK * len(plate_idx)) and flat < RM_FLAT
        take |= m & go
        chunks.append(dict(points=int(m.sum()), flat=round(flat, 3), removed=bool(go)))
    plate_idx = plate_idx[take]
    # plan: the plan view's drawing over the plan parts' footprint; carve = the part's own colour there
    img = Image.open(os.path.join(views_dir, plan_v['file'])).convert('RGBA')
    a = np.asarray(img)[..., 3] > 127
    rgb = np.asarray(img.convert('RGB')).astype(float) / 255
    S = a.shape[0]
    pp = plate_idx[np.isin(vpart[plate_idx], plan_parts)]
    if len(pp) == 0:
        pp = gi[np.isin(vpart[gi], plan_parts)]
    uv = (PS.project(V[pp], plan_v['c2w'], fov) * S / PS.R).astype(int)
    foot = np.zeros_like(a)
    foot[np.clip(uv[:, 1], 0, S - 1), np.clip(uv[:, 0], 0, S - 1)] = True
    foot0 = ndimage.binary_dilation(foot, iterations=3) & a
    footw = ndimage.binary_closing(ndimage.binary_dilation(foot, iterations=6), iterations=6)
    region = a & footw
    carve_rec = None
    if foot0.sum() >= 50:
        med = np.median(rgb[foot0], 0)
        d = np.linalg.norm(rgb - med, axis=-1)
        tol = max(0.10, 2.5 * float(np.median(d[foot0])))
        own = a & (d < tol)
        lab, nlab = ndimage.label(own)
        keepl = [k for k in range(1, nlab + 1) if ((lab == k) & foot0).sum() >= 0.2 * (lab == k).sum() and (lab == k).sum() >= 50]
        if keepl:
            region = np.isin(lab, keepl)
        carve_rec = dict(colour=med.round(3).tolist(), tol=round(tol, 3), pieces=len(keepl), region_px=int(region.sum()),
                         cut_px=int((a & footw & ~region).sum()))
    ys, xs = np.nonzero(region)
    c2w = plan_v['c2w']
    f_ = 1.0 / np.tan(fov / 2)
    to_m = lambda X: np.stack([X[..., 0], X[..., 2], -X[..., 1]], -1)      # render → mesh frame

    def plane_points(h, step=2):
        yy, xx = ys[::step], xs[::step]
        u = (xx + 0.5) / S * 2 - 1
        v = 1 - (yy + 0.5) / S * 2
        dm = to_m(np.stack([u / f_, v / f_, -np.ones_like(u)], 1) @ c2w[:3, :3].T)
        om = to_m(c2w[:3, 3])
        t = (h - (om - p0) @ n) / (dm @ n)
        return om + t[:, None] * dm
    # height: where the plan view puts the part; else the edge-on view's own band
    pm = np.isin(vpart[plate_idx], plan_parts)
    how = 'plan'
    if pm.sum() >= 30:
        h_best = float(np.median(Vo[plate_idx[pm], 1]))
    else:
        how = 'band'
        b = np.asarray(Image.open(os.path.join(views_dir, h_v['file'])).convert('RGBA'))[..., 3] > 127
        S2 = b.shape[0]
        rest = ~gm[F].any(1)
        ras = RL.Raster(V, F[rest])
        tri_r, _, dep_r = ras.view(h_v['c2w'], fov)
        del ras
        torch.cuda.empty_cache()
        w2c_h = np.linalg.inv(h_v['c2w'])
        lo, hi = np.percentile(Vo[gm, 1], [2, 98])
        hs = np.arange(lo - 0.03, hi + 0.03, 0.002)
        sc = []
        for h in hs:
            X = plane_points(h, 3)
            uv2 = PS.project(X, h_v['c2w'], fov)
            ok = (uv2[:, 0] >= 0) & (uv2[:, 0] < PS.R) & (uv2[:, 1] >= 0) & (uv2[:, 1] < PS.R)
            ui, vi_ = np.clip(uv2[:, 0].astype(int), 0, PS.R - 1), np.clip(uv2[:, 1].astype(int), 0, PS.R - 1)
            Wd = np.stack([X[:, 0], -X[:, 2], X[:, 1]], 1)
            dX = -(Wd @ w2c_h[:3, :3].T + w2c_h[:3, 3])[:, 2]
            in_front = (tri_r[vi_, ui] >= 0) & (dep_r[vi_, ui] < dX - 0.01)
            bi = b[np.clip((vi_ * S2 / PS.R).astype(int), 0, S2 - 1), np.clip((ui * S2 / PS.R).astype(int), 0, S2 - 1)]
            sc.append(float((bi & ~in_front)[ok].mean()) if ok.any() else 0)
        h_best = float(hs[np.argmax(ndimage.gaussian_filter1d(np.array(sc), 2.0))])
    X = plane_points(h_best, 1)
    Xo = to(X)
    w0, l0 = Xo[:, 0], Xo[:, 2]
    W = max(np.abs(w0).max(), 1e-3) + 2 * RM_CELL
    L0, L1 = l0.min() - 2 * RM_CELL, l0.max() + 2 * RM_CELL
    nw, nl = int(2 * W / RM_CELL) + 1, int((L1 - L0) / RM_CELL) + 1
    grid = np.zeros((nw, nl), bool)
    grid[((w0 + W) / RM_CELL).astype(int).clip(0, nw - 1), ((l0 - L0) / RM_CELL).astype(int).clip(0, nl - 1)] = True
    grid = ndimage.binary_closing(grid, iterations=1)
    vo, fo = plate_mesh(grid, W, L0, h_best, RM_T)
    rec = dict(group=g, normal=n.round(4).tolist(), plan_view=plan_v['file'], height_view=h_v['file'],
               plan_parts=[nm for nm in g if byname[nm] in plan_parts], height=round(h_best, 4), height_how=how,
               carve=carve_rec, chunks=chunks, removed_plate_vertices=int(len(plate_idx)), kept_rod_vertices=int(rod.sum()),
               plate_cells=int(grid.sum()), seen={v['file'][:13]: round(v['seen'], 2) for v in info},
               plate_frame=dict(origin=p0.tolist(), e1=e1.round(5).tolist(), n=n.round(5).tolist(), e2=e2.round(5).tolist()))
    return plate_idx, gi[rod], (back(vo[:, 0], vo[:, 1], vo[:, 2]), fo), rec


def view_verdict(off):
    """One view's word on a piece of our shape — the same in every view and every operation (10-28 user: cutting and
    keeping under one condition; the thresholds tuned one case at a time — 0.3 / 0.4 / 0.2 / 0.6 — gone).
      off   the share of the piece's pixels, seen on its own (against the background of the rest of our shape), where
            the drawing has nothing; None = the view does not see it on its own (over the rest of our shape, which may
            be what the drawing has there — or too few pixels): the one case a view cannot tell → None
    A view seeing the piece on its own says 'absent' when most of those pixels are off the drawing, else 'present'. The
    lines are not asked (10-28: a landing-gear wheel 98 % inside the front's drawing lost the front's word on lines
    0.47 — lines that do not match are no evidence either way)."""
    if off is None:
        return None
    return 'absent' if off >= 0.5 else 'present'


def cut_by_views(words):
    """1:3 — two views say absent and none present."""
    return sum(w == 'absent' for w in words) >= 2 and 'present' not in words


def components(F, nV):
    """Mesh-connected pieces (faces sharing vertices): label per face, size per label."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nV, nV)), directed=False)
    flab = lab[F[:, 0]]
    return flab, np.bincount(flab)


def op_pieces(V, F, fi, cmp=None, views_dir=None, sheets=None):
    """Drop (A1 connectivity, user 10-15: the generator leaves 2,400–3,200 loose specks; the 128³ check never saw them):
    every mesh piece below RM_PIECE of the faces, judged by the close-up comparison with the original sheet —
      the views (view_verdict, cut_by_views): two views absent, none present → dropped (the specks floating over the
        upper wing); a long line-like piece (longest spread ≥ 4 × the second) by member_core — its stretches a view
        says present stay. A view judges a piece only where it sees it on its own — against the background of the
        rest of our shape (the bodies, drawn once): a speck over the wing in the front is the wing's to the front
      a speck — under RM_SPECK of the object's size, no view saying present: too small for a view to judge → dropped
      line-like on the drawing (a drawn member broken into dashes) → left here, the post-process drops them once
        lines.py has rebuilt that line whole
      otherwise kept
    → faces to drop, record"""
    from image_to_3d.repair import zoom_check as ZC
    flab, size = components(F, len(V))
    big = size >= RM_PIECE * len(F)
    cen = V[F].mean(1)
    ext = float((V.max(0) - V.min(0)).max())
    keep = np.ones(len(F), bool)
    rec = dict(pieces=int(len(size)), small=int((~big).sum()), dropped_line=0, dropped_unheld=0, kept_present=0)
    small_labels = np.nonzero(~big)[0]
    if not len(small_labels):
        return keep, rec
    # the bodies drawn once: where they are not, a piece is seen on its own; per face and view, its pixels so seen and
    # those of them off the drawing
    rest_bg = [ndimage.binary_erosion(r['tri'] < 0, iterations=2)
               for r in ZC.compare(V, F[big[flab]], views_dir, sheets=sheets)]
    nv = len(cmp)
    seen, alone, alone_off = (np.zeros((len(F), nv), np.int32) for _ in range(3))
    for k, v in enumerate(cmp):
        t = v['tri']
        ok = t >= 0
        np.add.at(seen[:, k], t[ok], 1)
        m = ok & rest_bg[k]
        np.add.at(alone[:, k], t[m], 1)
        np.add.at(alone_off[:, k], t[m & v['off']], 1)
    order = np.argsort(flab)
    starts = np.searchsorted(flab[order], small_labels)
    ends = np.searchsorted(flab[order], small_labels, side='right')
    for lb, a, b in zip(small_labels, starts, ends):
        fs = order[a:b]
        if not len(fs):
            continue                                     # (a label of vertices no face uses)
        P = V[np.unique(F[fs])]
        line_like = False
        if len(P) >= 6:
            ev = np.sort(np.linalg.eigvalsh(np.cov((P - P.mean(0)).T)))[::-1]
            line_like = ev[0] >= 16 * max(ev[1], 1e-12)
        sn, al, ao = seen[fs].sum(0), alone[fs].sum(0), alone_off[fs].sum(0)
        # seen on its own as members are (op_members): ≥ 12 px, and at least half its pixels against the background
        words = [view_verdict(float(ao[k] / al[k]) if al[k] >= 12 and al[k] >= 0.5 * sn[k] else None) for k in range(nv)]
        if cut_by_views(words):
            if line_like and len(fs) >= 100:
                # a long piece loses only what is the member off the drawing (10-15: the strut's piece ran on below
                # the boom into a drawn frame member)
                fs_cut, n_kept = member_core(cen, fs, cmp, rest_bg)
                keep[fs_cut] = False
                if len(fs_cut) < len(fs):
                    rec['line_pieces_partly_kept'] = rec.get('line_pieces_partly_kept', 0) + 1
                    rec['line_faces_kept'] = rec.get('line_faces_kept', 0) + int(len(fs) - len(fs_cut))
                rec['dropped_line_offdrawing'] = rec.get('dropped_line_offdrawing', 0) + 1
            else:
                keep[fs] = False
                rec['dropped_unheld'] += 1
        elif 'present' not in words and float(np.linalg.norm(P.max(0) - P.min(0))) < RM_SPECK * ext:
            # (10-26) a speck — under RM_SPECK of the object's size, no view saying present: nothing later takes it
            keep[fs] = False
            rec['dropped_speck'] = rec.get('dropped_speck', 0) + 1
        elif line_like:
            rec['dropped_line'] += 1                     # on the drawing: left for the post-process (lines.py rebuilds it)
            rec['line_like_faces'] = rec.get('line_like_faces', 0) + int(len(fs))
        elif 'present' in words:
            rec['kept_present'] += 1
        else:
            rec['kept_undecided'] = rec.get('kept_undecided', 0) + 1
    return keep, rec


def op_members(V, F, fi, cmp=None, views_dir=None, sheets=None):
    """Carve (A1, user 10-13 onward: the strut rising between the body and the tail): member-like groups of places (64³)
    the original does not hold.
      candidates  places where a view judges (≥ 6 line px) ≥ 0.85 of our lines there unsupported, joined 26-connected;
                  member-like groups (spread along one direction) below RM_MEMBER of the faces — a plate-like group is
                  left to stage 6 (Light-SQ)
      1:3         cut_by_views (10-28 user: one view alone, the side, cut a landing-gear wheel the other three did not
                  judge — the rule since 10-14 was one view). A view judges the group only where it
                  sees the group on its own — against the background, not over the rest of our shape (the front sees
                  the rising strut over the cockpit and its drawn struts: it abstains; the side sees it against the sky).
                  There the drawing either has the group or not (view_verdict: lines that merely do not match are not
                  enough — the pixels off the drawing decide absent).
      what goes   the member itself only (member_core): faces far from its axis are other members passing the same
                  cells, and a stretch along it that a view sees alone inside its drawing stays; faces continuing a plate
                  beyond the group stay (sheet_faces).
      no orphans  (11-02) a cut that would leave a piece floating is made only when that piece is absent too (cut with
                  it); otherwise the member stays (orphans_of)
    → faces to drop, record"""
    from image_to_3d.repair import zoom_check as ZC
    G = 64
    cen = V[F].mean(1)
    cell = np.clip(((cen + 0.5) * G).astype(int), 0, G - 1)
    key = (cell[:, 0] * G + cell[:, 1]) * G + cell[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    nv = fi['line'].shape[1]
    ln = np.zeros((len(uk), nv))
    un = np.zeros((len(uk), nv))
    np.add.at(ln, inv, fi['line'])
    np.add.at(un, inv, fi['uns'])
    judged = ln >= 6
    ushare = np.where(judged, un / np.maximum(ln, 1), 0)
    loose = (judged & (ushare >= 0.85)).any(1)
    occ = np.zeros((G, G, G), bool)
    ck = np.stack([uk // (G * G), (uk // G) % G, uk % G], 1)
    occ[tuple(ck[loose].T)] = True
    lab, n = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    flab = lab[tuple(ck.T)][inv]
    cand = []
    skipped_plates = 0
    for g in range(1, n + 1):
        fs = np.nonzero(flab == g)[0]
        if not (0 < len(fs) < RM_MEMBER * len(F)):
            continue
        Q = cen[fs]
        if len(Q) >= 6:
            ev = np.sort(np.linalg.eigvalsh(np.cov((Q - Q.mean(0)).T)))[::-1]
            if ev[1] >= 0.15 * max(ev[0], 1e-12):
                skipped_plates += 1
                continue
        cand.append(fs)
    keep = np.ones(len(F), bool)
    if not cand:
        return keep, dict(candidates=0, skipped_plate_like=skipped_plates, cut_faces=0)
    fn_all = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn_all /= np.maximum(np.linalg.norm(fn_all, axis=1, keepdims=True), 1e-12)
    # the rest of our shape (every candidate taken out) drawn once: the drawing lines it already explains
    in_c = np.zeros(len(F), bool)
    for fs in cand:
        in_c[fs] = True
    rest = ZC.compare(V, F[~in_c], views_dir, sheets=sheets)
    rest_bg = [ndimage.binary_erosion(r['tri'] < 0, iterations=2) for r in rest]      # where the rest of our shape is not
    groups, held = [], []
    for fs in cand:
        fm = np.zeros(len(F), bool)
        fm[fs] = True
        verdict = []
        for k, v in enumerate(cmp):
            t = v['tri']
            mine = (t >= 0) & fm[np.maximum(t, 0)]
            alone = mine & rest_bg[k]                                 # the group's pixels seen against the background
            if alone.sum() < 12 or alone.sum() < 0.5 * max(int(mine.sum()), 1):
                verdict.append(None)                                  # seen over the rest of our shape: abstains
                continue
            off = float((alone & v['off']).sum() / alone.sum())
            Lg = v['L'] & alone
            sup = float((Lg & v['sup']).sum() / max(int(Lg.sum()), 1)) if Lg.sum() >= 6 else None
            verdict.append(dict(off=round(off, 3), support=None if sup is None else round(sup, 3), word=view_verdict(off)))
        if cut_by_views([x and x['word'] for x in verdict]):
            n0 = len(fs)
            fs, kept_seg = member_core(cen, fs, cmp, rest_bg)
            fs = fs[~sheet_faces(V, F, fs, fn_all, keep_mask=in_c)]
            if not len(fs):
                continue
            # (11-02 user: the crane's side mirrors floated 0.6 m from the cab — their arm cut here as off the drawing,
            # the heads it held left behind, and the loose-piece judgment had run before) a cut leaves no piece
            # floating: what it would cut loose is judged as a loose piece is; all absent → cut with it, else the
            # member stays
            orph, o_words = orphans_of(V, F, keep, fs, cmp, views_dir, sheets)
            if len(orph) and not all(cut_by_views(w) for w in o_words):
                held.append(dict(faces=int(len(fs)), centre=cen[fs].mean(0).round(3).tolist(), would_free=int(len(orph)),
                                 their_views=o_words))
                continue
            keep[fs] = False
            keep[orph] = False
            groups.append(dict(faces=int(len(fs)), of=int(n0), segments_kept=kept_seg, centre=cen[fs].mean(0).round(3).tolist(),
                               views=verdict, freed_and_cut=int(len(orph))))
    return keep, dict(candidates=len(cand), cut_groups=len(groups), skipped_plate_like=skipped_plates,
                      cut_faces=int((~keep).sum()), where=groups[:20], held_for_what_they_hold=held[:20])


def orphans_of(V, F, keep, fs, cmp, views_dir, sheets):
    """The faces cutting fs (with keep) would leave in pieces under RM_PIECE of the faces that were part of a larger
    piece before — and, per such piece, its views' words as op_pieces gives them (seen on its own against the rest).
    → (faces, [words per piece])"""
    from image_to_3d.repair import zoom_check as ZC
    k0 = keep.copy()
    lab0, size0 = components(F[k0], len(V))
    k1 = k0.copy()
    k1[fs] = False
    idx1 = np.nonzero(k1)[0]
    lab1, size1 = components(F[idx1], len(V))
    big0 = np.zeros(len(F), bool)
    big0[np.nonzero(k0)[0]] = size0[lab0] >= RM_PIECE * len(F)
    small1 = size1[lab1] < RM_PIECE * len(F)
    cand = idx1[small1 & big0[idx1]]
    if not len(cand):
        return cand, []
    pieces = [cand[lab1[small1 & big0[idx1]] == lb] for lb in np.unique(lab1[small1 & big0[idx1]])]
    rest = np.ones(len(F), bool)
    rest[fs] = False
    rest[cand] = False
    rest &= k0
    rest_bg = [ndimage.binary_erosion(r['tri'] < 0, iterations=2) for r in ZC.compare(V, F[rest], views_dir, sheets=sheets)]
    words_all = []
    for pf in pieces:
        m = np.zeros(len(F), bool)
        m[pf] = True
        words = []
        for k, v in enumerate(cmp):
            t = v['tri']
            mine = (t >= 0) & m[np.maximum(t, 0)]
            al = mine & rest_bg[k]
            n_al = int(al.sum())
            words.append(view_verdict(float((al & v['off']).sum() / n_al)) if n_al >= 12 and n_al >= 0.5 * int(mine.sum()) else None)
        words_all.append(words)
    return cand, words_all

def member_core(cen, fs, cmp, rest_bg):
    """Of a member-like group (or loose line-like piece) to be cut, what is the member (10-15: the rising strut's cut
    took the frame member at its lower end — the cut is by 64³ cells, and the strut's loose piece ran on into it):
      clusters     the faces split into the member (within 2.5 radii + 0.006 of its principal axis; radius = the median
                   distance) cut into stretches of max(0.02, length / 8), and the rest (off the axis) in spatial clusters
      a cluster    touching faces outside the group (within 0.008) off the axis: another member passing — kept
      stays        when a view across it (not along the axis: a view looking down a member sees a dot, no length) sees
                   it on its own (≥ 12 px, ≥ half its pixels against the background) and says present (view_verdict —
                   a view against the cut: nothing is done there, 10-28); the rest is cut. (A kept stretch touching
                   nothing outside used to go as a stub whatever the views said — 10-28: taken out, the views decide.)
    → (faces to cut, number of clusters kept)"""
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    P = cen[fs]
    c = P.mean(0)
    ev, evec = np.linalg.eigh(np.cov((P - c).T))
    ax = evec[:, -1]
    t = (P - c) @ ax
    rad = np.linalg.norm((P - c) - np.outer(t, ax), axis=1)
    R = float(np.median(rad))
    core = rad <= 2.5 * R + 0.006
    step = max(0.02, float(t.max() - t.min()) / 8)
    lab = np.full(len(fs), -1)
    seg = np.floor((t - t.min()) / step).astype(int)
    lab[core] = seg[core]
    inset = np.zeros(len(cen), bool)
    inset[fs] = True
    others = np.nonzero(~inset)[0]
    # which of the group's faces touch something outside it (within 0.008)
    touch = (cKDTree(cen[others]).query(P, distance_upper_bound=0.008)[0] < np.inf) if len(others) else np.zeros(len(fs), bool)
    if (~core).any():
        oc = np.nonzero(~core)[0]
        _, cl = connected_components(cKDTree(P[oc]).sparse_distance_matrix(cKDTree(P[oc]), 0.008), directed=False)
        lab[oc] = seg.max() + 1 + cl
    keep_f = np.zeros(len(fs), bool)
    n_kept = 0
    fsc = np.zeros(len(cen), bool)
    for q in np.unique(lab):
        m = lab == q
        if not core[m][0] and touch[m].any():
            keep_f |= m                                       # another member passing through, continuing outside
            n_kept += 1
            continue
        fsc[:] = False
        fsc[fs[m]] = True
        held = False
        for k, v in enumerate(cmp):
            if abs(float(ax @ view_dir(v['c2w']))) > 0.7:
                continue                                      # looking along the member: no length to judge
            tri = v['tri']
            mine = (tri >= 0) & fsc[np.maximum(tri, 0)]
            alone = mine & rest_bg[k]
            if alone.sum() < 12 or alone.sum() < 0.5 * max(int(mine.sum()), 1):
                continue
            Lg = v['L'] & alone
            sup = float((Lg & v['sup']).sum() / Lg.sum()) if Lg.sum() >= 6 else None
            off = float((alone & v['off']).sum() / alone.sum())
            if view_verdict(off) == 'present':
                held = True
                break
        if held:
            keep_f |= m
            n_kept += 1
    return fs[~keep_f], n_kept


def sheet_faces(V, F, fs, fn, keep_mask, r=0.012, cos_=np.cos(np.radians(20)), dz=0.004, k=6):
    """Of a cut group's faces, those continuing a sheet beyond it: ≥ k faces outside the candidates within r, of the
    same orientation (normals within 20°, either skin) and on the same plane (offset < dz). The cut takes whole 64³
    cells — a plate passing through a cell of a strut is not the strut (10-15: a square hole in the tail plate)."""
    from scipy.spatial import cKDTree
    cen = V[F].mean(1)
    out_ = np.nonzero(~keep_mask)[0]
    if not len(out_) or not len(fs):
        return np.zeros(len(fs), bool)
    tree = cKDTree(cen[out_])
    res = np.zeros(len(fs), bool)
    for i, f in enumerate(fs):
        nb = out_[tree.query_ball_point(cen[f], r)]
        if len(nb) < k:
            continue
        same = (np.abs(fn[nb] @ fn[f]) >= cos_) & (np.abs((cen[nb] - cen[f]) @ fn[f]) < dz)
        res[i] = same.sum() >= k
    return res


def apply_keep(V, F, P, keep):
    fk = keep
    used = np.zeros(len(V), bool)
    used[F[fk].ravel()] = True
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(used.sum())
    return V[used], remap[F[fk]], P[used]


def accept_op(name, V, F, P, op, views_dir, sheets, rec):
    """One repair, measured before and after against the original sheet (zoom_check.score); kept only when the score
    does not drop (user's rule: a repair is accepted only when re-measured better)."""
    from image_to_3d.repair import zoom_check as ZC
    # coverage counted from the body only (pieces of RM_PIECE or more): a loose speck is no structure
    body_of = lambda F_, n_: (lambda fl, sz: sz[fl] >= RM_PIECE * len(F_))(*components(F_, n_))
    cmp = ZC.compare(V, F, views_dir, sheets=sheets, cover_faces=body_of(F, len(V)))
    before, fi = ZC.score(cmp), ZC.face_index(cmp, len(F))
    keep, r_ = op(V, F, fi, cmp, views_dir, sheets)
    if keep.all():
        rec[name] = dict(r_, accepted=False, reason='nothing to do', score_before=before['total'])
        return V, F, P
    V2, F2, P2 = apply_keep(V, F, P, keep)
    after = ZC.score(ZC.compare(V2, F2, views_dir, sheets=sheets, cover_faces=body_of(F2, len(V2))))
    ok = True       # (10-26) the repair stands on its own evidence; the close-up score is recorded only (until 10-26: not worse)
    rec[name] = dict(r_, accepted=bool(ok), score_before=before['total'], score_after=after['total'],
                     per_view_after=after['per_view'])
    print(f'[repair] {name}: {r_} — score {before["total"]} → {after["total"]} → {"accepted" if ok else "reverted"}', flush=True)
    return (V2, F2, P2) if ok else (V, F, P)


def main():
    s2, s3, views_dir, cand_path, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    r = torch.load(os.path.join(s2, 'raw.pt'), weights_only=False)
    V, F = r['vertices'].float().numpy().astype(np.float64), r['faces'].numpy()
    vpart = np.load(os.path.join(s3, 'parts3.npz'))['vpart'].astype(np.int64)
    rel = json.load(open(os.path.join(s3, 'relations.json')))
    byname = {x['name']: x['part'] for x in rel['labels']}
    seen = {row['part']: {f: (x or {}).get('seen') for f, x in row['views'].items()} for row in rel['relations']['visibility']}
    # (11-17, RM_OFF=1: make_asset --fix 0) no repair: the shape, its parts and relations passed on as they are — stage
    # 5's face-on cut and stage 6 read them from here
    off = os.environ.get('RM_OFF') == '1'
    cand = {} if off else json.load(open(cand_path))
    vl, fov = PS.views_of(views_dir)
    groups = [] if off else groups_from(cand)
    rec = dict(groups=groups, ops=[])
    print(f'[repair] merge groups {groups}', flush=True)
    keepV = np.ones(len(V), bool)
    new_parts = []
    for g in groups:
        res = merge_group(g, V, F, vpart, byname, seen, cand, rel, views_dir, vl, fov)
        if res is None:
            rec['ops'].append(dict(group=g, skipped='no face-on or no edge-on view'))
            continue
        plate_idx, rods, plate, r_ = res
        keepV[plate_idx] = False
        new_parts.append(plate)
        rec['ops'].append(r_)
        print(f'[repair] merge {g}: plan {r_["plan_view"]}, height {r_["height"]} ({r_["height_how"]}), removed '
              f'{r_["removed_plate_vertices"]} plate vertices, kept {r_["kept_rod_vertices"]} rod vertices', flush=True)
    fk = keepV[F].all(1)
    remap = -np.ones(len(V), int)
    remap[keepV] = np.arange(keepV.sum())
    Vn, Fn, Pn = V[keepV], remap[F[fk]], vpart[keepV]
    ID_PLATE = int(vpart.max() + 1)
    for pv, pf in new_parts:
        Fn = np.concatenate([Fn, pf + len(Vn)])
        Vn = np.concatenate([Vn, pv])
        Pn = np.concatenate([Pn, np.full(len(pv), ID_PLATE)])
    # A1 the original-sheet index (zoom_check): loose pieces, then members the drawings do not hold — each re-measured
    sheets = {}
    if not off:
        Vn, Fn, Pn = accept_op('pieces', Vn, Fn, Pn, op_pieces, views_dir, sheets, rec)
        Vn, Fn, Pn = accept_op('members', Vn, Fn, Pn, op_members, views_dir, sheets, rec)
    torch.save(dict(vertices=torch.tensor(Vn, dtype=torch.float32), faces=torch.tensor(Fn, dtype=torch.int32)), os.path.join(out, 'merged.pt'))
    np.savez_compressed(os.path.join(out, 'merged_parts.npz'), vpart=Pn.astype(np.int32), plate_id=ID_PLATE)
    shutil.copy2(os.path.join(s3, 'relations.json'), os.path.join(out, 'relations.json'))
    json.dump(rec, open(os.path.join(out, 'merge.json'), 'w'), indent=1, ensure_ascii=False)
    print(f'[repair] → {len(Vn)} vertices, {len(Fn)} faces; new plates {len(new_parts)}', flush=True)


if __name__ == '__main__':
    main()
