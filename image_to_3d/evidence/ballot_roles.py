"""The ballot and the closing's patches from the depth witnesses, each in its role (11-13 … 11-16 user) — the 3DGS's two
jobs without the 3DGS: stage 4's 'empty' / 'present' per 32³ cell, and the depth the closing bridges see-through holes
at. No learned component of its own.

Elections and ballots. Every judgement is an election; a model votes with as many ballots as its grade for that
election (from the models' strengths: MoGe-2 local shape, MapAnything cross-view consistency, DA3 depth and its
confidence). A ballot is a real run: the original picture or one transformed picture (a camera turned on its centre, a
zoom, a blur) whose depth is mapped back to the original camera — never a copy. Every ballot is a whole vote.
  a cell 'removed' — the election of local shape (concave / protruding): MoGe-2 3, DA3 1, MapAnything 1
  a cell 'added'   — the election of depth structure and placement:      MoGe-2 3, MapAnything 2, DA3 1
VGGT is outside the ballot, the check on MoGe-2's ballots (the two overlap, rank correlation 0.90 over the five test
objects): MoGe-2's word in a view stands only where VGGT says the same. VGGT's two runs (the original, one transformed,
on the GPU) are one checker, not two: their depths as one — the middle where they agree within the tolerance, unknown
where they do not (11-16 user: not a choice between the two, one checker of both).
Within a view: a model whose ballots split (under 2/3 alike) abstains there; the view's word is its ballots' majority,
and only with two different models in that majority. Across the views:
  removed  two views or more say empty, none says present or agree — and no ballot of any view, the checker's too,
           calls the cell present or agreeing (the veto; a part was lost before to one view's 'empty')
  added    (switch EV_VOTE_ADD2, 11-25 user: off by default) off — the rule of 11-16: a view says present, none says
           empty, every picture's outline holds the cell; on — two views or more show it present, each on its own
           picture (the cells a view calls present, projected on that view's picture as cells' footprints, cover the
           cell's place there), none says empty and no ballot of any view, the checker's too, does (the veto), every
           picture's outline holds the cell (11-24 user: removing's rule, two views and the veto). Either way the added
           cells touch the shape or come three or more together
  else     unknown — the cell stays as it is (11-13 user: parts were lost before to 'unknown')

How it came to this (11-13 … 11-16, test/1113_c, test/1116_a, test/1116_b; five objects, the user's verdicts on the
shapes): the ballot before weighed a 3DGS face patch per view with the witnesses at half strength; four role designs
without the 3DGS (d3…d6) each lost or grew parts the others kept; the base — d4's make-up (VGGT as the checker) with
the rules of the ballot before (the veto, the touch) — took the removals from 15 cells to 2 on the crane; VGGT's
transformed run in the checker was kept on every object; MapAnything at 518 px was not (it helped one object's
patches and cost the others).

The transforms are the ones the 11-13 test kept for each model (test/1113_aug: the views on all four witnesses ×
9 transforms): MoGe-2 pitch+2 and zoom0.87, MapAnything blur1.5 (at 336 px), VGGT zoom0.87. The closing's patches take
the consensus depth of the 'added' election's ballots and the checker's two runs: a pixel's depth where two different
models agree within the tolerance, else none.
"""
import json
import os
import zlib

import numpy as np
from PIL import Image

# a transform: (axis the camera turns on, degrees, zoom, gamma, blur sigma)
AUGS = {'pitch+2': ('x', 2.0, 1.0, 1.0, 0.0), 'zoom0.87': ('x', 0.0, 0.87, 1.0, 0.0), 'blur1.5': ('x', 0.0, 1.0, 1.0, 1.5)}
REM = {'MoGe-2': (3, 'moge2'), 'DA3': (1, 'da3'), 'MapAnything': (1, 'mapanything')}
ADD = {'MoGe-2': (3, 'moge2'), 'MapAnything': (2, 'mapanything'), 'DA3': (1, 'da3')}
TRANSFORMS = {'moge2': ['pitch+2', 'zoom0.87'], 'vggt': ['zoom0.87'], 'da3': [], 'mapanything': ['blur1.5']}
CHECKER = ('vggt', ['orig'] + TRANSFORMS['vggt'])
# (11-25 user) the vote's adding by two views and the veto (11-24) a switch, off by default: off is the 11-16 rule
ADD_TWO = os.environ.get('EV_VOTE_ADD2', '0') == '1'


def runs():
    """{transform: [models]} — the runs on transformed views the ballots need beside the witnesses' originals"""
    need = {}
    for m, ts in TRANSFORMS.items():
        for t in ts:
            need.setdefault(t, []).append(m)
    return need


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {'x': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), 'z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def make_views(vdir, out, name):
    """The views dir vdir transformed alike (every real view) → out (pictures, views.json, transforms.json, aug.json)."""
    import cv2
    axis, deg, s, gam, sig = AUGS[name]
    R = _rot(axis, deg)
    os.makedirs(out, exist_ok=True)
    vj = json.load(open(os.path.join(vdir, 'views.json')))
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    fov = float(meta['camera_angle_x'])
    fov2 = 2 * np.arctan(np.tan(fov / 2) / s)
    fr = {f['file_path']: f for f in meta['frames']}
    frames = []
    for f in vj['real']:
        im = np.asarray(Image.open(os.path.join(vdir, f)).convert('RGBA')).astype(np.float32)
        S = im.shape[0]
        F1, F2 = S / 2 / np.tan(fov / 2), S / 2 / np.tan(fov2 / 2)
        K1 = np.array([[F1, 0, S / 2], [0, F1, S / 2], [0, 0, 1]])
        K2 = np.array([[F2, 0, S / 2], [0, F2, S / 2], [0, 0, 1]])
        w = cv2.warpPerspective(im, K2 @ R.T @ np.linalg.inv(K1), (S, S), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        rgb = w[..., :3] / 255
        if gam != 1:
            rgb = rgb ** gam
        if sig:
            rgb = cv2.GaussianBlur(rgb, (0, 0), sig)
        w[..., :3] = np.clip(rgb * 255, 0, 255)
        Image.fromarray(w.astype(np.uint8)).save(os.path.join(out, f))
        cv_ = np.diag([1.0, -1, -1, 1])
        R4 = np.eye(4)
        R4[:3, :3] = R
        frames.append(dict(fr[f], transform_matrix=(np.array(fr[f]['transform_matrix']) @ cv_ @ R4 @ cv_).tolist()))
    json.dump(dict(meta, camera_angle_x=fov2, frames=frames), open(os.path.join(out, 'transforms.json'), 'w'))
    json.dump(vj, open(os.path.join(out, 'views.json'), 'w'))
    json.dump(dict(R=R.tolist(), s=s, fov=fov, fov2=fov2), open(os.path.join(out, 'aug.json'), 'w'))


def back(D, aug, N, S=1024):
    """A transformed view's depth (z on its camera's axis) → the original camera's N² depth (the nearest)."""
    R = np.array(aug['R'])
    F1, F2 = S / 2 / np.tan(aug['fov'] / 2), S / 2 / np.tan(aug['fov2'] / 2)
    h, w = D.shape
    v, u = np.mgrid[0:h, 0:w]
    uu, vv = (u + 0.5) * S / w, (v + 0.5) * S / h
    ok = np.isfinite(D) & (D > 0)
    z = D[ok]
    P = np.stack([(uu[ok] - S / 2) / F2 * z, (vv[ok] - S / 2) / F2 * z, z], 1) @ R.T
    P = P[P[:, 2] > 0]
    u1 = ((P[:, 0] / P[:, 2]) * F1 + S / 2) * N / S
    v1 = ((P[:, 1] / P[:, 2]) * F1 + S / 2) * N / S
    iu, iv = u1.astype(int), v1.astype(int)
    g = (iu >= 0) & (iu < N) & (iv >= 0) & (iv < N)
    out = np.full(N * N, np.inf)
    np.minimum.at(out, iv[g] * N + iu[g], P[g, 2])
    out = out.reshape(N, N)
    out[~np.isfinite(out)] = np.nan
    return out


def depth(wdir, model, aug, view, N):
    """One ballot's depth map at N² in the original camera, or None: the original runs where make_asset keeps them
    (VGGT: single/<view>_geo.npz, the others w_<model>/), a transform's in aug/<name>/w_<model>/ with its aug.json."""
    if aug == 'orig':
        if model == 'vggt':
            p = os.path.join(wdir, 'single', view[:-4] + '_geo.npz')
            D = np.load(p)['pts'][0][..., 2] if os.path.exists(p) else None
        else:
            p = os.path.join(wdir, 'w_' + model, view[:-4] + '.npz')
            D = np.load(p)['depth'] if os.path.exists(p) else None
        if D is None:
            return None
        return np.asarray(Image.fromarray(np.asarray(D, np.float32)).resize((N, N), Image.NEAREST), np.float64)
    p = os.path.join(wdir, 'aug', aug, 'w_' + model, view[:-4] + '.npz')
    if not os.path.exists(p):
        return None
    return back(np.load(p)['depth'].astype(np.float64), json.load(open(os.path.join(wdir, 'aug', aug, 'aug.json'))), N)


def slate(roster):
    """[(name, model, transform)] — a model's ballots: its original, then its transforms"""
    out = []
    for name, (n, m) in roster.items():
        out += [(name, m, t) for t in (['orig'] + TRANSFORMS[m])[:n]]
    return out


def fitted(wdir, model, aug, view, dep, ok_mask, tol, N):
    from image_to_3d.evidence.integrate import fit_affine
    D = depth(wdir, model, aug, view, N)
    if D is None:
        return None
    ok = np.isfinite(D) & ok_mask
    if ok.sum() < 200:
        return None
    s_, t_ = fit_affine(D[ok], dep[ok], tol, np.random.default_rng(zlib.crc32(f'{view}/{model}/{aug}'.encode())))
    return s_ * D + t_


def fused(wdir, model, augs, view, dep, ok_mask, tol, N):
    """a model's runs as one depth: each fitted, the middle where they agree within tol, unknown (nan) where not"""
    ms = [x for x in (fitted(wdir, model, a, view, dep, ok_mask, tol, N) for a in augs) if x is not None]
    if not ms:
        return None
    Ms = np.stack(ms)
    with np.errstate(all='ignore'):
        med = np.nanmedian(Ms, 0)
        if len(ms) > 1:
            med[(np.nanmax(Ms, 0) - np.nanmin(Ms, 0)) > tol] = np.nan
    return med


def decide(views, wdir, occ, insil, fov, tol):
    """views: {file: (c2w, dep, mv, pm)} at integrate.S → (remove, add, record)"""
    from scipy import ndimage
    from image_to_3d.evidence import integrate as I
    G, S = occ.shape[0], I.S
    cache = {}

    def ballot(m, a, v):
        if (m, a, v) not in cache:
            c2w, dep, mv, pm = views[v]
            da = fused(wdir, m, CHECKER[1], v, dep, mv & pm, tol, S) if a == 'fused' else \
                fitted(wdir, m, a, v, dep, mv & pm, tol, S)
            if da is None:
                cache[(m, a, v)] = None
            else:
                vv = I.votes(da, np.isfinite(da), dep, mv, pm, c2w, fov, tol)
                cache[(m, a, v)] = (vv['empty'], vv['present'], vv['agree'])
        return cache[(m, a, v)]

    def opinion(roster, v, kind):
        per = {}
        for name, m, a in slate(roster):
            b = ballot(m, a, v)
            if b is None:
                continue
            e, p, g = b
            per.setdefault(name, []).append((e, p | g) if kind == 'rem' else (p & ~e, e))
        vb = ballot(CHECKER[0], 'fused', v)
        yes_n, no_n, cast = (np.zeros((G,) * 3) for _ in range(3))
        yes_m, no_m = np.zeros((G,) * 3), np.zeros((G,) * 3)
        for name, bl in per.items():
            Y = np.sum([y for y, _ in bl], 0)
            N_ = np.sum([n for _, n in bl], 0)
            n = len(bl)
            split = (np.maximum(Y, N_) < np.ceil(2 * n / 3)) & ((Y > 0) | (N_ > 0)) if n > 1 else np.zeros(Y.shape, bool)
            if vb is not None and name == 'MoGe-2':
                e, p, g = vb
                vy, vn = (e, p | g) if kind == 'rem' else (p & ~e, e)
                split |= ((Y > N_) & ~vy) | ((N_ > Y) & ~vn)
            Y, N_ = np.where(split, 0, Y), np.where(split, 0, N_)
            yes_n += Y
            no_n += N_
            cast += np.where(split, 0, n)
            yes_m += Y > N_
            no_m += N_ > Y
        op = np.zeros((G,) * 3, int)
        op[(yes_n > cast / 2) & (yes_m >= 2)] = 1
        op[(no_n > cast / 2) & (no_m >= 2)] = -1
        return op

    R_ = np.stack([opinion(REM, v, 'rem') for v in views])
    A_ = np.stack([opinion(ADD, v, 'add') for v in views])
    remove = occ & ((R_ == 1).sum(0) >= 2) & ~(R_ == -1).any(0)
    # the veto: no ballot of any view — the checker's too — calls the cell present or agreeing (11-23 user: adding back
    # on its own rule of 11-16; 11-20 had put it on the removing rule, two views and an empty veto)
    pa = np.zeros((G,) * 3, bool)
    for v in views:
        for m, a in sorted({(m, a) for _, m, a in slate(REM) + slate(ADD)} | {(CHECKER[0], 'fused')}):
            b = ballot(m, a, v)
            if b is not None:
                pa |= b[1] | b[2]
    remove &= ~pa
    n_two = None
    if ADD_TWO:
        # (11-24 user) adding by removing's rule — two views and the veto — with each view's word read on its own picture,
        # at the views' one scale: a view's 'present' cell takes its depth from that view's witnesses, and two views'
        # witnesses seldom put a missing part in one 32³ cell (11-24: no cell added on four objects when the two words had
        # to meet in 3D). So the cells a view calls present are projected on its picture, each as a cell's footprint; a
        # cell counts a view when its place on that view's picture lies in that view's footprints. Added: two views or
        # more, no view's word empty, no ballot of any view (the checker's too) empty, inside every picture's outline
        pe = np.zeros((G,) * 3, bool)
        for v in views:
            for m, a in sorted({(m, a) for _, m, a in slate(REM) + slate(ADD)} | {(CHECKER[0], 'fused')}):
                b = ballot(m, a, v)
                if b is not None:
                    pe |= b[0]
        idx = np.argwhere(np.ones((G,) * 3, bool))
        mid = np.array([[G // 2] * 3, [G // 2 + 1, G // 2, G // 2], [G // 2, G // 2 + 1, G // 2], [G // 2, G // 2, G // 2 + 1]])
        shown = np.zeros(len(idx), int)
        for k, v in enumerate(views):
            c2w = views[v][0]
            uv = np.round(I.project_cells(idx, c2w, fov)).astype(int)
            o = I.project_cells(mid, c2w, fov)
            h = max(1, int(round(np.sort(np.linalg.norm(o[1:] - o[0], axis=1))[-2:].mean() / 2)))   # (half a cell's step)
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < S) & (uv[:, 1] >= 0) & (uv[:, 1] < S)
            mine = (A_[k] == 1).reshape(-1) & ok
            foot = np.zeros((S, S), bool)
            foot[uv[mine, 1], uv[mine, 0]] = True
            foot = ndimage.binary_dilation(foot, structure=np.ones((2 * h + 1, 2 * h + 1), bool))
            on = np.zeros(len(idx), bool)
            on[ok] = foot[uv[ok, 1], uv[ok, 0]]
            shown += on
        shown = shown.reshape((G,) * 3)
        add = ~occ & (A_ == 1).any(0) & (shown >= 2) & ~(A_ == -1).any(0) & ~pe & insil
        n_two = int((~occ & (A_ == 1).any(0) & (shown >= 2) & insil).sum())
    else:
        # (the 11-16 rule) a view says present, none says empty, inside every picture's outline
        add = ~occ & (A_ == 1).any(0) & ~(A_ == -1).any(0) & insil
    n_one = int((~occ & (A_ == 1).any(0) & insil).sum())
    # the touch: added cells touch the shape or come three or more together
    lab, n = ndimage.label(add, structure=np.ones((3, 3, 3)))
    near = ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3)))
    add = np.isin(lab, [i for i in range(1, n + 1) if (lab == i).sum() >= 3 or (near & (lab == i)).any()])
    return remove, add, dict(ballots_used=sorted({f'{m}/{a}' for (m, a, v), b in cache.items() if b is not None}),
                             add_candidates=n_one, add_two_views=n_two, add_rule='two views + veto' if ADD_TWO else 'one view (11-16)',
                             unknown_cells=int(((R_ != 0).any(0) & ~remove & occ).sum() + ((A_ != 0).any(0) & ~add & ~occ).sum()))


def consensus_evidence(V, F, views_dir, wdir, out):
    """The see-through patches' depth: per drawn view, the 'added' election's ballots and the checker's two runs fitted
    to the shape V, F; a pixel's depth where two different models agree (a model whose own ballots split by more than
    the tolerance abstains there), the ballot-count-weighted median → out/<view>_evidence.npz (depth, valid), which
    solidify.see_through_patches reads."""
    from image_to_3d.evidence import integrate as I
    from image_to_3d.repair import zoom_check as ZC
    S = I.S
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(views_dir, 'transforms.json')))
    fr = {f['file_path']: f for f in meta['frames']}
    fov = float(meta['camera_angle_x'])
    tol = I.EV_TOL * float((V.max(0) - V.min(0)).max())
    rec = {}
    by_model = {}
    for name, m, a in slate(ADD):
        by_model.setdefault(name, []).append((m, a))
    by_model['VGGT'] = [(CHECKER[0], t) for t in CHECKER[1]]
    for v in json.load(open(os.path.join(views_dir, 'views.json')))['real']:
        c2w = np.array(fr[v]['transform_matrix'])
        tri, dep, _ = ZC.render(V, F, c2w, fov, S)
        mv = tri >= 0
        al = np.asarray(Image.open(os.path.join(views_dir, v)).convert('RGBA'))[..., 3]
        pm = np.asarray(Image.fromarray(al).resize((S, S), Image.NEAREST)) > 127
        vals, wts = [], []
        for name, bl in by_model.items():
            ms = [x for x in (fitted(wdir, m, a, v, dep, mv & pm, tol, S) for m, a in bl) if x is not None]
            if not ms:
                continue
            Ms = np.stack(ms)
            with np.errstate(all='ignore'):
                med = np.nanmedian(Ms, 0)
                split = (np.nanmax(Ms, 0) - np.nanmin(Ms, 0)) > tol if len(ms) > 1 else np.zeros(med.shape, bool)
            vals.append(np.where(split, np.nan, med))
            wts.append(len(bl))
        if len(vals) < 2:
            continue
        Vs = np.stack(vals)
        Wt = np.array(wts, float)[:, None, None] * np.isfinite(Vs)
        order = np.argsort(np.where(np.isfinite(Vs), Vs, np.inf), 0)
        sv, sw = np.take_along_axis(Vs, order, 0), np.take_along_axis(Wt, order, 0)
        cw = np.cumsum(sw, 0)
        pick = (cw >= (cw[-1] / 2)[None]).argmax(0)
        cons = np.take_along_axis(sv, pick[None], 0)[0]
        with np.errstate(invalid='ignore'):
            agree = (np.abs(Vs - cons[None]) <= tol) & np.isfinite(Vs)
        valid = pm & (agree.sum(0) >= 2) & np.isfinite(cons)
        np.savez_compressed(os.path.join(out, v[:-4] + '_evidence.npz'), depth=np.where(valid, cons, np.nan).astype(np.float32),
                            valid=valid)
        rec[v] = round(float(valid.sum() / max(pm.sum(), 1)), 3)
    return rec


def main():
    """usage: python -m image_to_3d.evidence.ballot_roles consensus <shape .pt|.ply> <views dir> <witness dir> <out dir>"""
    import sys
    import torch
    import trimesh
    _, src, vdir, wdir, out = sys.argv[1:6]
    if src.endswith('.pt'):
        r = torch.load(src, weights_only=False)
        V, F = r['vertices'].float().numpy().astype(np.float64), r['faces'].numpy()
    else:
        m = trimesh.load(src, process=False)
        V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces)
    rec = consensus_evidence(V, F, vdir, wdir, out)
    json.dump(dict(valid_share=rec), open(os.path.join(out, 'consensus.json'), 'w'), indent=1)
    print(f'[ballot_roles] consensus depth: valid share per view {rec}', flush=True)


if __name__ == '__main__':
    main()
