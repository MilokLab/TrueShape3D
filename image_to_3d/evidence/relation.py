"""The relation rule's parts applied at the integration's one decision (11-23 user; 11-24 user: every part, every
view). The structure stage (S-3a) reads each part from each view's strong information and the parts' relations inside
each view: how many (every view), where along the length (the plan, or the side without one), how high (the side), how
wide (the end views); and the plates an elevation sees face-on (a rocket's fins), out from the body and their rows by
that view, across by the elevation at a right angle. A part read by two views or more is the drawings' own; here, for
every such part alike:

  keep    the first shape's cells in the part's place (one cell around) that the ballot would remove stay, where every
          view reading the part shows object pixels (≥ min_px) in the cell's footprint — the drawings place it there
          (a rocket's fin: two witnesses' depths seen through a clear bottle took a whole fin out, 11-24)
  copy    the band parts at one length are as many stacked plates as the views read there: thin horizontal layers
          of the first shape there beyond that count are copies — each part keeps the layer nearest its height (the
          side's), the others go (no heights matched across views: each view's camera looks from its own angle)
  fill    a band part the first shape holds under half of: its layers, where every view shows object pixels

REL_APPLY=0: off.
"""
import json
import os

import numpy as np

APPLY = os.environ.get('REL_APPLY', '1') == '1'
ENDS = ('front', 'rear')
FILES = {'front': 'view00_azim000.png', 'side': 'view01_azim090.png', 'rear': 'view02_azim180.png', 'top': 'view04_top.png'}
CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) - 0.5


def _box(s, G, P, pad_y):
    x0, x1 = sorted([s['x0'], s['x1']])
    z0, z1 = sorted([s['z0'], s['z1']])
    h = max(float(s.get('thick', 0)) / 2, pad_y)
    return (P[..., 0] >= x0) & (P[..., 0] <= x1) & (P[..., 2] >= z0) & (P[..., 2] <= z1) & \
        (P[..., 1] >= s['y'] - h) & (P[..., 1] <= s['y'] + h)


def apply(occ, remove, add, views, fov, struct_dir, min_px, insil):
    """views: {file: (c2w, dep, mv, pm)} at integrate.S; insil: (G, G, G) bool. → (remove, add, record)"""
    rec = dict(on=APPLY, parts=[])
    sj = os.path.join(struct_dir, 'structure.json') if struct_dir else ''
    if not APPLY or not sj or not os.path.exists(sj):
        rec['why'] = 'off' if not APPLY else 'no structures'
        return remove, add, rec
    from scipy import ndimage
    from image_to_3d.evidence import integrate as I
    G, S = occ.shape[0], I.S
    St = json.load(open(sj)).get('structures', [])
    P = ((np.argwhere(np.ones((G,) * 3, bool)) + 0.5) / G - 0.5).reshape((G,) * 3 + (3,))
    cell = 1.0 / G
    plates = [s for s in St if s.get('kind') in ('band', 'line', 'fplate')]
    parts = [s for s in St if s.get('relation') and len(s.get('seen', [])) >= 2]
    ii = {f: np.pad(v[3].astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1) for f, v in views.items()}

    def shown(ci, files):
        """each cell's footprint holds object pixels (≥ min_px) in every one of these views' pictures"""
        ok = np.ones(len(ci), bool)
        for f in files:
            if f not in views or not len(ci):
                continue
            uv = np.stack([I.project_cells(ci + c, views[f][0], fov) for c in CORNERS], 1)
            u0 = np.clip(np.floor(uv[..., 0].min(1)).astype(int), 0, S)
            u1 = np.clip(np.ceil(uv[..., 0].max(1)).astype(int), 0, S)
            v0 = np.clip(np.floor(uv[..., 1].min(1)).astype(int), 0, S)
            v1 = np.clip(np.ceil(uv[..., 1].max(1)).astype(int), 0, S)
            A = ii[f]
            ok &= (A[v1, u1] - A[v0, u1] - A[v1, u0] + A[v0, u0]) >= min_px
        return ok

    # keep
    keep = np.zeros_like(remove)
    for s in parts:
        own = ndimage.binary_dilation(_box(s, G, P, cell), structure=np.ones((3, 3, 3), bool))
        ci = np.argwhere(own & occ & remove)
        rb = s.get('read_by') or [k for k in s.get('heights', {})]
        files = [FILES[k] for k in rb if FILES.get(k) in views]
        if not files:
            continue                                     # (no picture that reads it is in the decision: nothing kept)
        ok = shown(ci, files)
        keep[tuple(ci[ok].T)] = True
    n_keep = int(keep.sum())
    remove = remove & ~keep
    out = np.zeros_like(remove)
    put = np.zeros_like(add)
    # copy (11-24 user: by count, not by heights matched across views) the band parts at one length are as many
    # stacked plates as the views read there; the first shape's thin horizontal layers there (runs of one or two
    # cells up and down, spread over 30 % or more of the parts' columns — a plate, not a body's wall) beyond that
    # count are copies: each part keeps the layer nearest its height (the side's), the others go, outside what is
    # kept and outside every other part's place
    bands_ = [t for t in parts if t.get('kind') == 'band']
    groups = {}
    for t in bands_:
        groups.setdefault((round(min(t['z0'], t['z1']), 3), round(max(t['z0'], t['z1']), 3)), []).append(t)
    xs_, zs_ = P[:, 0, :, 0], P[:, 0, :, 2]
    for (z0, z1), grp in groups.items():
        x0 = min(min(t['x0'], t['x1']) for t in grp)
        x1 = max(max(t['x0'], t['x1']) for t in grp)
        colm = (xs_ >= x0) & (xs_ <= x1) & (zs_ >= z0) & (zs_ <= z1)
        if colm.sum() < 3:
            continue
        thin = np.zeros_like(occ)
        for (a, c) in np.argwhere(colm):
            col = occ[a, :, c]
            b = 0
            while b < G:
                if col[b]:
                    e = b
                    while e + 1 < G and col[e + 1]:
                        e += 1
                    if e - b + 1 <= 2:
                        thin[a, b:e + 1, c] = True
                    b = e + 1
                else:
                    b += 1
        cnt = thin.transpose(0, 2, 1)[colm].sum(0)                # thin cells per height
        on = cnt >= max(3, 0.3 * int(colm.sum()))
        lab, n_ = ndimage.label(on)
        layers = [np.nonzero(lab == q)[0] for q in range(1, n_ + 1)]
        rec_g = dict(length=[z0, z1], parts=len(grp), layers=[[int(l.min()), int(l.max())] for l in layers], removed=0)
        if len(layers) > len(grp):
            mid = [float(l.mean()) for l in layers]
            kept_l = {int(np.argmin([abs(m - ((float(t['y']) + 0.5) * G - 0.5)) for m in mid])) for t in grp}
            others = np.zeros_like(occ)
            for t in plates:
                if t not in grp:
                    others |= _box(t, G, P, cell)
            for li, l in enumerate(layers):
                if li in kept_l:
                    continue
                sel = np.zeros_like(occ)
                sel[:, l.min():l.max() + 1, :] = True
                m = thin & sel & colm[:, None, :] & ~keep & ~others
                out |= m
                rec_g['removed'] += int(m.sum())
        rec.setdefault('copies', []).append(rec_g)
    # fill: a band part the first shape (once the copies are out) holds under half of: its layers, where every view
    # shows object pixels
    for t in parts:
        held, n_add = None, 0
        if t.get('kind') == 'band' and t.get('fill', True):
            own = _box(t, G, P, cell)
            foot = own.any(1)
            have = occ & ~out & ~remove
            ys = np.nonzero(own.any((0, 2)))[0]
            held_cols = have[:, max(ys.min() - 1, 0):ys.max() + 2, :].any(1) if len(ys) else np.zeros_like(foot)
            held = float(ndimage.binary_dilation(held_cols, structure=np.ones((3, 3), bool))[foot].mean()) if foot.any() else 1.0
            if held < 0.5 and foot.any():
                ci = np.argwhere(own & ~held_cols[:, None, :] & insil)
                ok = shown(ci, list(views))
                put[tuple(ci[ok].T)] = True
                n_add = int(ok.sum())
        rec['parts'].append(dict(kind=t.get('kind'), seen=t.get('seen'), y=round(float(t['y']), 4),
                                 heights={k: round(float(v), 4) for k, v in t.get('heights', {}).items()},
                                 held=None if held is None else round(held, 3), added=n_add))
    remove = remove | out
    add = (add | put) & ~(occ & ~remove)
    rec['kept_from_ballot'], rec['removed'], rec['added'] = n_keep, int(out.sum()), int(put.sum())
    return remove, add, rec
