"""The relation rule's parts applied at the integration's one decision (11-23 user). The structure stage (S-3a) reads a
part from each view's strong information and the parts' relations inside each view: how many (every view), where along
the length (the plan), how high (the side), how wide (the end views). Where an END view's height of that part alone
differs from the others (1:3 — an end view's height is its weak reading: it cannot tell where along the length the
part is, and a far part is drawn higher or lower), the first shape often holds the part twice: once where the strong
views put it, once where that end view drew it (the RC glider's tail, one plate in every view, generated twice). Here,
for such a part only:

  remove  the first shape's cells at the odd end view's height (from half-way between the two heights to as far past
          the odd one), inside the part's width and length and outside every other part's place, whose run of cells
          up and down ends inside that band — a plate copy, not a member standing through (a fin runs on below)
  add     the part's own place, when the first shape (once the copy is out) holds under half of its columns: the layers
          its height and thickness cross, in columns where the first shape has nothing at that height, on every
          view's object — each view but the odd one shows object pixels (≥ min_px) where the cell falls

Nothing else: a part whose odd view is the side (the strong one for height) is a record only, and no cell is kept from
the ballot here (11-22's 'keep' rules, evidence/placement.py, are gone with it). REL_APPLY=0: off.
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
    plates = [s for s in St if s.get('kind') in ('band', 'line')]
    out = np.zeros_like(remove)
    put = np.zeros_like(add)
    ii = {f: np.pad(v[3].astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1) for f, v in views.items()}
    for s in St:
        o = s.get('odd_view')
        if not s.get('relation') or o not in ENDS or o not in s.get('heights', {}):
            continue
        y, yo = float(s['y']), float(s['heights'][o])
        lo, hi = sorted([(y + yo) / 2, yo + (yo - y) / 2])
        others = np.zeros_like(occ)
        for t in plates:
            if t is not s:
                others |= _box(t, G, P, cell)
        x0, x1 = sorted([s['x0'], s['x1']])
        z0, z1 = sorted([s['z0'], s['z1']])
        m = occ & ~others & (P[..., 0] >= x0) & (P[..., 0] <= x1) & (P[..., 2] >= z0) & (P[..., 2] <= z1) & \
            (P[..., 1] >= lo) & (P[..., 1] <= hi)
        gone = []
        for (a, b, c) in np.argwhere(m):
            col = occ[a, :, c]
            b0 = b1 = b
            while b0 > 0 and col[b0 - 1]:
                b0 -= 1
            while b1 < G - 1 and col[b1 + 1]:
                b1 += 1
            if (b0 + 0.5) / G - 0.5 >= lo and (b1 + 0.5) / G - 0.5 <= hi:
                gone.append((a, b, c))
        gone = np.array(gone, int).reshape(-1, 3)
        out[tuple(gone.T)] = True
        # the part's own place: held per column of its width and length (a cell within one cell of its height range)
        own = _box(s, G, P, cell)
        foot = own.any(1)
        have = (occ & ~out & ~remove)
        ys = np.nonzero(own.any((0, 2)))[0]
        held_cols = have[:, max(ys.min() - 1, 0):ys.max() + 2, :].any(1) if len(ys) else np.zeros_like(foot)
        held = float(ndimage.binary_dilation(held_cols, structure=np.ones((3, 3), bool))[foot].mean()) if foot.any() else 1.0
        n_add = 0
        if held < 0.5 and foot.any():
            ci = np.argwhere(own & ~held_cols[:, None, :] & insil)
            ok = np.ones(len(ci), bool)
            for f, (c2w, _, _, _) in views.items():
                if f == FILES.get(o) or not len(ci):
                    continue
                uv = np.stack([I.project_cells(ci + c, c2w, fov) for c in CORNERS], 1)
                u0 = np.clip(np.floor(uv[..., 0].min(1)).astype(int), 0, S)
                u1 = np.clip(np.ceil(uv[..., 0].max(1)).astype(int), 0, S)
                v0 = np.clip(np.floor(uv[..., 1].min(1)).astype(int), 0, S)
                v1 = np.clip(np.ceil(uv[..., 1].max(1)).astype(int), 0, S)
                A = ii[f]
                ok &= (A[v1, u1] - A[v0, u1] - A[v1, u0] + A[v0, u0]) >= min_px
            put[tuple(ci[ok].T)] = True
            n_add = int(ok.sum())
        rec['parts'].append(dict(heights={k: round(float(v), 4) for k, v in s['heights'].items()}, odd_view=o, band=[round(lo, 4), round(hi, 4)],
                                 copy_cells=int(m.sum()), removed=int(len(gone)), held=round(held, 3), added=n_add))
    remove = remove | out
    add = (add | put) & ~(occ & ~remove)
    rec['removed'], rec['added'] = int(out.sum()), int(put.sum())
    return remove, add, rec
