"""The relation rule at the integration's one decision (11-23 user; 11-24 user: the part table is the skeleton, the
tools work from it). The structure stage reads each part from what every view reads strongly — how many, how high
(the side), where along the length (the plan, or the side), how wide (the end views), plates seen face-on — votes over
its heights 1:3, and writes the part table (structure.json 'part_table'): per part its readings, the vote, its place
and the tools to use on it. Here each part gets its tools, and no tool acts on its own:

  keep    the first shape's cells in the part's place (one cell around) that the ballot would remove stay, where every
          view reading the part shows object pixels (≥ min_px) in the cell's footprint
  copy    one end view alone read another height (the vote): the first shape's cells at that height (from half-way
          between the two to as far past it), inside the part's width and length, outside every other part's place
          and outside what is kept, whose run of cells up and down ends inside that band — a plate copy, not a member
          standing through
  fill    the same part, when the first shape (once the copy is out) holds under half of its columns: the layers its
          height and thickness cross, in columns where the first shape has nothing at that height, where every view
          but the odd one shows object pixels (≥ min_px)

REL_RULE=1: on (11-25 user: the relation rule a switch, off by default — one switch for the structure stage's
relation parts and this step: make_asset runs the structure stage of 11-20, structure/struct_stage_1120.py, when off).
"""
import json
import os

import numpy as np

APPLY = os.environ.get('REL_RULE', '0') == '1'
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
    sd = json.load(open(sj))
    St = sd.get('structures', [])
    P = ((np.argwhere(np.ones((G,) * 3, bool)) + 0.5) / G - 0.5).reshape((G,) * 3 + (3,))
    cell = 1.0 / G
    plates = [dict(t, **({'kind': t['kind']})) for t in St if t.get('kind') in ('band', 'line', 'fplate')]
    # the part table (a structure.json written before it: its relation parts as the table, keep only)
    table = sd.get('part_table')
    if table is None:
        table = [dict(id=f'P{k:02d}', kind=t['kind'], read_by=t.get('read_by') or list(t.get('heights', {})),
                      vote=dict(heights=t.get('heights', {}), odd=None), tools=['keep'],
                      place={q: t[q] for q in ('x0', 'x1', 'y', 'thick', 'z0', 'z1')})
                 for k, t in enumerate(St) if t.get('relation') and len(t.get('seen', [])) >= 2]
    parts = [dict(e['place'], kind=e['kind'], id=e['id'], tools=e['tools'], read_by=e['read_by'],
                  heights=e['vote']['heights'], odd=e['vote']['odd']) for e in table]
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
        if 'keep' not in s['tools']:
            continue
        own = ndimage.binary_dilation(_box(s, G, P, cell), structure=np.ones((3, 3, 3), bool))
        ci = np.argwhere(own & occ & remove)
        files = [FILES[k] for k in s['read_by'] if FILES.get(k) in views]
        if not files:
            continue                                     # (no picture that reads it is in the decision: nothing kept)
        ok = shown(ci, files)
        keep[tuple(ci[ok].T)] = True
    n_keep = int(keep.sum())
    remove = remove & ~keep
    out = np.zeros_like(remove)
    put = np.zeros_like(add)
    for s in parts:
        o = s['odd'] if s['odd'] in ENDS and s['odd'] in s['heights'] else None
        x0, x1 = sorted([s['x0'], s['x1']])
        z0, z1 = sorted([s['z0'], s['z1']])
        y = float(s['y'])
        band, n_copy, n_gone, held, n_add = None, 0, 0, None, 0
        if o and 'copy' in s['tools']:
            others = np.zeros_like(occ)
            for t in plates:
                if not (abs(t['y'] - s['y']) < 1e-6 and abs(t['z0'] - s['z0']) < 1e-6 and abs(t['x0'] - s['x0']) < 1e-6):
                    others |= _box(t, G, P, cell)
            yo = float(s['heights'][o])
            lo, hi = sorted([(y + yo) / 2, yo + (yo - y) / 2])
            band = [round(lo, 4), round(hi, 4)]
            m = occ & ~others & ~keep & (P[..., 0] >= x0) & (P[..., 0] <= x1) & (P[..., 2] >= z0) & (P[..., 2] <= z1) & \
                (P[..., 1] >= lo) & (P[..., 1] <= hi)
            n_copy = int(m.sum())
            for (a, b, c) in np.argwhere(m):
                col = occ[a, :, c]
                b0 = b1 = b
                while b0 > 0 and col[b0 - 1]:
                    b0 -= 1
                while b1 < G - 1 and col[b1 + 1]:
                    b1 += 1
                if (b0 + 0.5) / G - 0.5 >= lo and (b1 + 0.5) / G - 0.5 <= hi and not out[a, b, c]:
                    out[a, b, c] = True
                    n_gone += 1
        if o and 'fill' in s['tools']:
            own = _box(s, G, P, cell)
            foot = own.any(1)
            have = occ & ~out & ~remove
            ys = np.nonzero(own.any((0, 2)))[0]
            held_cols = have[:, max(ys.min() - 1, 0):ys.max() + 2, :].any(1) if len(ys) else np.zeros_like(foot)
            held = float(ndimage.binary_dilation(held_cols, structure=np.ones((3, 3), bool))[foot].mean()) if foot.any() else 1.0
            if held < 0.5 and foot.any():
                ci = np.argwhere(own & ~held_cols[:, None, :] & insil)
                ok = shown(ci, [f for f in views if f != FILES.get(o)])
                put[tuple(ci[ok].T)] = True
                n_add = int(ok.sum())
        rec['parts'].append(dict(id=s['id'], kind=s['kind'], tools=s['tools'], odd_view=o, copy_band=band, copy_cells=n_copy,
                                 removed=n_gone, held=None if held is None else round(held, 3), added=n_add))
    remove = remove | out
    add = (add | put) & ~(occ & ~remove)
    rec['kept_from_ballot'], rec['removed'], rec['added'] = n_keep, int(out.sum()), int(put.sum())
    return remove, add, rec
