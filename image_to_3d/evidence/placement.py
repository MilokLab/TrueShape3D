"""The structure stage's placement applied to the integration's decision (11-22 user: "the views' parts placed by each
view's strong axis — had that been applied, it would not happen"). Until now the structures were a check only
(integrate: 'lacking' recorded); the shape was decided by the generator's sampling and the depth witnesses' ballots
alone, which neither keep a part the drawings place (a hang glider's sail, one cell thick: two views' 'empty' took it
out and the regeneration opened it) nor know which picture a part follows (an RC glider's tail plate: the front picture
draws it high, the rear and both sides low — the first shape followed the front, the low one shrank).

Three rules, every one read in the pictures themselves (a 32³ cell's footprint at 512² is ≈ 15 px — an outline test of
its centre is not enough: 3–18 % of the first shapes' cells, wing tips among them, have a centre or a whole widened
footprint off one view's outline):
  keep     a cell the ballots would remove stays when it lies in a placed structure's place (one cell around), or
           when taking it out leaves the object's pixels of a view with no cell left in front of them (≥ EV_MIN_PX of its
           footprint) — something must stand on those rays, and nothing replaces it
  odd      a structure a 1:3 judgment placed (one end view's height against the other end's and the side's): the cells
           at the odd view's height (from half-way between the two heights to as far past the odd one), inside the
           structure's width and length and outside every other structure's place, whose footprint in the agreeing end
           view holds no object pixel at all, are removed — they follow the odd picture only
  lacking  a structure three views or more place (the side among them, not one end's only), of which the first shape
           holds under half: its cells are added where the footprint holds object pixels (≥ EV_MIN_PX) in every
           picture but the odd view's
EV_PLACE=0: off (the ballots alone, as before).
"""
import json
import os

import numpy as np
from scipy import ndimage

PLACE = os.environ.get('EV_PLACE', '1') == '1'
FILES = {'front': 'view00_azim000.png', 'side': 'view01_azim090.png', 'rear': 'view02_azim180.png', 'top': 'view04_top.png'}
CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) - 0.5


def footprints(idx, c2w, fov, S):
    """each cell's picture box (u0, u1, v0, v1) at S², from its eight corners"""
    from image_to_3d.evidence import integrate as I
    if not len(idx):
        z = np.zeros(0, int)
        return z, z, z, z
    uv = np.stack([I.project_cells(idx + c, c2w, fov) for c in CORNERS], 1)
    u0 = np.clip(np.floor(uv[..., 0].min(1)).astype(int), 0, S)
    u1 = np.clip(np.ceil(uv[..., 0].max(1)).astype(int), 0, S)
    v0 = np.clip(np.floor(uv[..., 1].min(1)).astype(int), 0, S)
    v1 = np.clip(np.ceil(uv[..., 1].max(1)).astype(int), 0, S)
    return u0, u1, v0, v1


def integral(m):
    return np.pad(m.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def box_sum(ii, fp):
    u0, u1, v0, v1 = fp
    return ii[v1, u1] - ii[v0, u1] - ii[v1, u0] + ii[v0, u0]


def coverage(idx, c2w, fov, S):
    """how many cells' footprints cover each pixel"""
    u0, u1, v0, v1 = footprints(idx, c2w, fov, S)
    d = np.zeros((S + 1, S + 1), np.int64)
    np.add.at(d, (v0, u0), 1)
    np.add.at(d, (v0, u1), -1)
    np.add.at(d, (v1, u0), -1)
    np.add.at(d, (v1, u1), 1)
    return d.cumsum(0).cumsum(1)[:S, :S]


def centres(G):
    return (np.argwhere(np.ones((G,) * 3, bool)) + 0.5) / G - 0.5


def apply(occ, remove, add, views, fov, struct_dir, min_px):
    """views: {file: (c2w, dep, mv, pm)} at integrate.S. → (remove, add, record)"""
    rec = dict(on=PLACE)
    sj, sf = os.path.join(struct_dir, 'structure.json'), os.path.join(struct_dir, 's_fuse.npz')
    if not PLACE or not (os.path.exists(sj) and os.path.exists(sf)):
        rec['why'] = 'off' if not PLACE else 'no structures'
        return remove, add, rec
    from image_to_3d.evidence import integrate as I
    G, S = occ.shape[0], I.S
    St = json.load(open(sj)).get('structures', [])
    z = np.load(sf)
    c32 = np.clip(z['cells64'].astype(int) // 2, 0, G - 1)
    reg = []
    for i in range(len(St)):
        m = np.zeros((G,) * 3, bool)
        cc = c32[z['part'] == i]
        if len(cc):
            m[tuple(cc.T)] = True
        reg.append(m)
    placed = np.any(reg, 0) if reg else np.zeros((G,) * 3, bool)
    near = ndimage.binary_dilation(placed, structure=np.ones((3, 3, 3), bool))
    ii_obj = {f: integral(v[3]) for f, v in views.items()}

    # keep (1): a placed structure's cells are not the ballots' to take
    rec['kept_placed'] = int((remove & near).sum())
    remove = remove & ~near
    # keep (2): no cell left in front of the object's pixels
    restored = np.zeros_like(remove)
    ri = np.argwhere(remove)
    if len(ri):
        left = np.argwhere((occ & ~remove) | add)
        for f, (c2w, _, _, pm) in views.items():
            cov = coverage(left, c2w, fov, S)
            bare = integral(pm & (cov == 0))
            n_ = box_sum(bare, footprints(ri, c2w, fov, S))
            restored[tuple(ri[n_ >= min_px].T)] = True
    rec['kept_uncovered'] = int(restored.sum())
    remove = remove & ~restored

    # odd: the cells that follow the odd end picture only
    P = centres(G).reshape((G,) * 3 + (3,))
    odd_out = np.zeros_like(remove)
    lack_in = np.zeros_like(add)
    rec['odd'], rec['lacking'] = [], []
    for i, s in enumerate(St):
        o = s.get('odd_view')
        if o in ('front', 'rear') and o in s.get('heights', {}):
            ag = 'rear' if o == 'front' else 'front'
            fa = FILES[ag]
            if fa not in views:
                continue
            y, yo = float(s['y']), float(s['heights'][o])
            lo, hi = sorted([(y + yo) / 2, yo + (yo - y) / 2])
            x0, x1 = sorted([s['x0'], s['x1']])
            z0, z1 = sorted([s['z0'], s['z1']])
            others = np.any([r for k, r in enumerate(reg) if k != i], 0) if len(reg) > 1 else np.zeros_like(placed)
            m = occ & ~reg[i] & ~others & (P[..., 0] >= x0) & (P[..., 0] <= x1) & (P[..., 1] >= lo) & (P[..., 1] <= hi) & \
                (P[..., 2] >= z0) & (P[..., 2] <= z1)
            ci = np.argwhere(m)
            c2w = views[fa][0]
            n_ = box_sum(ii_obj[fa], footprints(ci, c2w, fov, S)) if len(ci) else np.zeros(0)
            gone = ci[n_ == 0]
            odd_out[tuple(gone.T)] = True
            rec['odd'].append(dict(structure=i, odd_view=o, agreeing=ag, heights=[round(lo, 4), round(hi, 4)],
                                   candidates=int(len(ci)), removed=int(len(gone))))
        # lacking: a structure three views place, the first shape holds under half of
        if s.get('kind') in ('band', 'line', 'vplate') and not s.get('only') and 'side' in s.get('seen', []) \
                and len(set(s.get('seen', [])) | set(s.get('heights', {}))) >= 3 and reg[i].any():
            held = float(ndimage.binary_dilation(occ, structure=np.ones((3, 3, 3), bool))[reg[i]].mean())
            if held >= 0.5:
                continue
            ci = np.argwhere(reg[i] & ~occ)
            ok = np.ones(len(ci), bool)
            for f, (c2w, _, _, _) in views.items():
                if o and FILES.get(o) == f:
                    continue
                ok &= box_sum(ii_obj[f], footprints(ci, c2w, fov, S)) >= min_px
            lack_in[tuple(ci[ok].T)] = True
            rec['lacking'].append(dict(structure=i, held=round(held, 3), candidates=int(len(ci)), added=int(ok.sum()),
                                       odd_view_skipped=o))
    remove = remove | odd_out
    add = (add | lack_in) & ~occ
    rec['odd_removed'] = int(odd_out.sum())
    rec['lacking_added'] = int(lack_in.sum())
    return remove, add, rec
