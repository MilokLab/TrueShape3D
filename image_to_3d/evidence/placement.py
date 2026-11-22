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
           when taking it out leaves the object's pixels of a view with no cell left on their rays (≥ EV_MIN_PX pixels
           whose first-shape surface lies in it, the ray followed behind) — something must stand there, and nothing
           replaces it; or when its group of cells to remove has the shape's cells on both sides along two axes or
           more (inside a surface or a body: a hole — only a piece the shape touches from one side goes)
  odd      a structure a 1:3 judgment placed (one end view's height against the other end's and the side's): the cells
           at the odd view's height (from half-way between the two heights to as far past the odd one), inside the
           structure's width and length and outside every other structure's place, whose run of cells up and down ends
           inside that height band (a plate there — a member standing through it, a fin, reaches out of it), are
           removed — they follow the odd picture only (a pixel test could not tell: the agreeing end picture shows
           another part, at another depth, on the same pixels)
  lacking  a structure three views or more place (the side among them, not one end's only), of which the first shape
           holds under half (once the odd copies are out; per column of its width and length, a cell anywhere in its
           height range there — or in the next column — holds it): its cells in the columns with none are added where the footprint holds object pixels (≥ EV_MIN_PX) in every
           picture but the odd view's — only a structure whose length position is sure (under 70 % of the object's
           length, the side not the odd view of its 1:3)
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
    SJ = json.load(open(sj))
    St = SJ.get('structures', [])
    length = float((SJ.get('checks') or {}).get('length_side') or 0)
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
    # keep (2): no cell left on the object's pixels — per pixel of a view where the first shape's surface lies in a
    # cell to be removed and the picture shows the object, the ray is followed behind that surface through the
    # cells left; none on it → the pixel would be bare. A cell with EV_MIN_PX such pixels in a view stays (11-22 user,
    # the flying machine's wing: 7 cells of a one-cell membrane removed, the regeneration opened it. The first try
    # counted cover by each cell's projected box — the neighbours' boxes, wider than the cells, always covered)
    restored = np.zeros_like(remove)
    if remove.any():
        left = (occ & ~remove) | add
        far = 2.0                                  # units: behind the surface, further than the object reaches
        for f, (c2w, dep, mv, pm) in views.items():
            vy, vx = np.nonzero(mv & pm)
            if not len(vy):
                continue
            w = dep[vy, vx]
            c0 = I.cells(I.backproject(vx, vy, w, c2w, fov))
            on = remove[tuple(c0.T)]
            if not on.any():
                continue
            vy, vx, w, c0 = vy[on], vx[on], w[on], c0[on]
            bare = np.ones(len(vy), bool)
            for k in range(1, int(far * G * 2)):
                wk = w + k * 0.5 / G
                ck = I.cells(I.backproject(vx, vy, wk, c2w, fov))
                bare &= ~left[tuple(ck.T)]
                if not bare.any():
                    break
            n_ = np.zeros((G,) * 3, int)
            np.add.at(n_, tuple(c0[bare].T), 1)
            restored |= remove & (n_ >= min_px)
    rec['kept_uncovered'] = int(restored.sum())
    remove = remove & ~restored
    # keep (3): a hole, not a piece — a group of cells to remove (26-connected) whose remaining neighbours lie on both
    # sides of it along two axes or more sits inside a surface or a body: taking it out opens a hole (11-22 user, the
    # flying machine's wing: 7 cells of the lower of its two layers; the upper layer covered every ray, the
    # regeneration still opened the wing there). A group the shape touches from one side only — a piece standing out,
    # what the removal is for — goes
    holes = np.zeros_like(remove)
    lab, n = ndimage.label(remove, structure=np.ones((3, 3, 3), bool))
    left = occ & ~remove
    for q in range(1, n + 1):
        cq = lab == q
        nb = np.argwhere(ndimage.binary_dilation(cq, structure=np.ones((3, 3, 3), bool)) & left)
        if not len(nb):
            continue
        ci = np.argwhere(cq)
        lo_, hi_ = ci.min(0), ci.max(0)
        sides = int(sum(((nb[:, a] < lo_[a]).any() and (nb[:, a] > hi_[a]).any()) for a in range(3)))
        if sides >= 2:
            holes |= cq
    rec['kept_hole'] = int(holes.sum())
    remove = remove & ~holes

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
            # a plate, not a member standing through: the cell's run of occupied cells up and down ends inside the
            # odd height band (11-22, RC seed 885679784: the plate at the wing's height — the rear picture's pixels
            # there are the main wing's, a part at another depth, so a pixel test kept it; the fin's run reaches below)
            gone = []
            for (x_, y_, z_) in ci:
                col = occ[x_, :, z_]
                a_, b_ = y_, y_
                while a_ > 0 and col[a_ - 1]:
                    a_ -= 1
                while b_ < G - 1 and col[b_ + 1]:
                    b_ += 1
                if (a_ + 0.5) / G - 0.5 >= lo and (b_ + 0.5) / G - 0.5 <= hi:
                    gone.append((x_, y_, z_))
            gone = np.array(gone, int).reshape(-1, 3)
            odd_out[tuple(gone.T)] = True
            rec['odd'].append(dict(structure=i, odd_view=o, agreeing=ag, heights=[round(lo, 4), round(hi, 4)],
                                   candidates=int(len(ci)), removed=int(len(gone))))
        # lacking: a structure three views place, the first shape holds under half of
        # — only where its length position is sure (11-22 user, the biplane: the lower wing's place along the whole
        # length, from the side's long belly line, the side the odd view of its 1:3 — 157 cells added nose to tail):
        # not one running 70 % of the object's length or more, not one whose side reading is the odd one
        zlen = abs(float(s.get('z0', 0)) - float(s.get('z1', 0)))
        sure = s.get('odd_view') != 'side' and not (length > 0 and zlen >= 0.7 * length)
        if s.get('kind') in ('band', 'line', 'vplate') and not s.get('only') and 'side' in s.get('seen', []) \
                and len(set(s.get('seen', [])) | set(s.get('heights', {}))) >= 3 and reg[i].any() and sure:
            # held: after the odd copies are out, a cell beside it in width or length (not in height — a plate one cell
            # above the place is not the part at its place: the RC's counted 0.53)
            # — counted per column of its width and length: a column holds the part when the first shape has a cell
            # anywhere in the part's height range there (a wing one or two layers thick in a three-layer box is held)
            ys = np.nonzero(reg[i].any((0, 2)))[0]
            foot = reg[i].any(1)
            has = (occ & ~remove & ~odd_out)[:, ys.min():ys.max() + 1, :].any(1)
            held = float(ndimage.binary_dilation(has, structure=np.ones((3, 3), bool))[foot].mean())
            if held >= 0.5:
                continue
            ci = np.argwhere(reg[i] & ~(occ & ~odd_out) & ~has[:, None, :])
            if s.get('kind') in ('band', 'line'):
                # a plate: only the layers its height and thickness cross, not the box's margin around it
                cy = (ci[:, 1] + 0.5) / G - 0.5
                ci = ci[np.abs(cy - float(s['y'])) <= float(s.get('thick', 0)) / 2 + 0.5 / G]
            ok = np.ones(len(ci), bool)
            for f, (c2w, _, _, _) in views.items():
                if o and FILES.get(o) == f:
                    continue
                ok &= box_sum(ii_obj[f], footprints(ci, c2w, fov, S)) >= min_px
            lack_in[tuple(ci[ok].T)] = True
            rec['lacking'].append(dict(structure=i, held=round(held, 3), candidates=int(len(ci)), added=int(ok.sum()),
                                       odd_view_skipped=o))
    remove = remove | odd_out
    add = (add | lack_in) & ~(occ & ~remove)
    rec['odd_removed'] = int(odd_out.sum())
    rec['lacking_added'] = int(lack_in.sum())
    return remove, add, rec
