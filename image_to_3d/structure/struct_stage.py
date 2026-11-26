"""
Stage S — the structure first (user 10-14, DESIGN_structure_first.md). A drawn view is a projection that lost one
axis (front / rear: no length; side: no width; plan: no height). Taking each picture's positions as 3D positions —
outlines intersected, cameras turned until they overlap — made the drawings' honest differences (a front showing the
structures at the front, a rear those at the rear, a perspective) into contradictions that the cameras and then the
generated shape absorbed (a body generated in two slopes). Here the views' STRUCTURES are matched instead, each gets
its place on the shared 3D axes, and where one view disagrees with the others (1:3) that view is turned down in that
place only.

  S-1 elements per view (structure_map.py's readers + the side's ground contacts and verticals): front / rear —
      horizontal bands, wing lines, vertical plates and rods, ground contacts; side — bands, the belly line, thin
      straight members, ground contacts, vertical plates; plan — length and width
  S-2 the shared scale: every reading in the generator's units (a drawn view frames the unit cube at 91 % — prepare_views
      — so 1024 · 0.909 px per unit, the same for front, side and rear: their heights are equalised); what the views
      share is checked (front ↔ rear width and wheel track, side length ↔ plan proportion) and recorded
  S-3 correspondence and depth: a front / rear structure (x, y) takes its length position z from the side element at
      its height (the front-most for a front band, the rear-most for a rear one); ground contacts, all at one height,
      by width and the depth witnesses' order inside the front view (MoGe-2 and VGGT must agree; else the centre
      contact is the front-most) — a contact with no partner in the side is no contact (the shuttle rear's centre piece)
  S-4 differences, 1:3: a structure measured by three views (front, rear, side) at three heights — the view farthest
      from the other two, past ST_TOL units, is turned down in that structure's place (FUSE_PARTS weights); a front-only
      or rear-only structure is a structure difference, not a contradiction (nothing turned down)
  S-5 structure.json (structures in the generator frame, per-view readings, the checks, the object frame and body line
      for stage 3), s_fuse.npz (generate_mv.py FUSE_PARTS format: cells on 64³, part = structure, per view a weight),
      struct.png (the views with their elements, the structures from the front, the side and above, and oblique)

Runs after stage 0's drawing-only part (prelevel and the 1:3 quarter turns, CAM_FIT=0) and the depth witnesses.
(runtime/envs/main/bin/python)  usage: struct_stage.py <views_fit dir> <witness dir | -> <out dir>
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from image_to_3d.paths import label_font
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
from image_to_3d.structure import structure_map as SM  # noqa: E402

K = 1024 * 0.909                                     # px per generator unit at the object (prepare_views' framing)
ST_TOL = float(os.environ.get('ST_TOL', '0.02'))     # units: a view this far from the other two is the odd one
ST_LINK = float(os.environ.get('ST_LINK', '0.03'))   # units: a side element this close in height is the same structure
# its weight in that structure's place. 1.0 (10-21 user): the 1:3 judgment is still made and recorded (odd_view,
# turned_down) but no longer weighs the generation down — a car's body band (98 % of its cells) had the side view,
# the one view that shows the wheels, at 0.25 for a 2 % height difference. ST_DOWN=0.25: the old turn-down
ST_DOWN = float(os.environ.get('ST_DOWN', '1.0'))
# STRUCT_CAM=1 (10-25, docs/PLAN_1025.md §1): the end views read through their cameras (camera/rig.py — the generator's
# perspective rig, with CAM_PITCH's pitch) instead of the constant K: an end view's band is matched to the side element
# whose height, PROJECTED through that end camera at the element's length, lands on it, and its height and width are
# then taken on the plane at that length. K is the rig's scale at the origin only — a long object's ends differ by up to
# ≈ 19 %, and a pitched view moves a band by its length. 0: the orthographic reading as before
STRUCT_CAM = os.environ.get('STRUCT_CAM', '1') == '1'   # (on by default: user 10-26)
FILES = {'front': 'view00_azim000.png', 'side': 'view01_azim090.png', 'rear': 'view02_azim180.png', 'top': 'view04_top.png'}


def to_units(view, u=None, v=None):
    """Picture pixel → generator units: front u → +x, rear u → −x, side u → −z (nose left); v → +y."""
    out = {}
    if u is not None:
        s = (np.asarray(u, float) - 512) / K
        out[{'front': 'x', 'rear': 'x', 'side': 'z'}[view]] = s * (-1 if view in ('rear', 'side') else 1)
    if v is not None:
        out['y'] = (512 - np.asarray(v, float)) / K
    return out


def contacts_side(a):
    """The side's ground contacts: compact pieces in the lowest 20 % of the height once its long bands are out, that
    reach the ground (within 3 % of the height) — their length positions (px columns)."""
    ys, xs = np.nonzero(a)
    g, t = ys.max(), ys.min()
    H = g - t
    low = a.copy()
    for b in SM.bands_of(a, SM.SM_BAND):
        low[b['y0']:b['y1'] + 1] = False
    low[:int(g - SM.SM_LOW * H)] = False
    lab, n = ndimage.label(low)
    out = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < 0.0004 * a.sum():
            continue
        yy, xx = np.nonzero(m)
        if g - yy.max() <= 0.03 * H:
            out.append(dict(u=float(xx.mean()), v_bottom=int(yy.max()), u0=int(xx.min()), u1=int(xx.max())))
    return out


_DEPTH = {}


# (11-26 user) the ratio table: each view measured in its own extent — the drawings are drawn at their own scales, so
# a part's place in pixels or units never matches across views, its place as a share of the view's own extent does.
# Each view one scale (its drawing's proportions kept); the views sharing an axis (height: the elevations; across:
# the end views and the plan; length: the side and the plan) close a loop of scales — what does not close is the
# sheet's own disagreement. Pieces under RATIO_SPECK of the biggest are not the object's extent
RATIO_SPECK = float(os.environ.get('RATIO_SPECK', '0.005'))


def own_mask(m):
    """the view's object without its specks (pieces under RATIO_SPECK of the biggest)"""
    from image_to_3d.camera import rig
    return rig.own_mask(m, RATIO_SPECK)


def plan_axes(cam):
    """the plan picture's length direction (nose → tail) and its across direction (towards +x), from its camera"""
    from image_to_3d.camera import rig
    pr = lambda g: rig.project(cam, rig.gen_to_world(np.array([g])))[0][0]
    pn, pt = pr([0.0, 0.0, 0.5]), pr([0.0, 0.0, -0.5])
    ln = (pt - pn) / max(np.linalg.norm(pt - pn), 1e-9)
    wd = np.array([-ln[1], ln[0]])
    if (pr([0.5, 0.0, 0.0]) - pr([-0.5, 0.0, 0.0])) @ wd < 0:
        wd = -wd
    return pn, ln, wd


def view_frame(A, cams):
    """each view's own extent per axis (units: to_units' for the elevations, the plan's pixels along its axes) and the
    scale loop → (ext {view: {axis: (lo, hi)}}, loop record)"""
    ext, px = {}, {}
    for v in ('front', 'rear', 'side'):
        if v not in A:
            continue
        ys, xs = np.nonzero(own_mask(A[v]))
        if not len(ys):
            continue
        a = sorted(to_units(v, u=[xs.min(), xs.max()])['z' if v == 'side' else 'x'].tolist())
        h = sorted(to_units(v, v=[ys.max(), ys.min()])['y'].tolist())
        ext[v] = {'length' if v == 'side' else 'across': tuple(a), 'height': tuple(h)}
        px[v] = {'length' if v == 'side' else 'across': float(xs.max() - xs.min() + 1), 'height': float(ys.max() - ys.min() + 1)}
    if 'top' in A and cams is not None and FILES['top'] in cams:
        pn, ln, wd = plan_axes(cams[FILES['top']])
        ys, xs = np.nonzero(own_mask(A['top']))
        P = np.stack([xs, ys], 1).astype(float) - pn
        sl, sw = P @ ln, P @ wd
        ext['top'] = {'length': (float(sl.min()), float(sl.max())), 'across': (float(sw.min()), float(sw.max()))}
        px['top'] = {'length': float(np.ptp(sl) + 1), 'across': float(np.ptp(sw) + 1)}
    views = list(px)
    loop = dict(views=views, extent_px={v: {k: round(x, 1) for k, x in d.items()} for v, d in px.items()})
    if len(views) < 2:
        loop['abstained'] = 'one view'
        return ext, loop
    idx = {v: i for i, v in enumerate(views)}
    rows, rhs, pairs = [], [], []
    for a in ('height', 'across', 'length'):
        vs = [v for v in views if a in px[v]]
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                r = np.zeros(len(views))
                r[idx[vs[i]]], r[idx[vs[j]]] = 1.0, -1.0
                rows.append(r)
                rhs.append(np.log(px[vs[j]][a]) - np.log(px[vs[i]][a]))
                pairs.append((a, vs[i], vs[j]))
    if not pairs:
        loop['abstained'] = 'no shared axis'
        return ext, loop
    ref = 'front' if 'front' in idx else views[0]
    r = np.zeros(len(views))
    r[idx[ref]] = 10.0
    x = np.linalg.lstsq(np.array(rows + [r]), np.array(rhs + [0.0]), rcond=None)[0]
    sc = {v: float(np.exp(x[idx[v]])) for v in views}
    unit = sc[ref] * px[ref]['height' if 'height' in px[ref] else next(iter(px[ref]))]
    loop.update(reference=ref, scale={v: round(sc[v], 4) for v in views},
                scaled={v: {a: round(sc[v] * x_ / unit, 4) for a, x_ in px[v].items()} for v in views},
                pairs=[dict(axis=a, views=[v, w], ratio=round(sc[v] * px[v][a] / (sc[w] * px[w][a]), 4)) for a, v, w in pairs])
    loop['closes_within'] = round(float(max(abs(np.log(q['ratio'])) for q in loop['pairs'])), 4)
    return ext, loop


def ratio_table(S, ext, loop):
    """every part read by two views or more on one axis: its place (and size) as a share of each view's own extent —
    height from the ground, length from the nose, across from the −x end; the plan's readings come as shares already —
    and the spread between the views on that axis"""
    def share(v, a, x):
        lo, hi = ext[v][a]
        if hi - lo <= 1e-9:
            return None
        return (hi - x) / (hi - lo) if (v == 'side' and a == 'length') else (x - lo) / (hi - lo)

    out = []
    for i, s_ in enumerate(S):
        pic = s_.get('pic')
        if not pic:
            continue
        axes = {}
        for v, rd in pic.items():
            if v not in ext and v != 'top':
                continue
            for a, val in rd.items():
                if a.endswith('_share'):
                    a_ = a[:-6]
                    q = list(val) if isinstance(val, (list, tuple)) else [val]
                    axes.setdefault(a_, {})[v] = [round(float(x), 4) for x in q] if len(q) > 1 else round(float(q[0]), 4)
                    if a_ == 'across' and not isinstance(val, (list, tuple)):
                        axes[a_][v] = {'span': round(float(val), 4)}
                    continue
                if v == 'top' or a not in ext.get(v, {}):
                    continue
                q = sorted(val) if isinstance(val, (list, tuple)) else [val]
                r = [share(v, a, float(x)) for x in q]
                if any(x is None for x in r):
                    continue
                r = sorted(r)
                if a == 'across':
                    lo, hi = ext[v][a]
                    axes.setdefault(a, {})[v] = {'span': round(float((max(q) - min(q)) / (hi - lo)), 4), 'at': [round(x, 4) for x in r]}
                else:
                    axes.setdefault(a, {})[v] = round(r[0], 4) if len(r) == 1 else [round(x, 4) for x in r]
        cmp_ = {}
        for a, d in axes.items():
            if len(d) < 2:
                continue
            if a == 'across':
                sp = [x['span'] for x in d.values()]
                cmp_[a] = dict(span_spread=round(max(sp) - min(sp), 4))
            else:
                mid = [float(np.mean(x)) if isinstance(x, list) else float(x) for x in d.values()]
                cmp_[a] = dict(place_spread=round(max(mid) - min(mid), 4))
                sz = [x[1] - x[0] for x in d.values() if isinstance(x, list)]
                if len(sz) >= 2:
                    cmp_[a]['size_spread'] = round(max(sz) - min(sz), 4)
        if cmp_:
            out.append(dict(structure=f'S{i:02d}', kind=s_['kind'], shares=axes, spread=cmp_,
                            worst=round(max(v_ for c in cmp_.values() for v_ in c.values()), 4)))
    return dict(loop=loop, parts=out)


def depth_at(wdir, view, pts):
    """Median depth of each pixel set under MoGe-2 and VGGT (depth only; None where a witness is missing) — 10-26:
    VGGT in DA3 mono's place, taken out (the same depth as these two). Each map read once (11-24)."""
    res = {}
    for w in ('moge2', 'vggt'):
        if not wdir or wdir == '-':
            continue
        if w == 'vggt':
            p = os.path.join(wdir, 'single', FILES[view][:-4] + '_geo.npz')
        else:
            p = os.path.join(wdir, f'w_{w}', FILES[view][:-4] + '.npz')
        if p not in _DEPTH:
            _DEPTH[p] = (np.load(p)['pts'][0][..., 2] if w == 'vggt' else np.load(p)['depth']) if os.path.exists(p) else None
        d = _DEPTH[p]
        if d is None:
            continue
        sc = d.shape[0] / 1024
        res[w] = [float(np.nanmedian(d[np.clip((yy * sc).astype(int), 0, d.shape[0] - 1), np.clip((xx * sc).astype(int), 0, d.shape[1] - 1)]))
                  for yy, xx in pts]
    return res


def main():
    vdir, wdir, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    A = {k: np.asarray(Image.open(os.path.join(vdir, f)).convert('RGBA'))[..., 3] > 127 for k, f in FILES.items()
         if os.path.exists(os.path.join(vdir, f))}
    CAMS = None
    if STRUCT_CAM and os.path.exists(os.path.join(vdir, 'transforms.json')):
        from image_to_3d.camera import rig
        CAMS = rig.load(vdir)

    def end_app(view, h, zg):
        """The apparent height (K units, as to_units reads the picture) of the point (0, h, zg) in an end view."""
        if CAMS is None or FILES[view] not in CAMS:
            return h
        uv, _ = rig.project(CAMS[FILES[view]], rig.gen_to_world(np.array([0.0, h, zg])))
        return float((512 - uv[1]) / K)

    def end_true(view, y_app, zg, x_app=0.0):
        """An end view's reading (apparent height, width in K units) → (height, x) on the plane at length zg."""
        if CAMS is None or FILES[view] not in CAMS:
            return y_app, x_app
        u = 512 + K * x_app * (-1 if view == 'rear' else 1)
        g = rig.world_to_gen(rig.on_plane(CAMS[FILES[view]], u, 512 - K * y_app, 1, -zg))
        return float(g[1]), float(g[0])
    cf = json.load(open(os.path.join(vdir, 'camera_fit.json'))) if os.path.exists(os.path.join(vdir, 'camera_fit.json')) else {}
    turn = ((cf.get('plan_turn') or {}).get('chosen') or {}).get('톱뷰', 0.0)
    # the views it can work from (10-15, 1–4 view inputs): a structure is placed in 3D by an end view (front or rear:
    # width, height) and the side (its length position) — without the side, or with no end view, nothing can be laid on
    # the length axis, and the stage abstains (no structures: the generation runs without structure weights). A view
    # that is not drawn adds nothing; "seen from one end only" is said only when the other end view was drawn
    ends = [k for k in ('front', 'rear') if k in A]
    if 'side' not in A or not ends:
        why = f'drawn: {sorted(A)} — the side and an end view are needed to place structures; none placed'
        rec = dict(views=vdir, plan_turn=turn, checks={}, structures=[], notes=[why], frame=None, body_line=None, turned_down=[],
                   abstained=True)
        json.dump(rec, open(os.path.join(out, 'structure.json'), 'w'), indent=1, ensure_ascii=False)
        print(f'[struct] abstained ({why})', flush=True)
        return
    # S-1 elements (pixels) per view
    fr = SM.front_like(A['front'], False) if 'front' in A else None
    rr = SM.front_like(A['rear'], True) if 'rear' in A else None
    sd = SM.side_of(A['side'])
    E = fr if fr is not None else rr                 # the end view the contacts and the frame's height scale come from
    sc_side = contacts_side(A['side'])
    sv_side = SM.verticals_of(A['side'], SM.SM_VERT)
    rec = dict(views=vdir, plan_turn=turn, checks={}, structures=[], notes=[])
    EXT, LOOP = view_frame(A, CAMS)
    # S-2 shared scale: everything in units; checks of what the views share
    def band_units(view, b):
        px = b['px']
        xa = to_units(view, u=[px['x0'], px['x1']])['x']
        return dict(x0=float(min(xa)), x1=float(max(xa)), y=float(to_units(view, v=px['y'])['y']),
                    thick=float((px['y1'] - px['y0'] + 1) / K), kind=b['kind'])
    fb = [band_units('front', b) for b in fr['bands']] if fr is not None else []
    rb = [band_units('rear', b) for b in rr['bands']] if rr is not None else []
    ground = {k: float(to_units(k, v=v_['px']['ground'])['y']) for k, v_ in (('front', fr), ('rear', rr), ('side', sd)) if v_ is not None}
    side_els = []
    for e in sd['lines']:
        x0, y0, x1, y1 = e['px']
        za, ya = to_units('side', u=[x0, x1], v=[y0, y1]).values()
        side_els.append(dict(kind=e['kind'], z0=float(za[0]), z1=float(za[1]), y0=float(ya[0]), y1=float(ya[1])))   # z0 nose side
    ys_, xs_ = np.nonzero(A['side'])
    z_nose, z_tail = float(to_units('side', u=xs_.min())['z']), float(to_units('side', u=xs_.max())['z'])
    widths = {k: float((np.nonzero(A[k])[1].max() - np.nonzero(A[k])[1].min()) / K) for k in ends}
    width_f = widths[ends[0]]                       # (the front's; the rear's when no front is drawn)
    rec['checks'] = dict(ground_y=ground, width_front=round(widths['front'], 4) if 'front' in widths else None,
                         width_rear=round(widths['rear'], 4) if 'rear' in widths else None,
                         width_rear_over_front=round(widths['rear'] / widths['front'], 3) if len(widths) == 2 else None,
                         length_side=round(z_nose - z_tail, 4))
    if 'top' in A:
        tp = np.rot90(A['top'], k=int(round(turn / 90)) % 4)
        yy, xx = np.nonzero(tp)
        rec['checks']['plan_length_over_width'] = round(float((yy.max() - yy.min()) / max(xx.max() - xx.min(), 1)), 3)
        rec['checks']['side_length_over_front_width'] = round((z_nose - z_tail) / width_f, 3)

    # S-3 correspondence and depth
    def side_at(y, end):
        """The side element whose nose end (end='front') or tail end ('rear') stands at height y."""
        key = 'y0' if end == 'front' else 'y1'
        zk = 'z0' if end == 'front' else 'z1'
        c = [k for k, e in enumerate(side_els) if abs(end_app(end, e[key], e[zk]) - y) < ST_LINK]
        if not c:
            return None
        # the belly (the whole lower outline) last — a local element at that height first; among those the front-most
        # (rear-most) end, and of near ties the shorter (a head wing's own band, not the boom running past it)
        # a front structure's side element starts in the front half, a rear one's ends in the rear half (a biplane's tail
        # box plate and its head wing stand at about one height — the side tells them apart by where they are)
        zc = (z_nose + z_tail) / 2
        c = [k for k in c if (side_els[k]['z0'] > zc if end == 'front' else side_els[k]['z1'] < zc)]
        if not c:
            return None
        nb = [k for k in c if side_els[k]['kind'] != 'belly'] or c
        if end == 'front':
            top = max(side_els[k]['z0'] for k in nb)
            return min([k for k in nb if side_els[k]['z0'] >= top - 0.03], key=lambda k: side_els[k]['z0'] - side_els[k]['z1'])
        bot = min(side_els[k]['z1'] for k in nb)
        return min([k for k in nb if side_els[k]['z1'] <= bot + 0.03], key=lambda k: side_els[k]['z0'] - side_els[k]['z1'])
    def side_row(y, end):
        """The side outline's own length range at height y (units, z0 nose side ≥ z1): where the object IS at that
        height, as drawn — the run nearest the nose for a structure seen from the front only (end='front'), the one
        nearest the tail for the rear only ('rear'), first to last for one both ends draw ('both'). None when the side
        has nothing at that height. (10-18, generality: before, a structure no side element explained stood at an
        arbitrary 10 % of the length from its end, or along the whole length)"""
        # the rows within ST_LINK of that height together (the side_at tolerance: one end view's height and the side's
        # differ by a drawing's few pixels — one row alone caught a biplane's strut, not its tail)
        v0, v1 = int(round(512 - (y + ST_LINK) * K)), int(round(512 - (y - ST_LINK) * K))
        v0, v1 = max(v0, 0), min(v1, A['side'].shape[0] - 1)
        if v0 > v1:
            return None
        d = np.diff(np.concatenate([[0], A['side'][v0:v1 + 1].any(0).astype(int), [0]]))
        s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1
        if not len(s):
            return None
        u0, u1 = {'front': (s[0], e[0]), 'rear': (s[-1], e[-1]), 'both': (s[0], e[-1])}[end]   # nose left: small u = front
        za = to_units('side', u=[u0, u1])['z']
        return float(max(za)), float(min(za))

    used_r = set()
    S = []
    # S-3a the relation rule (11-23 user: "each view's strong information, and the parts' relations inside each view —
    # how many, where, how long and wide — no common axis, no value of one view matched against another's"). A
    # person reading an RC glider's sheet: the front shows one tail plate (where along the length it cannot tell), the
    # side one at the very back, low, nothing above, the rear one with its width, the plan one at the back with its
    # length and width — all one tail, drawn once. So:
    #   the plan's own parts along the length — its runs of rows wider than the body (a wing, a tail, a head wing), each
    #   at its place nose → tail as a share of the plan's own length, big (≥ 60 % of the plan's widest) or small
    #   each end view's horizontal plates — its bands and lines, one plate at one height (a wing's half drawn off the
    #   centre line belongs to the plate it overlaps), big or small by the same share of that view's widest plate
    #   one part: the plates of one size class in both end views, when the plan has one part of that class (all of them
    #   there: stacked plates, top to bottom in the same order in both — perspective keeps the order of plates at one
    #   length); with two or more parts of the class in the plan, a view's single plate of it is the part nearest its
    #   own end (the front sees the head wing in front of the tail box, the rear the tail box)
    #   its place: the length from the plan part (the plan's strong axis, by its share of the length — the side's length
    #   the same share), the height from the side's horizontal element(s) at that length (the side's strong axis;
    #   stacked parts by the same top-to-bottom order), the width from the end views (theirs)
    # The heights the end views read stay in the record: S-4's 1:3 then marks an end view whose height alone differs
    # (the RC tail seen high from the front, far away) — an end view's height is weak, the side's is strong.
    # (11-24 user: no view is a condition — 1, 2, 3 or 4 pictures) without a plan the parts along the length are the
    # side's own (side_parts: its horizontal elements, by their places and sizes in the side — the side's strong axes
    # are the length and the height); a plan, where drawn, gives them as above
    REL = os.environ.get('ST_REL', '1') == '1'
    used_f = set()
    rel_note = None
    plan_ok = 'top' in A and CAMS is not None and FILES['top'] in CAMS
    if REL:
        Hobj = E['H_px'] / K
        L_all = z_nose - z_tail

        def plan_parts():
            """the plan's parts along its length: (share f0, f1 nose → tail, width share of the widest, class)"""
            pn, ln, wd = plan_axes(CAMS[FILES['top']])
            yy, xx = np.nonzero(A['top'])
            P = np.stack([xx, yy], 1).astype(float)
            s, w = (P - pn) @ ln, (P - pn) @ wd
            n = 200
            b = np.clip(((s - s.min()) / max(np.ptp(s), 1e-9) * n).astype(int), 0, n - 1)
            lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
            np.minimum.at(lo, b, w)
            np.maximum.at(hi, b, w)
            width = np.where(np.isfinite(lo), hi - lo, 0.0)
            width = ndimage.median_filter(width, 3) / max(width.max(), 1e-9)
            body = float(np.percentile(width[width > 0], 20))
            on = width >= max(2.0 * body, 0.12)
            lab, k = ndimage.label(on)
            out = []
            for q in range(1, k + 1):
                r = np.nonzero(lab == q)[0]
                if len(r) < 2:
                    continue
                out.append(dict(f0=float(r.min() / n), f1=float((r.max() + 1) / n), w=float(width[r].max())))
            for p in out:
                p['cls'] = 'big' if p['w'] >= 0.6 * max(q['w'] for q in out) else 'small'
                p['z0'], p['z1'] = z_nose - p['f0'] * L_all, z_nose - p['f1'] * L_all
            return out

        def end_plates(bands, view):
            """an end view's horizontal plates (indices into its bands), each with its size class"""
            if not bands:
                return []
            order = sorted(range(len(bands)), key=lambda i: -(bands[i]['x1'] - bands[i]['x0']))
            out = []
            for i in order:
                b = bands[i]
                c_, sp_ = (b['x0'] + b['x1']) / 2, b['x1'] - b['x0']
                half = abs(c_) > 0.25 * sp_                     # a half drawn off the centre line (one wing's line)
                tol = (0.15 if half else 0.06) * Hobj
                m = next((p for p in out if abs(p['y'] - b['y']) < tol and (not half or (b['x0'] < p['x1'] and b['x1'] > p['x0']))), None)
                if m is None and half:
                    m = next((p for p in out if b['x0'] < p['x1'] and b['x1'] > p['x0']), None)
                if m is not None:
                    m['idx'].append(i)
                    m['x0'], m['x1'] = min(m['x0'], b['x0']), max(m['x1'], b['x1'])
                    m['thick'] = max(m['thick'], b['thick'])
                else:
                    out.append(dict(idx=[i], y=b['y'], x0=b['x0'], x1=b['x1'], thick=b['thick'], kind=b['kind']))
            for p in out:                                       # (symmetric: a plate's span from its farther end)
                h_ = max(abs(p['x0']), abs(p['x1']))
                p['span'] = 2 * h_
            top_ = max(p['span'] for p in out)
            for p in out:
                p['cls'] = 'big' if p['span'] >= 0.6 * top_ else 'small'
            return out

        side_len = {}

        def side_heights(z0, z1, n):
            """the side's horizontal elements at that length (top to bottom): the short ones first, the long ones
            (a body line running past) only when the short ones are fewer than the plates there"""
            seg = z0 - z1
            c = []
            for e in side_els:
                if e['kind'] == 'belly':
                    continue
                ov = min(e['z0'], z0) - max(e['z1'], z1)
                if ov >= 0.3 * min(seg, e['z0'] - e['z1']):
                    c.append(((e['z0'] - e['z1']) >= 0.7 * L_all, float((e['y0'] + e['y1']) / 2)))
                    if (e['z0'] - e['z1']) < 0.7 * L_all:
                        side_len[round(c[-1][1], 6)] = (float(e['z0']), float(e['z1']))   # (the ratio table)
            short = sorted([y for lg, y in c if not lg], reverse=True)
            if len(short) >= n:
                return short[:n] if n > 1 else short[:1]
            return sorted([y for _, y in c], reverse=True)[:n]

        def side_parts():
            """the side's parts along its length: its horizontal elements (not the belly, not a line running most of
            the length — the body's), those overlapping in length one part (plates stacked at one length); each
            (share f0, f1 nose → tail, size class by its length share of the longest part's)"""
            els = sorted([e for e in side_els if e['kind'] != 'belly' and (e['z0'] - e['z1']) < 0.7 * L_all],
                         key=lambda e: -e['z0'])
            out = []
            for e in els:
                p = next((p for p in out if min(p['z0'], e['z0']) - max(p['z1'], e['z1']) >= 0.3 * min(p['z0'] - p['z1'], e['z0'] - e['z1'])), None)
                if p is None:
                    out.append(dict(z0=float(e['z0']), z1=float(e['z1'])))
                else:
                    p['z0'], p['z1'] = max(p['z0'], float(e['z0'])), min(p['z1'], float(e['z1']))
            if not out:
                return out
            top_ = max(p['z0'] - p['z1'] for p in out)
            for p in out:
                p['f0'], p['f1'] = (z_nose - p['z0']) / L_all, (z_nose - p['z1']) / L_all
                p['w'] = (p['z0'] - p['z1']) / top_
                p['cls'] = 'big' if p['w'] >= 0.6 else 'small'
            return out

        def near_far(view, groups):
            """(11-24 user: which end a thing stands at is read in its own view) the order near → far of pixel sets
            [(yy, xx), …] in one view by its depth witnesses — where every witness there agrees; else None"""
            if len(groups) < 2:
                return list(range(len(groups))) if groups else None
            dep = depth_at(wdir, view, groups)
            orders = {tuple(np.argsort(v)) for v in dep.values() if all(np.isfinite(v))}
            return list(orders.pop()) if len(orders) == 1 else None

        def band_pixels(view, idx):
            F_ = fr if view == 'front' else rr
            yy_, xx_ = [], []
            for i in idx:
                b = F_['bands'][i]['px']
                ys_, xs_ = np.nonzero(A[view][b['y0']:b['y1'] + 1, b['x0']:b['x1'] + 1])
                yy_.append(ys_ + b['y0'])
                xx_.append(xs_ + b['x0'])
            return np.concatenate(yy_), np.concatenate(xx_)

        segs = plan_parts() if plan_ok else side_parts()
        src = 'plan' if plan_ok else 'side'
        PF = end_plates(fb, 'front') if fr is not None else []
        PR = end_plates(rb, 'rear') if rr is not None else []
        made = []

        def part(sg, f, r, ys):
            meas = {}
            if f is not None:
                meas['front'] = float(f['y'])
            if r is not None:
                meas['rear'] = float(r['y'])
            if ys is not None:
                meas['side'] = ys
            xs_ = [abs(v) for p in (f, r) if p is not None for v in (p['x0'], p['x1'])]
            # (11-24 user: the views are not exact projections — an end view's height is its camera's and its
            # perspective's, never matched against the side's) the height is the side's; the end views' are a record
            y_ = float(ys) if ys is not None else float(np.median(list(meas.values())))
            pic = {}                                    # (11-26 user: each view's own reading, for the ratio table)
            for v_, q_ in (('front', f), ('rear', r)):
                if q_ is not None:
                    pic[v_] = dict(height=float(q_['y']), across=[float(q_['x0']), float(q_['x1'])])
            if ys is not None:
                pic['side'] = dict(height=float(ys))
                if round(float(ys), 6) in side_len:
                    pic['side']['length'] = list(side_len[round(float(ys), 6)])
            if src == 'plan':
                pic['top'] = dict(length_share=[float(sg['f0']), float(sg['f1'])], across_share=float(sg['w']))
            else:
                pic.setdefault('side', {})['length'] = [float(sg['z0']), float(sg['z1'])]
            S.append(dict(kind='band', seen=sorted(set((['top'] if src == 'plan' else []) + list(meas))), x0=-max(xs_), x1=max(xs_), y=y_,
                          thick=max(p['thick'] for p in (f, r) if p is not None), z0=sg['z0'], z1=sg['z1'], heights=meas,
                          depth_from=f'relation: length from the {src} part, height from the side', relation=True,
                          front_band=f['idx'] if f else None, rear_band=r['idx'] if r else None,
                          length_part=[src, round(sg['f0'], 3), round(sg['f1'], 3)], pic=pic,
                          **({'only': 'front'} if r is None and rr is not None else {'only': 'rear'} if f is None and fr is not None else {})))
            if f is not None:
                used_f.update(f['idx'])
            if r is not None:
                used_r.update(r['idx'])
            made.append(len(S) - 1)

        for cls in ('big', 'small'):
            sg = sorted([s_ for s_ in segs if s_['cls'] == cls], key=lambda s_: s_['f0'])
            pf = sorted([p for p in PF if p['cls'] == cls], key=lambda p: -p['y'])
            pr = sorted([p for p in PR if p['cls'] == cls], key=lambda p: -p['y'])
            if len(sg) == 1 and (pf or pr):
                n_ = max(len(pf), len(pr))
                if pf and pr and len(pf) != len(pr):
                    continue                                    # (the counts disagree: the old reading stays)
                hs = side_heights(sg[0]['z0'], sg[0]['z1'], n_)
                for k in range(n_):
                    part(sg[0], pf[k] if pf else None, pr[k] if pr else None, hs[k] if k < len(hs) else None)
            elif len(sg) >= 2:
                # (11-24 user) several parts of this class along the length: an end view's plates of the class, near →
                # far in that view (its depth witnesses), are the parts from that view's own end inward — the front
                # sees the nose end nearest, the rear the tail end. Witnesses disagreeing: a single plate stands at the
                # view's own end, several are left unpaired
                pair_ = {}
                for view, plates, own in (('front', pf, list(range(len(sg)))), ('rear', pr, list(range(len(sg) - 1, -1, -1)))):
                    if not plates:
                        continue
                    order = near_far(view, [band_pixels(view, p['idx']) for p in plates])
                    if order is None:
                        order = [0] if len(plates) == 1 else []
                    for rank, k_ in enumerate(order[:len(sg)]):
                        pair_.setdefault(own[rank], {})[view] = plates[k_]
                for k_, fr_ in sorted(pair_.items()):
                    part(sg[k_], fr_.get('front'), fr_.get('rear'), (side_heights(sg[k_]['z0'], sg[k_]['z1'], 1) or [None])[0])
        # (11-24 user: every part the views read is used, not the horizontal plates only) plates an elevation sees
        # face-on — a rocket's fins, a rudder seen flat: runs of rows where the outline stands out on one side of the
        # body by more than half again the body's usual half-width (the median over its rows), over 3 % of its height
        # or more. The view that sees it flat reads its extent out from the body and its rows; the elevation at a
        # right angle reads where it can be across (its own outline's run at those rows — the plate's thickness is not
        # read, so its place is kept from the ballot where the reading view shows it, never filled). Both end views
        # seeing a plate on the same side at overlapping rows: one part
        def face_plates(view):
            m_ = A[view]
            ys_, xs_ = np.nonzero(m_)
            rows = np.arange(ys_.min(), ys_.max() + 1)
            L_ = np.full(len(rows), np.nan)
            R_ = np.full(len(rows), np.nan)
            for i_, r_ in enumerate(rows):
                c_ = np.nonzero(m_[r_])[0]
                if len(c_):
                    L_[i_], R_[i_] = c_.min(), c_.max()
            cc_ = float(np.nanmedian((L_ + R_) / 2))
            med = float(np.nanmedian(np.fmax(cc_ - L_, R_ - cc_)))
            out = []
            for sgn, h_ in ((-1, cc_ - L_), (1, R_ - cc_)):
                lab, n_ = ndimage.label(np.nan_to_num(h_, nan=0.0) > 1.5 * med)
                for q in range(1, n_ + 1):
                    r = np.nonzero(lab == q)[0]
                    if len(r) < 0.03 * len(rows):
                        continue
                    out.append(dict(v0=int(rows[r.min()]), v1=int(rows[r.max()]), root=cc_ + sgn * med, tip=cc_ + sgn * float(np.nanmax(h_[r]))))
            return out

        def run_at(view, v0, v1, key):
            """an elevation's own outline across at rows v0…v1: (min, max) in units, or None"""
            c_ = np.nonzero(A[view][max(v0, 0):v1 + 1].any(0))[0]
            if not len(c_):
                return None
            a_ = to_units(view, u=[c_.min(), c_.max()])[key]
            return float(min(a_)), float(max(a_))

        FPs = []
        for view in [k for k in ('front', 'rear') if k in A]:
            for p in face_plates(view):
                xa = to_units(view, u=[p['root'], p['tip']])['x']
                ya = to_units(view, v=[p['v1'], p['v0']])['y']
                q = dict(x0=float(min(xa)), x1=float(max(xa)), y0=float(ya[0]), y1=float(ya[1]), v0=p['v0'], v1=p['v1'], read_by=[view], across='side')
                q['raw'] = {view: dict(x0=q['x0'], x1=q['x1'], y0=q['y0'], y1=q['y1'])}     # (its own reading: the ratio table)
                m_ = next((e for e in FPs if e['across'] == 'side' and view not in e['read_by'] and np.sign(e['x0'] + e['x1']) == np.sign(q['x0'] + q['x1'])
                           and min(e['y1'], q['y1']) - max(e['y0'], q['y0']) >= 0.5 * min(e['y1'] - e['y0'], q['y1'] - q['y0'])), None)
                if m_ is None:
                    FPs.append(q)
                else:
                    m_['read_by'].append(view)
                    m_['raw'][view] = q['raw'][view]
                    m_['x0'], m_['x1'] = min(m_['x0'], q['x0']), max(m_['x1'], q['x1'])
                    m_['y0'], m_['y1'] = min(m_['y0'], q['y0']), max(m_['y1'], q['y1'])
                    m_['v0'], m_['v1'] = min(m_['v0'], q['v0']), max(m_['v1'], q['v1'])
        for p in face_plates('side'):
            za = to_units('side', u=[p['root'], p['tip']])['z']
            ya = to_units('side', v=[p['v1'], p['v0']])['y']
            FPs.append(dict(z0=float(max(za)), z1=float(min(za)), y0=float(ya[0]), y1=float(ya[1]), v0=p['v0'], v1=p['v1'], read_by=['side'],
                            across=ends[0], raw={'side': dict(z0=float(max(za)), z1=float(min(za)), y0=float(ya[0]), y1=float(ya[1]))}))
        for e in FPs:
            if e['across'] == 'side':
                zr = run_at('side', e['v0'], e['v1'], 'z')
                if zr is None:
                    continue
                e['z0'], e['z1'] = zr[1], zr[0]
            else:
                xr = run_at(e['across'], e['v0'], e['v1'], 'x')
                if xr is None:
                    continue
                e['x0'], e['x1'] = xr
            pic = {}
            for v_ in e['read_by']:
                r_ = e['raw'][v_]
                pic[v_] = (dict(height=[r_['y0'], r_['y1']], across=[r_['x0'], r_['x1']]) if v_ in ('front', 'rear') else
                           dict(height=[r_['y0'], r_['y1']], length=[r_['z0'], r_['z1']]))
            pic.setdefault(e['across'], {}).update({'length': [e['z0'], e['z1']]} if e['across'] == 'side' else {'across': [e['x0'], e['x1']]})
            S.append(dict(kind='fplate', seen=sorted(set(e['read_by'] + [e['across']])), read_by=e['read_by'], x0=e['x0'], x1=e['x1'], pic=pic,
                          y=(e['y0'] + e['y1']) / 2, thick=e['y1'] - e['y0'], z0=e['z0'], z1=e['z1'], heights={}, relation=True, fill=False,
                          depth_from=f'relation: a plate {"/".join(e["read_by"])} sees face-on, across by the {e["across"]}\'s outline'))
            made.append(len(S) - 1)
        rel_note = dict(length_parts_from=src, length_parts=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in s_.items()} for s_ in segs],
                        front_plates=[dict(y=round(p['y'], 4), span=round(p['span'], 4), cls=p['cls'], bands=p['idx']) for p in PF],
                        rear_plates=[dict(y=round(p['y'], 4), span=round(p['span'], 4), cls=p['cls'], bands=p['idx']) for p in PR],
                        parts=made)
    rec['relation'] = rel_note if rel_note is not None else dict(abstained='ST_REL=0')
    for i, b in enumerate(fb):
        if i in used_f:
            continue
        kf = side_at(b['y'], 'front')
        # its rear partner: a rear band of the same kind and span (±20 %) at about the same height, linked to the same
        # side element or to none / to one running the whole length (structure_map's rule)
        best = None
        for j, c in enumerate(rb):
            if j in used_r or c['kind'] != b['kind']:
                continue
            kr = side_at(c['y'], 'rear')
            span_ok = abs((b['x1'] - b['x0']) - (c['x1'] - c['x0'])) / max(b['x1'] - b['x0'], c['x1'] - c['x0']) < 0.2
            longk = lambda k: k is None or (side_els[k]['z0'] - side_els[k]['z1']) >= 0.7 * (z_nose - z_tail)
            same = kf is not None and kr == kf
            if span_ok and abs(c['y'] - b['y']) < 0.1 and (same or ((kf is None or kr is None) and longk(kf) and longk(kr))):
                d = abs(c['y'] - b['y'])
                if best is None or d < best[0]:
                    best = (d, j, kr)
        if best:
            used_r.add(best[1])
            c, kr = rb[best[1]], best[2]
            el = side_els[kf] if kf is not None else (side_els[kr] if kr is not None else None)
            yb = float((b['y'] + c['y']) / 2)
            sr = None if el else side_row((end_true('front', b['y'], z_nose)[0] + end_true('rear', c['y'], z_tail)[0]) / 2, 'both')
            z0, z1 = (el['z0'], el['z1']) if el else (sr or (z_nose, z_tail))
            meas = {'front': b['y'], 'rear': c['y']}
            if el is not None:
                meas['side'] = float((el['y0'] + el['y1']) / 2)
            pic = dict(front=dict(height=float(b['y']), across=[float(b['x0']), float(b['x1'])]),
                       rear=dict(height=float(c['y']), across=[float(c['x0']), float(c['x1'])]))
            if el is not None:
                pic['side'] = dict(height=float((el['y0'] + el['y1']) / 2), length=[float(el['z0']), float(el['z1'])])
            S.append(dict(kind=b['kind'], seen=['front', 'rear'] + (['side'] if el or sr else []), x0=min(b['x0'], c['x0']), x1=max(b['x1'], c['x1']), pic=pic,
                          y=float(np.median(list(meas.values()))), thick=max(b['thick'], c['thick']), z0=z0, z1=z1, heights=meas,
                          depth_from='side element' if el else ('side outline at its height (no side element)' if sr else 'whole length (no side element)'),
                          front_band=i, rear_band=best[1]))
        else:
            el = side_els[kf] if kf is not None else None
            sr = None if el else side_row(end_true('front', b['y'], z_nose)[0], 'front')
            z0, z1 = (el['z0'], el['z1']) if el else (sr or (z_nose, z_nose - 0.1 * (z_nose - z_tail)))
            pic = dict(front=dict(height=float(b['y']), across=[float(b['x0']), float(b['x1'])]))
            if el is not None:
                pic['side'] = dict(height=float((el['y0'] + el['y1']) / 2), length=[float(el['z0']), float(el['z1'])])
            S.append(dict(kind=b['kind'], seen=['front'] + (['side'] if el or sr else []), x0=b['x0'], x1=b['x1'], y=b['y'], thick=b['thick'], pic=pic,
                          z0=z0, z1=z1, heights={'front': b['y'], **({'side': float((el['y0'] + el['y1']) / 2)} if el else {})},
                          depth_from='side element' if el else ('side outline at its height (no side element)' if sr else 'front end (no side element)'),
                          front_band=i, only='front' if rr is not None else None))
    for j, c in enumerate(rb):
        if j in used_r:
            continue
        kr = side_at(c['y'], 'rear')
        el = side_els[kr] if kr is not None else None
        sr = None if el else side_row(end_true('rear', c['y'], z_tail)[0], 'rear')
        z0, z1 = (el['z0'], el['z1']) if el else (sr or (z_tail + 0.1 * (z_nose - z_tail), z_tail))
        pic = dict(rear=dict(height=float(c['y']), across=[float(c['x0']), float(c['x1'])]))
        if el is not None:
            pic['side'] = dict(height=float((el['y0'] + el['y1']) / 2), length=[float(el['z0']), float(el['z1'])])
        S.append(dict(kind=c['kind'], seen=['rear'] + (['side'] if el or sr else []), x0=c['x0'], x1=c['x1'], y=c['y'], thick=c['thick'], pic=pic,
                      z0=z0, z1=z1, heights={'rear': c['y'], **({'side': float((el['y0'] + el['y1']) / 2)} if el else {})},
                      depth_from='side element' if el else ('side outline at its height (no side element)' if sr else 'rear end (no side element)'),
                      rear_band=j, only='rear' if fr is not None else None))
    # (11-24 user: one judgment of the plan's orientation) the plan's turn is the cameras' (cameras.plan_orient: the
    # side's height along its length against the plan's width, the person's choice where unsure) — read above as
    # 'turn'; this stage no longer judges it again
    # a structure seen from one end only, linked to a side element that runs most of the length (the belly): it
    # stands at that end, not along the whole element — clipped to the end quarter
    L_ = z_nose - z_tail
    for s_ in S:
        if s_.get('only') and (s_['z0'] - s_['z1']) > 0.5 * L_:
            if s_['only'] == 'front':
                s_['z1'] = s_['z0'] - 0.25 * L_
            else:
                s_['z0'] = s_['z1'] + 0.25 * L_
            s_['depth_from'] += ' (clipped to its end quarter)'
    # ground contacts: front groups (centre / mirrored pairs) ↔ side contacts by the witnesses' depth order
    def groups(view, wheels, cx_px):
        pts = []
        for w in wheels:
            if w['h_bottom'] > 0.1:                         # a low piece that stops short of the ground is no contact
                continue
            pts.append(w)
        gr = []
        for w in pts:
            x = w['w'] * (1 if view == 'front' else 1)       # (structure_map: + = picture right for front, mirrored for rear)
            g_ = next((g for g in gr if abs(abs(g['x']) - abs(x)) < 0.04 and abs(x) > 0.03 and abs(g['x']) > 0.03), None)
            if g_:
                g_['members'].append(x)
            else:
                gr.append(dict(x=x, members=[x]))
        return gr
    Hf = E['H_px'] / K
    # (contacts are read from the front with the rear as a check; no front drawn: none placed)
    fg = groups('front', fr['wheels'], fr['px']['cx']) if fr is not None else []
    rg = groups('rear', rr['wheels'], rr['px']['cx']) if rr is not None else []
    if fr is None:
        rec['notes'].append('no front view: ground contacts not placed')
    # pixel sets of each front group (for the witnesses): the low pieces nearest each member
    def pix_of(xn):
        u = fr['px']['cx'] + xn * fr['H_px']
        yy, xx = np.nonzero(A['front'][int(fr['px']['ground'] - 0.1 * fr['H_px']):fr['px']['ground'] + 1])
        yy = yy + int(fr['px']['ground'] - 0.1 * fr['H_px'])
        m = np.abs(xx - u) < 0.04 * fr['H_px']
        return yy[m], xx[m]
    dep = depth_at(wdir, 'front', [pix_of(g['members'][0]) for g in fg]) if fg else {}
    sc_z = sorted([float(to_units('side', u=c['u'])['z']) for c in sc_side], reverse=True)     # nose first
    order, how = None, None
    if fg and len(dep) == 2 and len(set(map(tuple, [np.argsort(v) for v in dep.values()]))) == 1:
        order = list(np.argsort(list(dep.values())[0]))            # nearest first = nose first
        how = 'witnesses (MoGe-2, VGGT agree)'
    elif fg:
        order = sorted(range(len(fg)), key=lambda i: abs(fg[i]['x']))   # the centre contact first
        how = 'centre first (witnesses missing or disagreeing)' + (f': {dep}' if dep else '')
    contacts = []
    for rank, gi in enumerate(order or []):
        if rank >= len(sc_z):
            rec['notes'].append(f'front contact group {fg[gi]["members"]} has no partner in the side — not a contact')
            continue
        g_ = fg[gi]
        in_rear = any(abs(abs(r['x']) - abs(g_['x'])) < 0.06 and (abs(g_['x']) > 0.03) == (abs(r['x']) > 0.03) for r in rg)
        contacts.append(dict(kind='contact', members_x=[round(m * Hf, 4) for m in g_['members']], z=sc_z[rank], y=ground['front'],
                             seen=['front', 'side'] + (['rear'] if in_rear else []), depth_from=how))
    for r in rg:
        if not any(abs(abs(r['x']) - abs(m / Hf)) < 0.06 for c in contacts for m in c['members_x']):
            rec['notes'].append(f'rear low piece at w {round(r["x"], 3)} matches no front / side contact — not a contact')
    for c in contacts:
        c['x0'], c['x1'] = min(c['members_x']) - 0.02, max(c['members_x']) + 0.02
        c['z0'], c['z1'] = c['z'] + 0.03, c['z'] - 0.03
        c['thick'] = 0.06
        c['heights'] = {'front': c['y']}
    S += contacts
    # vertical plates: rear / front plates ↔ the side's verticals by height range
    sv = []
    for v_ in sv_side:
        za = float(to_units('side', u=v_['x'])['z'])
        ya = to_units('side', v=[v_['y1'], v_['y0']])['y']
        sv.append(dict(z=za, y0=float(ya[0]), y1=float(ya[1]), kind=v_['kind']))
    # (11-24 user: which end is read in the view itself, no heights matched across views) an end view's vertical plates
    # in groups (a mirror pair at one length is one group), near → far by that view's depth witnesses, are the side's
    # vertical plates in groups along the length from that view's own end: the length and the height the side's, the
    # place across the end view's. Witnesses disagreeing: one group stands at the view's own end, more are left
    sgrp = []
    for s_ in sorted([s_ for s_ in sv if s_['kind'] == 'plate'], key=lambda s_: -s_['z']):
        if sgrp and abs(sgrp[-1][-1]['z'] - s_['z']) < 0.03:
            sgrp[-1].append(s_)
        else:
            sgrp.append([s_])
    for view, F_ in (('front', fr), ('rear', rr)):
        if F_ is None:
            continue
        vs = [v_ for v_ in F_['verticals'] if v_['kind'] == 'plate' and abs(v_['w']) >= 0.03]
        groups = []
        for v_ in sorted(vs, key=lambda v_: abs(v_['w'])):
            if groups and abs(abs(groups[-1][-1]['w']) - abs(v_['w'])) < 0.03 and np.sign(groups[-1][-1]['w']) != np.sign(v_['w']):
                groups[-1].append(v_)
            else:
                groups.append([v_])
        if not groups:
            continue
        pix = [(np.concatenate([np.arange(v_['px']['y0'], v_['px']['y1'] + 1)] * 3),
                np.concatenate([np.full(v_['px']['y1'] - v_['px']['y0'] + 1, int(v_['px']['x']) + d) for d in (-1, 0, 1)])) for v_ in [g[0] for g in groups]]
        order = near_far(view, pix) if len(groups) > 1 else [0]
        if order is None:
            order = []
        sides = sgrp if view == 'front' else sgrp[::-1]
        for rank, gi in enumerate(order):
            sg_ = sides[rank] if rank < len(sides) else None
            for v_ in groups[gi]:
                x = float(to_units(view, u=v_['px']['x'])['x'])
                ya = to_units(view, v=[v_['px']['y1'], v_['px']['y0']])['y']
                if sg_:
                    zc = float(np.mean([s_['z'] for s_ in sg_]))
                    ylo, yhi = min(s_['y0'] for s_ in sg_), max(s_['y1'] for s_ in sg_)
                else:
                    zc, ylo, yhi = (z_nose if view == 'front' else z_tail), float(ya[0]), float(ya[1])
                if any(s_['kind'] == 'vplate' and abs(s_['x0'] - x) < 0.04 and abs(s_['z0'] - (zc + 0.04)) < 0.05 for s_ in S):
                    continue
                pic = {view: dict(height=[float(ya[0]), float(ya[1])])}
                if sg_:
                    pic['side'] = dict(height=[ylo, yhi], length=[zc, zc])
                S.append(dict(kind='vplate', seen=[view] + (['side'] if sg_ else []), x0=x, x1=x, y=(ylo + yhi) / 2, y_lo=ylo, pic=pic,
                              y_hi=yhi, thick=yhi - ylo, z0=zc + 0.04, z1=zc - 0.04, heights={view: float((ya[0] + ya[1]) / 2)},
                              relation=bool(sg_), fill=False,
                              depth_from='side vertical, by the view\'s near → far' if sg_ else f'{view} end (no side vertical)'))
    # (STRUCT_CAM) the end views' readings taken on the plane at each structure's length: height and width
    if CAMS is not None:
        for s_ in S:
            h = s_.get('heights', {})
            v_ = 'front' if 'front' in h else ('rear' if 'rear' in h else None)
            if v_ is None:
                continue
            zg = lambda view: s_['z'] if s_['kind'] == 'contact' else (s_['z0'] if view == 'front' else s_['z1'])
            app = dict(h)
            for view in [k for k in ('front', 'rear') if k in h]:
                h[view] = end_true(view, h[view], zg(view))[0]
            if s_['kind'] == 'contact':
                s_['y'] = h['front']
            else:
                s_['x0'], s_['x1'] = sorted([end_true(v_, app[v_], zg(v_), s_['x0'])[1], end_true(v_, app[v_], zg(v_), s_['x1'])[1]])
                if s_.get('relation'):
                    continue                             # (11-24: its height the side's; the end views' a record)
                if s_['kind'] == 'vplate':
                    s_['y_lo'] = end_true(v_, s_['y_lo'], zg(v_))[0]
                    s_['y_hi'] = end_true(v_, s_['y_hi'], zg(v_))[0]
                s_['y'] = float(np.median(list(h.values())))
        rec['notes'].append('STRUCT_CAM: end views read through their cameras (perspective, pitch) at each structure\'s length')
    # S-4 differences, 1:3
    for s_ in S:
        h = s_.get('heights', {})
        s_['odd_view'] = None
        # the 1:3 vote (11-24 user: a vote, not a 1:1 matching — kept for every structure): a view is odd where the
        # other readings agree without it
        if len(h) >= 3:
            med = float(np.median(list(h.values())))
            far = max(h, key=lambda k: abs(h[k] - med))
            others = [v for k, v in h.items() if k != far]
            if abs(h[far] - np.mean(others)) > ST_TOL and max(others) - min(others) <= ST_TOL:
                s_['odd_view'] = far
                s_['y'] = float(np.mean(others))
        s_['difference'] = ('one view disagrees (1:3) — turned down here' if s_['odd_view'] else
                            ('structure difference (seen from one end only)' if s_.get('only') else 'consistent'))
    ratio = ratio_table(S, EXT, LOOP)
    rec['scale_loop'] = ratio['loop']
    rec['structures'] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s_.items() if k != 'pic'} for s_ in S]
    # (11-24 user: one table the tools work from, not tools each judging alone; 11-26 user: one record per part — the
    # ratio table's rows and the part table were two records of the same parts) the part table: every part read by two
    # views or more — what each view read of it (its height, its extent across, its length range), and, where two views
    # read it on one axis, its place as a share of each view's own extent (shares) and the spread between them; for a
    # relation part also the 1:3 vote over its heights, its place, and the tools the integration uses on it: keep (its
    # cells the ballot would take out, where the views that read it show it), and, where one end view alone read
    # another height, copy (the plate that view's height made) and fill (its own place, when the first shape lacks it)
    rows = {q['structure']: q for q in ratio['parts']}
    table = []
    for i, s_ in enumerate(S):
        sid = f'S{i:02d}'
        rel = bool(s_.get('relation')) and len(s_.get('seen', [])) >= 2
        if not rel and sid not in rows:
            continue
        h = s_.get('heights', {})
        readings = {}
        for v in s_.get('seen', []):
            r_ = {}
            if v in h:
                r_['height'] = round(float(h[v]), 4)
            if v in ('front', 'rear') or v in (s_.get('read_by') or []):
                r_['across'] = [round(float(min(s_['x0'], s_['x1'])), 4), round(float(max(s_['x0'], s_['x1'])), 4)]
            if v in ('side', 'top'):
                r_['length'] = [round(float(min(s_['z0'], s_['z1'])), 4), round(float(max(s_['z0'], s_['z1'])), 4)]
            readings[v] = r_
        e = dict(id=f'P{len(table):02d}', structure=sid, kind=s_['kind'], views=readings)
        if sid in rows:
            e.update(shares=rows[sid]['shares'], spread=rows[sid]['spread'], worst=rows[sid]['worst'])
        if rel:
            odd = s_.get('odd_view') if s_.get('odd_view') in ('front', 'rear') else None
            e.update(read_by=s_.get('read_by') or [k for k in h if k != odd],
                     vote=dict(heights={k: round(float(v), 4) for k, v in h.items()}, odd=odd),
                     place={k: round(float(s_[k]), 4) for k in ('x0', 'x1', 'y', 'thick', 'z0', 'z1')},
                     tools=['keep'] + (['copy', 'fill'] if odd and s_['kind'] in ('band', 'line') else []))
        table.append(e)
    rec['part_table'] = table
    # object frame and body line (stage 3 reads them): the generator's axes (the cameras are no longer turned to fit),
    # centred between the views; the body's centre line from the front's and the rear's centre columns
    cx_ = {k: float(to_units(k, u=F_['px']['cx'])['x']) for k, F_ in (('front', fr), ('rear', rr)) if F_ is not None}
    cfront, crear = cx_.get('front', cx_.get('rear')), cx_.get('rear', cx_.get('front'))   # one end view: a straight line
    centre = [round((cfront + crear) / 2, 4), round((max(ground.values()) + 0.5 * Hf), 4), round((z_nose + z_tail) / 2, 4)]
    rec['frame'] = dict(theta=0.0, centre=centre, right=[-1.0, 0.0, 0.0], up=[0.0, 1.0, 0.0], forward=[0.0, 0.0, 1.0], mirror_error=None,
                        source='structure stage (generator axes)')
    # body line w(l) in that frame: w = −(x − cx), l = z − cz; front centre at the nose end, rear centre at the tail end
    lf, lr = z_nose - centre[2], z_tail - centre[2]
    wf, wr = -(cfront - centre[0]), -(crear - centre[0])
    b_ = (wf - wr) / (lf - lr) if lf != lr else 0.0
    rec['body_line'] = dict(part=None, a=round(float(wf - b_ * lf), 5), b=round(float(b_), 5), source='structure stage')
    # (11-24 user: no duplicate work) the S-5 per-view weights file (s_fuse.npz) is no longer written: no generation
    # read it since 10-27, and the integration's record of 'lacking' structures it fed was the relation rule's own
    # fill test again
    rec['turned_down'] = [dict(structure=f'S{i:02d}', view=s_['odd_view'], heights=s_['heights'], weight=ST_DOWN) for i, s_ in enumerate(S) if s_['odd_view']]
    json.dump(rec, open(os.path.join(out, 'structure.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    draw(A, fr, rr, sd, sc_side, S, rec, os.path.join(out, 'struct.png'), os.path.basename(os.path.dirname(os.path.abspath(vdir))))
    lp = rec['scale_loop']
    print(f'[struct] scale loop: scales {lp.get("scale")}, pairs ' + ', '.join(f'{q["axis"]} {"/".join(q["views"])} {q["ratio"]}' for q in lp.get('pairs', []))
          + f'; part table {len(table)} parts ({sum(1 for e in table if "tools" in e)} relation, '
          f'{sum(1 for e in table if "shares" in e)} compared as shares)', flush=True)
    for e in table:
        if 'shares' in e:
            print(f'  {e["id"]} {e["structure"]} {e["kind"]:7s} 차이 {e["spread"]} 비율 {e["shares"]}', flush=True)
    print(f'[struct] {len(S)} structures ({sum(1 for s_ in S if s_["kind"] == "contact")} contact groups); turned down {rec["turned_down"]}; '
          f'checks {rec["checks"]}; notes {rec["notes"]}', flush=True)
    for i, s_ in enumerate(S):
        print(f'  S{i:02d} {s_["kind"]:7s} 보는 시점 {s_["seen"]} x {s_["x0"]:+.3f}…{s_["x1"]:+.3f} y {s_["y"]:+.3f} z {s_["z0"]:+.3f}…{s_["z1"]:+.3f} '
              f'깊이: {s_["depth_from"]} · {s_["difference"]}', flush=True)


def draw(A, fr, rr, sd, sc_side, S, rec, path, title):
    font = label_font(18)
    T = 330
    col = {'band': (230, 60, 60), 'line': (240, 120, 60), 'contact': (250, 200, 40), 'vplate': (40, 200, 120)}
    tiles = []
    for k in [k for k in ('front', 'side', 'rear') if k in A]:
        im = Image.fromarray(np.where(A[k][..., None], 190, 40).astype(np.uint8).repeat(3, 2))
        tiles.append(({'front': '정면', 'side': '측면', 'rear': '후면'}[k], im.resize((T, T))))
    # the structures from the front (x, y), the side (−z, y) and above (x, −z), and oblique
    def proj(kind):
        im = Image.new('RGB', (T, T), (30, 30, 34))
        d = ImageDraw.Draw(im)
        sc = T * 0.85
        P = {'front': lambda x, y, z: (T / 2 + sc * x, T / 2 - sc * y), 'side': lambda x, y, z: (T / 2 - sc * z, T / 2 - sc * y),
             'top': lambda x, y, z: (T / 2 + sc * x, T / 2 - sc * z),
             'oblique': lambda x, y, z: (T / 2 + sc * 0.8 * (x - 0.45 * z), T / 2 - sc * 0.8 * (y - 0.3 * z))}[kind]
        for s_ in S:
            c = col.get(s_['kind'], (200, 200, 200))
            if s_['odd_view']:
                c = (255, 0, 255)
            ycen = s_['y']
            if s_['kind'] == 'vplate':
                for z in (s_['z0'], s_['z1']):
                    d.line([P(s_['x0'], s_['y_lo'], z), P(s_['x0'], s_['y_hi'], z)], fill=c, width=3)
                continue
            if s_['kind'] == 'contact':
                for xm in s_['members_x']:
                    x_, y_ = P(xm, ycen, s_['z'])
                    d.ellipse([x_ - 5, y_ - 5, x_ + 5, y_ + 5], outline=c, width=3)
                continue
            pts = [P(s_['x0'], ycen, s_['z0']), P(s_['x1'], ycen, s_['z0']), P(s_['x1'], ycen, s_['z1']), P(s_['x0'], ycen, s_['z1'])]
            d.polygon(pts, outline=c, width=2)
        return im
    for k, lab in (('front', '구조 — 정면에서'), ('side', '구조 — 측면에서 (기수 왼쪽)'), ('top', '구조 — 위에서 (기수 위)'), ('oblique', '구조 — 비스듬히')):
        tiles.append((lab, proj(k)))
    W = Image.new('RGB', (4 * (T + 8) + 8, 2 * (T + 34) + 46), (22, 22, 24))
    dr = ImageDraw.Draw(W)
    dr.text((8, 6), f'{title} — 구조 단계 S: 빨강 띠 · 주황 날개선 · 노랑 바닥 접촉 · 초록 세로판 · 자홍 = 한 시점이 나머지와 달라 그 자리에서 약하게', font=font, fill='white')
    for k, (lab, im) in enumerate(tiles):
        x, y = 8 + (k % 4) * (T + 8), 40 + (k // 4) * (T + 34)
        W.paste(im, (x, y + 24))
        dr.text((x, y), lab, font=font, fill=(255, 216, 74))
    W.save(path)


if __name__ == '__main__':
    main()
