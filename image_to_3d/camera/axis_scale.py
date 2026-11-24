"""The drawn views put on one set of axes by scale (11-21 user): each view's picture scaled along each of its two
picture axes separately, so that the views that share an axis measure it alike.

A drawn view shows two of the object's axes — the front and the rear the width and the height, the side the length and
the height, the plan the width and the length (the cameras say which: each camera's right and up in the world). The
pictures come framed one scale each (prepare_views: the elevations at one height, the plan at its longest extent), so
where a sheet draws its views in proportions that do not close — a side as long as 0.81 of the front's width beside a
plan 0.53 long — the views disagree on an axis they share, and every stage after (the generator, the witnesses, the
structure, the ballot) reads the same place at different places in different views. No view is chosen as the
reference (11-21 user): the box W:L:H is the one that meets every view's own ratio best (least squares on the log
ratios), each view's mismatch is recorded, and each picture is then scaled along each axis to that box — the shared
axis ends meet, the parts between follow linearly (where a sheet draws a part at another place between the ends, that
stays).

Scaled about the frame centre, as view_pitch's reframing (the pitch's shift scales with it). The picture and its
_added mask are rewritten; views.json gets placed / offset per axis and scale_xy (lines.py maps the source picture
with it), its 'axis_scale' the record. Abstains — nothing changed — without a plan view, with fewer than three views,
or where a camera's picture axis is more than AXIS_TILT off a world axis.

AXIS_SCALE=0 (make_asset / cameras.py env) turns it off.
"""
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

from image_to_3d.camera import rig

S = rig.S
AXIS_TILT = float(os.environ.get('AXIS_TILT', '0.95'))   # a picture axis's cosine to its world axis, at least
# an axis whose correction is under AXIS_MIN is left as drawn (11-22; 11-24 user: the drawings are no exact projections
# — a small disagreement is absorbed, not forced to the pixel)
AXIS_MIN = float(os.environ.get('AXIS_MIN', '0.05'))
SPECK = float(os.environ.get('AXIS_SPECK', '0.005'))     # pieces under this share of the biggest left out of the extents
FILL = 1 / (2 * 3.1192049980163574 * np.tan(np.radians(10)))  # prepare_views' framing: the rig's unit cube, 0.909
AX = 'xyz'


def _axis(vec):
    i = int(np.argmax(np.abs(vec)))
    return i, float(np.sign(vec[i])), float(abs(vec[i]) / max(np.linalg.norm(vec), 1e-9))


def _mask(path):
    a = np.asarray(Image.open(path).convert('RGBA'))[..., 3] > 127
    lab, n = ndimage.label(a)
    if n > 1:
        sizes = ndimage.sum(a, lab, range(1, n + 1))
        a = np.isin(lab, 1 + np.nonzero(sizes >= SPECK * sizes.max())[0])
    return a


def fit(odir, cams):
    """cams: {file: c2w} of the drawn views → (per file: (sx, sy)) or None, and the record"""
    vj = json.load(open(os.path.join(odir, 'views.json')))
    real = [f for f in vj['real'] if f in cams]
    rec = dict(views={})
    # (11-24 user: any number of views — no view, the plan neither, a condition) two views or more: what they share is
    # measured alike; one view alone has nothing to agree with
    if len(real) < 2:
        rec['abstained'] = 'one view — nothing to measure it against'
        return None, rec
    V = {}
    for f in real:
        c = np.asarray(cams[f], float)
        (au, _, cu), (av, _, cv) = _axis(c[:3, 0]), _axis(c[:3, 1])
        if min(cu, cv) < AXIS_TILT or au == av:
            rec['abstained'] = f'{f}: its picture axes are not along world axes (cos {cu:.3f}, {cv:.3f})'
            return None, rec
        m = _mask(os.path.join(odir, f))
        if not m.any():
            rec['abstained'] = f'{f}: empty picture'
            return None, rec
        rows, cols = np.nonzero(m)
        cut = (cols.min() <= 0 or cols.max() >= m.shape[1] - 1, rows.min() <= 0 or rows.max() >= m.shape[0] - 1)
        V[f] = dict(axes=(au, av), ext=(float(np.ptp(cols) + 1), float(np.ptp(rows) + 1)), cut=cut)
    # the box: log e_u − log e_v = log D_a(u) − log D_a(v) for every view, least squares (no view the reference)
    # (11-22) a picture cut at the frame's edge measures less than it shows — not a reading of that axis: its ratio
    # left out of the box (the box from the others), the picture still scaled onto it
    A, b = [], []
    for v in V.values():
        if any(v['cut']):
            continue
        r = np.zeros(3)
        r[v['axes'][0]], r[v['axes'][1]] = 1.0, -1.0
        A.append(r)
        b.append(np.log(v['ext'][0] / v['ext'][1]))
    A.append(np.ones(3))
    b.append(0.0)
    A, b = np.array(A), np.array(b)
    if len(A) < 3:
        rec['abstained'] = 'fewer than two uncut views'
        return None, rec
    # (11-24) the least-norm solution: an axis no view draws stays free and is not used (two views share at most the
    # axes they both draw — front and side the height, the plan none of the elevations' height)
    logD = np.linalg.lstsq(A, b, rcond=None)[0]
    seen = sorted({a for v in V.values() for a in v['axes']})
    # the size: the scales' geometric mean 1 over the uncut readings (the framing changed as little as it can), the
    # longest extent no more than prepare_views' framing — the rig's unit cube at 91 % of the frame, × FILL_SCALE
    logs = [logD[a] - np.log(v['ext'][k]) for v in V.values() for k, a in enumerate(v['axes']) if not v['cut'][k]]
    T = -float(np.mean(logs))
    D = np.exp(logD + T)
    cap = FILL * float(os.environ.get('FILL_SCALE', 1)) * S
    T -= max(0.0, float(np.log(D[seen].max() / cap)))
    D = np.exp(logD + T)
    out = {}
    for f, v in V.items():
        sc = [D[a] / v['ext'][k] for k, a in enumerate(v['axes'])]
        if any(v['cut']):
            # a cut axis: its true extent unknown — scaled as the view's other axis is (the picture kept in proportion)
            ok = [k for k in (0, 1) if not v['cut'][k]]
            sc = [sc[ok[0]]] * 2 if ok else [D[v['axes'][0]] / max(v['ext'][0], 1.0)] * 2
        sx, sy = sc
        out[f] = (float(sx), float(sy))
        r_ = np.log(v['ext'][0] / v['ext'][1]) - (logD[v['axes'][0]] - logD[v['axes'][1]])
        rec['views'][f] = dict(axes=[AX[a] for a in v['axes']], extent_px=[round(e) for e in v['ext']],
                               scale=[round(sx, 4), round(sy, 4)], ratio_misfit_log=round(float(r_), 4),
                               **({'cut_at_frame_edge': [AX[a] for k, a in enumerate(v['axes']) if v['cut'][k]]} if any(v['cut']) else {}))
    rec['box_px'] = {k: round(float(D[a]), 1) for a, k in enumerate(('width', 'length', 'height')) if a in seen}
    return out, rec


def render_from_source(odir, v, tw):
    """(11-24 user: every input alike) a view's picture drawn once from its source cut-out (view*_src.png, the
    object at its own resolution) at its final size and place (views.json placed / offset — prepare_views' framing,
    the pitch's and this file's together): a framed picture resampled again and again blurred 1–2 px lines (a
    biplane's wires and struts). The thin lines widened as prepare_views does, to tw px at the smaller of the two
    scales, on the source before the one resample; the _added mask likewise."""
    from image_to_3d.views import thin as T
    f = v['file']
    src_p = os.path.join(odir, f[:-4] + '_src.png')
    if not os.path.exists(src_p):
        return False
    im = Image.open(src_p).convert('RGBA')
    w, h = (max(1, int(x)) for x in v['placed'])
    ox, oy = (int(x) for x in v['offset'])
    fmin = min(w / im.width, h / im.height)
    rgb = np.asarray(im.convert('RGB')).copy()
    msk = np.asarray(im)[..., 3] > 127
    rgb, _, added = T.thicken(rgb, msk, tw / fmin) if tw > 0 else (rgb, msk, np.zeros_like(msk))
    al = np.where(added, 255, np.asarray(im)[..., 3]).astype(np.uint8)
    canvas = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    canvas.paste(Image.fromarray(np.dstack([rgb, al]), 'RGBA').resize((w, h), Image.Resampling.LANCZOS), (ox, oy))
    canvas.save(os.path.join(odir, f))
    ad_p = os.path.join(odir, f[:-4] + '_added.png')
    if added.any():
        ad = Image.new('L', (S, S), 0)
        ad.paste(Image.fromarray((added * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR), (ox, oy))
        ad.save(ad_p)
    elif os.path.exists(ad_p):
        os.remove(ad_p)
    return True


def apply(odir, cams):
    """Fit and put on the pictures in odir (a copy — views_fit); → the record (also in views.json 'axis_scale')."""
    scales, rec = fit(odir, cams)
    vj_p = os.path.join(odir, 'views.json')
    vj = json.load(open(vj_p))
    redraw = set()
    if scales:
        for f, (sx, sy) in scales.items():
            sx = sx if abs(sx - 1) >= AXIS_MIN else 1.0
            sy = sy if abs(sy - 1) >= AXIS_MIN else 1.0
            rec['views'][f]['applied'] = [round(sx, 4), round(sy, 4)]
            if sx == 1.0 and sy == 1.0:
                continue                         # (as drawn)
            redraw.add(f)
            for v in vj['views'].values():
                if v['file'] == f:
                    w, h = v['placed']
                    ox, oy = v['offset']
                    s0 = v.get('scale_xy', [v['scale'], v['scale']])
                    v['placed'] = [round(w * sx), round(h * sy)]
                    v['offset'] = [round(S / 2 + sx * (ox - S / 2)), round(S / 2 + sy * (oy - S / 2))]
                    v['scale_xy'] = [round(s0[0] * sx, 5), round(s0[1] * sy, 5)]
                    v['scale'] = round(float(np.sqrt(v['scale_xy'][0] * v['scale_xy'][1])), 5)
                    v['axis_scale'] = [round(sx, 4), round(sy, 4)]
        print('[axis_scale] box (px) ' + ', '.join(f'{k} {v}' for k, v in rec['box_px'].items()) + ' — '
              + '; '.join(f'{f}: ×{r["applied"][0]} ({r["axes"][0]}) ×{r["applied"][1]} ({r["axes"][1]})'
                          for f, r in rec['views'].items()), flush=True)
    else:
        print(f'[axis_scale] not applied: {rec.get("abstained")}', flush=True)
    # every picture whose framing changed after prepare_views (the pitch's reframe, this scale): drawn once from its
    # source at the final size and place — not the framed picture resampled again
    tw = float(vj.get('thicken', 2.5))
    for v in vj['views'].values():
        if v['file'] in redraw or v.get('pitch_reframe'):
            if render_from_source(odir, v, tw):
                v['drawn_from_source'] = True
    rec['drawn_from_source'] = sorted(v['file'] for v in vj['views'].values() if v.get('drawn_from_source'))
    vj['axis_scale'] = rec
    json.dump(vj, open(vj_p, 'w'), indent=1)
    return rec
