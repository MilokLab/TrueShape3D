"""Each end view's pitch (how far it looks down), with its framing (scale, vertical shift) — CAM_PITCH=1 (10-25,
docs/PLAN_1025.md §2). The drawn front / rear of a sheet is often seen from above (15° and more) to show its depth: a
tail then stands higher than the wing in the front, the wheels hide under the body. Read at pitch 0 these became
contradictions with the side.

Observations come from the pictures only — not from the structure stage (its matches assume one height in all views):
  outline  the side's outline (top and bottom per length column) with the width from the plan (or the end view's own
           width, which a pitch about the width axis does not change) → a 3D envelope; its top and bottom rows per end
           view column at each pitch against the end view's outline. A contour, so it is a weak term (λ_s)
  match    DINOv3 patches of the end view against the side's: the 3D point a side patch stands for (its length and
           height; the width from the end patch) projected into the end view at the hypothesis pitch must land on the
           end patch — mutual nearest neighbours within a band AROUND THAT PREDICTION (no fixed height band), and kept
           only when the plan sees the same patch at that width and length (cycle end → side → plan → end)
  ground   the lowest points of the side (ground contacts at different lengths) must land on the end view's bottom

Free per hypothesis: scale s and vertical shift t of the end view (prepare_views equalised the heights — a pitched view's
drawn height is not the object's), solved in closed form on the matches and the ground, bounded (S_LIM). The side is the
gauge (its camera and framing fixed); the plan is taken as seen from straight above. The shape is not a variable.

Abstains (rig kept) when: too few matches (PITCH_MIN_MATCH), their spread along the length too small (PITCH_MIN_SPREAD
of the length), the best pitch at the range's end, the cost curve flat (no clear minimum), or the bootstrap spread of
the pitch over PITCH_MAX_SD degrees. Everything is recorded per source (outline, match, ground) in pitch_fit.json.
"""
import json
import os

import numpy as np
from scipy import ndimage
from PIL import Image

from image_to_3d.camera import rig

S = rig.S
RANGE = (float(os.environ.get('PITCH_LO', '-10')), float(os.environ.get('PITCH_HI', '35')))
STEP = 1.0
S_LIM = (0.8, 1.25)
MIN_MATCH = int(os.environ.get('PITCH_MIN_MATCH', '12'))
MIN_SPREAD = float(os.environ.get('PITCH_MIN_SPREAD', '0.3'))
MAX_SD = float(os.environ.get('PITCH_MAX_SD', '4'))
FIT_TOL = float(os.environ.get('PITCH_FIT_TOL', '0.05'))  # the aspect matched within this share, else the views disagree
LAM_S = float(os.environ.get('PITCH_LAM_S', '0.2'))      # the outline: auxiliary
LAM_G = float(os.environ.get('PITCH_LAM_G', '1.0'))
LAM_R = float(os.environ.get('PITCH_LAM_R', '0.5'))      # the prior: a pitch costs (θ / 30°)² of a matched pixel's error
BAND = float(os.environ.get('PITCH_BAND', '40'))
# PITCH_CAL=1 (11-26 user, with CAM_FRONT_ABS — the web page's one switch 'front camera'): the estimate calibrated on
# assets rendered with the front at 0° and 15° (test/1126_pitchcheck, 8 objects): the drawing's height read from its
# aspect lies on a V-shaped curve of the pitch (looking down or up both make a long object taller; its bottom near
# −3…−5°, the rig's perspective), so near level a few % of the views' proportions read as several degrees (a level rear
# found at +7.5° or −9°). (1) a view whose height is within PITCH_CAL_EXCESS (18 %) of the curve's lowest is level —
# the level views measured −7.9…+12.2 %, the 15° fronts +25…+52 %; (2) no front ↔ rear agreement rule — it threw away
# fronts found right (14° of 15°) for a rear read wrong; (3) a view whose height does not follow the pitch stays
# abstained as before (a crane: ±99° per 3 %). The sign is not told by the height: the range (PITCH_LO…PITCH_HI) takes
# a view as seen from above
PITCH_CAL = os.environ.get('PITCH_CAL', '0') == '1'
# the sign (above or below), which the height does not tell: of the two pitches giving the drawing's height (the V's two
# sides), the one whose rough body (the side's and the plan's outlines together) through the end camera fits the
# drawing's outline better — below only when it fits by SIGN_MARGIN (0.02 IoU) more; else above (the range's way).
# Assets rendered at +15° and −15° (test/1126_pitchcheck): 10 of 10 (the below ones by 0.061–0.093, two above ones
# within 0.009)
SIGN_MARGIN = float(os.environ.get('PITCH_SIGN_MARGIN', '0.02'))
CAL_EXCESS = float(os.environ.get('PITCH_CAL_EXCESS', '0.18'))         # px of 1024: a match must land this near its prediction
SIDE, ENDS, TOP = 'view01_azim090.png', ('view00_azim000.png', 'view02_azim180.png'), 'view04_top.png'


def _alpha(vdir, f):
    p = os.path.join(vdir, f)
    if not os.path.exists(p):
        return None, None
    im = np.asarray(Image.open(p).convert('RGBA'))
    return im[..., :3], im[..., 3] > 127


def camera_at(cam, pitch):
    from image_to_3d.camera.cameras import camera
    return camera(cam[0], 0.0, pitch, 0.0), cam[1]




def side_points(cams, side):
    """The side's outline pixels as world points on its centre plane (x = 0): every object pixel's length and height."""
    ys, xs = np.nonzero(side)
    k = np.arange(0, len(ys), max(1, len(ys) // 20000))
    return rig.on_plane(cams[SIDE], xs[k], ys[k], 0, 0.0)


def plan_ratio(cams, top):
    """The plan's width over its length in world (x over y extent, its camera carrying the 1:3 quarter turn)."""
    yy, xx = np.nonzero(top)
    P = rig.on_plane(cams[TOP], xx, yy, 2, 0.0)
    return float(np.ptp(P[:, 0]) / max(np.ptp(P[:, 1]), 1e-6))


def extent_fit(cams, A, e, ratio, Ps, lo=None, hi=None):
    """The pitch from the extents: at pitch θ the end view's picture height is the side outline projected through the
    end camera (a turn about the width axis — the width plays no part), its width the plan's width; the drawing's own
    height / width must match. → (θ, scale, shift, curve) or None. Extremes of the whole projected outline are taken,
    not one assumed 3D point."""
    m = A[e]
    ys, xs = np.nonzero(m)
    Hf, Wf = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    cf = (ys.max() + ys.min()) / 2
    side = A[SIDE]
    sx = np.nonzero(side.any(0))[0]
    Ls = sx.max() - sx.min() + 1                              # the side's length in px (its own camera: rig scale)
    W_px = ratio * Ls                                         # the object's width at rig scale
    curve = []
    for th in np.arange(RANGE[0] if lo is None else lo, (RANGE[1] if hi is None else hi) + 1e-6, 0.5):
        uv, _ = rig.project(camera_at(cams[e], th), Ps)
        h = uv[:, 1].max() - uv[:, 1].min()                   # picture height of the object at θ, rig scale
        curve.append((float(th), float(h), float((uv[:, 1].max() + uv[:, 1].min()) / 2)))
    want = Hf / Wf * W_px                                     # the height the drawing's aspect asks for at rig scale
    hs = np.array([c[1] for c in curve])
    k = int(np.argmin(np.abs(hs - want)))
    th, h, mid = curve[k]
    # how sharply the height follows the pitch there: a 3 % error in the measured aspect → this many degrees
    dh = abs(hs[min(k + 1, len(hs) - 1)] - hs[max(k - 1, 0)]) / (curve[min(k + 1, len(hs) - 1)][0] - curve[max(k - 1, 0)][0])
    sens = 0.03 * want / max(dh, 1e-6)
    s = h / Hf
    k0 = int(np.argmin(hs))
    return dict(pitch=th, scale=round(float(s), 4), shift=round(float(mid - (S / 2 + s * (cf - S / 2))), 2),
                height_min=round(float(hs[k0]), 1), pitch_at_min=float(curve[k0][0]),
                excess=round(float((want - hs[k0]) / max(hs[k0], 1e-6)), 4),
                want_px=round(float(want), 1), height_px=round(float(h), 1), height_at_rig=round(float(hs[np.argmin(np.abs(np.array([c[0] for c in curve])))]), 1),
                sensitivity_deg=round(float(min(sens, 99.0)), 2), misfit=round(float(abs(h - want) / want), 4), aspect=round(float(Hf / Wf), 4), plan_ratio=round(ratio, 4))


def _clean(m, speck=0.002):
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sz = np.bincount(lab.ravel())[1:]
    return np.isin(lab, 1 + np.nonzero(sz >= speck * sz.max())[0])


def rough_body(cams, A, n=140):
    """(PITCH_CAL) world points inside both the side's and the plan's outlines through their cameras"""
    g = np.linspace(-0.5, 0.5, n)
    X, Y, Z = np.meshgrid(g, g, g, indexing='ij')
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    keep = np.ones(len(P), bool)
    for f in (SIDE, TOP):
        uv, _ = rig.project(cams[f], rig.gen_to_world(P))
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 0) & (u < S) & (v >= 0) & (v < S)
        hit = np.zeros(len(P), bool)
        m = _clean(A[f])
        hit[ok] = m[v[ok], u[ok]]
        keep &= hit
    return rig.gen_to_world(P[keep])


def outline_iou(Pw, cam, m):
    """(PITCH_CAL) the rough body through cam, fitted to the picture's box (its framing free), against the picture's
    outline: IoU"""
    uv, _ = rig.project(cam, Pw)
    ys, xs = np.nonzero(m)
    u = (uv[:, 0] - uv[:, 0].min()) / max(np.ptp(uv[:, 0]), 1e-6) * (xs.max() - xs.min()) + xs.min()
    v = (uv[:, 1] - uv[:, 1].min()) / max(np.ptp(uv[:, 1]), 1e-6) * (ys.max() - ys.min()) + ys.min()
    pr = np.zeros(m.shape, bool)
    pr[np.clip(np.round(v).astype(int), 0, S - 1), np.clip(np.round(u).astype(int), 0, S - 1)] = True
    pr = ndimage.binary_fill_holes(ndimage.binary_closing(pr, iterations=3))
    return float((pr & m).sum() / max((pr | m).sum(), 1))




def estimate(vdir, cams=None):
    """All end views of a views directory → {file: record}. cams: {file: (c2w, fov)} (default: its transforms.json)."""
    cams = cams or rig.load(vdir)
    real = json.load(open(os.path.join(vdir, 'views.json')))['real']
    A, RGB = {}, {}
    for f in real:
        rgb, m = _alpha(vdir, f)
        if m is not None and m.any():
            A[f], RGB[f] = m, rgb
    ends = [f for f in ENDS if f in A]
    if SIDE not in A or TOP not in A or not ends:
        return {f: dict(view=f, pitch=0.0, abstained='needs the side (90°), the plan and an end view') for f in ends}
    ratio = plan_ratio(cams, A[TOP])
    Ps = side_points(cams, A[SIDE])
    out = {}
    for e in ends:
        r = extent_fit(cams, A, e, ratio, Ps)
        r['view'] = e
        why = None
        if PITCH_CAL and r['excess'] < CAL_EXCESS:
            why = (f'the drawing\'s height is within {CAL_EXCESS:.0%} of the level one ({r["excess"]:+.1%} over the curve\'s '
                   f'lowest) — not measurably pitched (PITCH_CAL)')
        elif r['misfit'] > FIT_TOL:
            why = (f'no pitch gives the drawing\'s aspect (nearest {r["misfit"]:.0%} off) — the views\' proportions disagree '
                   f'(the plan\'s width / length against the end view), not a camera angle')
        elif r['pitch'] in (RANGE[0], RANGE[1]):
            why = f'the aspect asks for a pitch past the range ({r["pitch"]}°) — the plan or the drawing does not fit this camera'
        elif r['sensitivity_deg'] > MAX_SD:
            why = f'a 3 % aspect error moves the pitch ±{r["sensitivity_deg"]}° (> {MAX_SD}°)'
        elif not (S_LIM[0] <= r['scale'] <= S_LIM[1]):
            why = f'the framing it needs (×{r["scale"]}) is outside {S_LIM}'
        if why and r['misfit'] > FIT_TOL:
            # recorded only: does the plan fit turned a quarter (its width and length swapped by the 1:3 judgement)?
            alt = extent_fit(cams, A, e, 1.0 / max(ratio, 1e-6), Ps)
            if alt['misfit'] <= FIT_TOL:
                r['note'] = f'the plan turned 90° would fit (pitch {alt["pitch"]}°) — its quarter turn may be wrong'
        if PITCH_CAL and not why:
            # (11-26 user) above or below: the two pitches' outlines against the drawing's (SIGN_MARGIN)
            r2 = extent_fit(cams, A, e, ratio, Ps, lo=-35.0, hi=r['pitch_at_min'])
            if r2['misfit'] <= FIT_TOL and S_LIM[0] <= r2['scale'] <= S_LIM[1] and r2['sensitivity_deg'] <= MAX_SD:
                if 'body' not in out:
                    out['body'] = rough_body(cams, A)
                m_ = _clean(A[e])
                i_up = outline_iou(out['body'], camera_at(cams[e], r['pitch']), m_)
                i_dn = outline_iou(out['body'], camera_at(cams[e], r2['pitch']), m_)
                r['sign'] = dict(above=dict(pitch=r['pitch'], iou=round(i_up, 3)), below=dict(pitch=r2['pitch'], iou=round(i_dn, 3)))
                if i_dn - i_up > SIGN_MARGIN:
                    r2['sign'] = dict(r['sign'], read='below')
                    r = r2
                else:
                    r['sign']['read'] = 'above'
            else:
                r['sign'] = dict(read='above (no pitch below fits)')
        r['view'] = e
        r['abstained'] = why
        if why:
            r.update(found=dict(pitch=r['pitch'], scale=r['scale'], shift=r['shift']), pitch=0.0)
            r.pop('scale'), r.pop('shift')
        out[e] = r
    out.pop('body', None)
    if len(ends) == 2 and not PITCH_CAL and not any(out[e]['abstained'] for e in ends):
        out['agreement_deg'] = round(abs(out[ends[0]]['pitch'] - out[ends[1]]['pitch']), 1)
        # (10-28 user) the front and the rear are seen from above by one sheet's eye: where their pitches part by more
        # than the two estimates' own uncertainty, the difference is the object pitched about its width — which the
        # side, the gauge, says it is not — and the generator (its front snapped level) made the shape that way (10-28
        # crane, the side level: front +8°, rear −2° → 6° nose-down). Both abstain, the rig kept
        tol = sum(out[e]['sensitivity_deg'] for e in ends)
        if out['agreement_deg'] > tol:
            for e in ends:
                r = out[e]
                r['abstained'] = (f'the front and the rear part by {out["agreement_deg"]}° (> {tol:.2f}°, their '
                                  f'uncertainty) — an object pitch the side does not show, not the eye\'s')
                r.update(found=dict(pitch=r['pitch'], scale=r['scale'], shift=r['shift']), pitch=0.0)
                r.pop('scale'), r.pop('shift')
    for e in ends:
        r = out[e]
        print(f'[pitch] {e}: ' + (f'pitch {r["pitch"]:+.1f}°, scale {r["scale"]:.3f}, shift {r["shift"]:+.1f} px (aspect {r["aspect"]}, '
                                  f'plan w/l {r["plan_ratio"]}, ±{r["sensitivity_deg"]}° per 3 %)' if not r['abstained']
                                  else f'abstained — {r["abstained"]} (rig kept)') + (f'; matches {r["matches"]}' if 'matches' in r else ''), flush=True)
    return out


def reframe_file(path, s, t):
    """A view's picture scaled by s about the frame centre and shifted by t px down (the framing the pitch found)."""
    if not os.path.exists(path):
        return
    im = Image.open(path)
    mode = im.mode
    w, h = round(im.width * s), round(im.height * s)
    big = im.resize((w, h), Image.Resampling.LANCZOS if mode != 'L' else Image.Resampling.BILINEAR)
    canvas = Image.new(mode, im.size, 0 if mode == 'L' else (0, 0, 0, 0) if mode == 'RGBA' else (0, 0, 0))
    canvas.paste(big, (round(S / 2 - s * S / 2), round(S / 2 - s * S / 2 + t)))
    canvas.save(path)


def apply(odir, recs, fill_ratio=1.0):
    """The found framing put on the copied views (the picture and its _added mask), recorded in views.json so lines.py
    and the texture read the same placement. fill_ratio: the framing changed since (make_asset's size decision) — the
    shift is in frame px and scales with it."""
    vj_p = os.path.join(odir, 'views.json')
    vj = json.load(open(vj_p))
    for f, r in recs.items():
        if r.get('abstained') or 'scale' not in r:
            continue
        s, t = r['scale'], r['shift'] * fill_ratio
        reframe_file(os.path.join(odir, f), s, t)
        reframe_file(os.path.join(odir, f[:-4] + '_added.png'), s, t)
        for k, v in vj['views'].items():
            if v['file'] == f:
                w, h = v['placed']
                ox, oy = v['offset']
                v['placed'] = [round(w * s), round(h * s)]
                v['offset'] = [round(S / 2 + s * (ox - S / 2)), round(S / 2 + s * (oy - S / 2) + t)]
                v['scale'] = round(v['scale'] * s, 5)
                v['pitch_reframe'] = dict(scale=s, shift=round(t, 2))
    json.dump(vj, open(vj_p, 'w'), indent=1)
