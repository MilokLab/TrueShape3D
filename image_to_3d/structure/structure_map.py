"""
Structure correspondence across the drawn views (user 10-14, a shuttle and a biplane drawn by hand): the views are not
silhouettes of one outline to be intersected — the front shows the structures at the front (a biplane's head wing),
the rear those at the rear (its tail box), both show the ones that span the object (the main wings, the wheels), and
the side links the front to the rear (the body line, the wings' slope). Read each view's structures, set the views on
one scale by what they share, and lay the structures on the shared 3D axes — instead of turning cameras until the
outlines overlap. Diagnostic for now (steps 1–2: find, measure, lay out); nothing in the pipeline reads it yet.

From the silhouettes alone (SAM 3's part words differ view to view — a biplane's wing came out 'slat', 'canopy'):
  front / rear  horizontal bands (rows where one run spans ≥ SM_BAND of the object's width), the ground line (the
                lowest row) and the top, vertical plates (columns where one run spans ≥ SM_VERT of the height), the
                supports (compact pieces in the lowest SM_LOW of the height once the bands are taken out: wheels, feet,
                legs, a stand — called 'wheels' in the records)
  side          the long straight lines of the outline (Hough on its edges, ≥ SM_LINE of the length): a body line, a
                plate's slope; the ground line
(10-18, generality — any object, not vehicles only: what these read is geometry — a horizontal band, a near-level
straight member, a vertical member, a low separate piece; the one vehicle model, the belly as a straight keel, is
used only where the outline shows it, and a structure no side element explains takes its length range from the side
outline itself at its height — struct_stage.py)
  plan          the object's length and width (turned by stage 0's 1:3 plan turn)
Heights in each view's own height (ground → top = 1), widths and lengths in the same unit — the one extent the
front, the rear and the side share. Front ↔ rear bands are paired by span (the wide ones both draw); the unpaired
are one view's own (front: near the nose, rear: near the tail). A front band is linked to the side line whose front
end stands at its height, a rear band to the one whose rear end does.

(runtime/envs/main/bin/python)  usage: structure_map.py <make_asset run dir> <out prefix>
→ <prefix>.json (every structure, the pairs and links, the proportions check), <prefix>.png (the views with what was
  found, and the structures laid on the shared axes)
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from image_to_3d.paths import label_font
from scipy import ndimage

SM_BAND = float(os.environ.get('SM_BAND', '0.2'))
SM_VERT = float(os.environ.get('SM_VERT', '0.25'))
SM_LOW = float(os.environ.get('SM_LOW', '0.2'))
SM_LINE = float(os.environ.get('SM_LINE', '0.15'))
NAMES = {'view00_azim000.png': 'front', 'view01_azim090.png': 'side', 'view02_azim180.png': 'rear', 'view04_top.png': 'top'}


def longest_runs(a, axis):
    """Per row (axis=1) or column (axis=0): (length, start, end) of the longest run of True."""
    a = a if axis == 1 else a.T
    out = np.zeros((a.shape[0], 3), int)
    for i, row in enumerate(a):
        if not row.any():
            continue
        d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
        s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        k = int(np.argmax(e - s))
        out[i] = (e[k] - s[k], s[k], e[k])
    return out


def filled_runs(a, axis, unit):
    """Per row (axis=1) or column (axis=0): (filled length, start, end) over the runs ≥ 3 % of unit — a wing crossed
    by struts and wires is still one wing (10-14: the longest single run cut the upper wing short)."""
    a = a if axis == 1 else a.T
    out = np.zeros((a.shape[0], 3), int)
    for i, row in enumerate(a):
        if not row.any():
            continue
        d = np.diff(np.concatenate([[0], row.astype(int), [0]]))
        s, e = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
        k = (e - s) >= max(2, 0.03 * unit)
        if not k.any():
            continue
        s, e = s[k], e[k]
        filled, ext = int((e - s).sum()), int(e[-1] - s[0])
        if filled >= 0.6 * ext:
            out[i] = (filled, s[0], e[-1])
    return out


def bands_of(a, frac):
    """Horizontal bands: consecutive rows filled across ≥ frac of the object's width."""
    ys, xs = np.nonzero(a)
    W = xs.max() - xs.min() + 1
    r = filled_runs(a, 1, W)
    on = r[:, 0] >= frac * W
    lab, n = ndimage.label(on)
    out = []
    for k in range(1, n + 1):
        rows = np.nonzero(lab == k)[0]
        if len(rows) < 2:
            continue
        x0, x1 = int(np.median(r[rows, 1])), int(np.median(r[rows, 2]))
        out.append(dict(y=float(rows.mean()), y0=int(rows.min()), y1=int(rows.max()), x0=x0, x1=x1, span=x1 - x0))
    return out


def verticals_of(a, frac):
    """Vertical members: consecutive columns with one run ≥ frac of the height; a plate when it is wide (≥ 2 % of
    the object's width), a rod (a strut) otherwise."""
    ys, xs = np.nonzero(a)
    H = ys.max() - ys.min() + 1
    W = xs.max() - xs.min() + 1
    r = longest_runs(a, 0)
    on = r[:, 0] >= frac * H
    lab, n = ndimage.label(on)
    out = []
    for k in range(1, n + 1):
        cols = np.nonzero(lab == k)[0]
        out.append(dict(x=float(cols.mean()), y0=int(np.median(r[cols, 1])), y1=int(np.median(r[cols, 2])), width=int(len(cols)),
                        kind='plate' if len(cols) >= 0.02 * W else 'rod'))
    return out


def front_like(a, mirror):
    """A front or rear view: ground, top, bands, verticals, wheels — normalised (height 1 = ground → top; width
    in the same unit, + = the object's right; a rear view's picture-left is the object's right)."""
    ys, xs = np.nonzero(a)
    g, t = ys.max(), ys.min()
    H = float(g - t)
    cx = (xs.min() + xs.max()) / 2
    sgn = -1.0 if mirror else 1.0
    hn = lambda y: (g - y) / H
    wn = lambda x: sgn * (x - cx) / H
    bands = bands_of(a, SM_BAND)
    for b in bands:
        b['kind'] = 'band'
    # thin slanted members spanning ≥ SM_SPAN of the width, on the outline's skeleton (Hough), as bands with a slope
    from skimage.morphology import skeletonize
    W_ = xs.max() - xs.min()
    sk8 = (skeletonize(a) * 255).astype(np.uint8)
    segs = [cv2.HoughLinesP(sk8, 1, np.pi / 360, threshold=th, minLineLength=int(0.15 * W_), maxLineGap=10) for th in (25, 15)]
    segs = np.concatenate([q.reshape(-1, 4) for q in segs if q is not None]) if any(q is not None for q in segs) else []
    for x0, y0, x1, y1 in segs:                                     # (a wing half each; the pair must span SM_SPAN)
        if abs(x1 - x0) < 4 * abs(y1 - y0):
            continue                                                # wings lie within ~14° (a bracing wire runs steeper)
        y = (y0 + y1) / 2
        if any(abs(y - b['y']) < 0.04 * H and min(x0, x1) >= b['x0'] - 5 and max(x0, x1) <= b['x1'] + 5 for b in bands if b['kind'] == 'band'):
            continue                                                # inside a band already found (a wing runs on past the body)
        bands.append(dict(y=float(y), y0=int(min(y0, y1)), y1=int(max(y0, y1)), x0=int(min(x0, x1)), x1=int(max(x0, x1)),
                          span=int(abs(x1 - x0)), kind='line', seg=[int(x0), int(y0), int(x1), int(y1)]))
    # a line's mirror half (a wing's left and right halves as two segments): one structure
    merged = []
    for b in sorted(bands, key=lambda b: -b['span']):
        m = next((c for c in merged if c['kind'] == b['kind'] == 'line' and abs(c['y'] - b['y']) < 0.05 * H), None)
        if m:
            m['x0'], m['x1'] = min(m['x0'], b['x0']), max(m['x1'], b['x1'])
            m['span'] = m['x1'] - m['x0']
        else:
            merged.append(b)
    bands = sorted([b for b in merged if b['kind'] == 'band' or b['span'] >= float(os.environ.get('SM_SPAN', '0.25')) * W_],
                   key=lambda b: b['y'])
    vert = verticals_of(a, SM_VERT)
    # wheels: compact pieces low down once the bands' rows are taken out
    low = a.copy()
    for b in bands:
        low[b['y0']:b['y1'] + 1] = False
    low[:int(g - SM_LOW * H)] = False
    lab, n = ndimage.label(low)
    wheels = []
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < 0.0004 * a.sum():
            continue
        yy, xx = np.nonzero(m)
        wheels.append(dict(w=round(wn(xx.mean()), 3), h_bottom=round(hn(yy.max()), 3), h_top=round(hn(yy.min()), 3)))
    return dict(H_px=H, width=round((xs.max() - xs.min()) / H, 3),
                bands=[dict(kind=b['kind'], h=round(hn(b['y']), 3), thick=round((b['y1'] - b['y0'] + 1) / H, 3),
                            w0=round(min(wn(b['x0']), wn(b['x1'])), 3), w1=round(max(wn(b['x0']), wn(b['x1'])), 3),
                            span=round(b['span'] / H, 3), px=b) for b in bands],
                verticals=[dict(w=round(wn(v['x']), 3), h0=round(hn(v['y1']), 3), h1=round(hn(v['y0']), 3), kind=v['kind'], px=v) for v in vert],
                wheels=wheels, px=dict(ground=int(g), top=int(t), cx=float(cx)))


def side_of(a):
    """The side (nose LEFT: length l = 0 at the nose): its long elements, each (l0, l1, h0, h1, slope):
      band   rows filled along ≥ SM_BAND of the length — a boom, a body, a horizontal plate
      belly  the lower outline as one robust straight line (RANSAC over the columns; wheels and legs are outliers) —
             only when at least SM_BELLY of the columns lie on it (a keel, a fuselage; not a round body)
      line   long straight thin members on the outline's skeleton (Hough) — a wing's chord, a strut run, a boom"""
    from skimage.morphology import skeletonize
    ys, xs = np.nonzero(a)
    g, t = ys.max(), ys.min()
    H = float(g - t)
    xn, xt = xs.min(), xs.max()
    Lp = xt - xn
    rec = lambda x0, y0, x1, y1, kind: dict(kind=kind, l0=round((x0 - xn) / H, 3), l1=round((x1 - xn) / H, 3), h0=round((g - y0) / H, 3),
                                            h1=round((g - y1) / H, 3), slope_deg=round(float(np.degrees(np.arctan2(-(y1 - y0), max(x1 - x0, 1)))), 1),
                                            px=[int(x0), int(y0), int(x1), int(y1)])
    els = []
    for b in bands_of(a, SM_BAND * Lp / max(Lp, 1)):
        els.append(rec(b['x0'], b['y'], b['x1'], b['y'], 'band'))
    # belly: the lowest pixel per column, a RANSAC line
    cols = np.arange(xn, xt + 1)
    low = np.array([np.nonzero(a[:, c])[0].max() if a[:, c].any() else -1 for c in cols])
    ok = low >= 0
    X, Y = cols[ok].astype(float), low[ok].astype(float)
    rng = np.random.default_rng(0)
    best = None
    for _ in range(400):
        i0, i1 = rng.choice(len(X), 2, replace=False)
        if X[i1] == X[i0]:
            continue
        m = (Y[i1] - Y[i0]) / (X[i1] - X[i0])
        if abs(m) > 0.6:
            continue
        inl = np.abs(Y - (Y[i0] + m * (X - X[i0]))) < 0.012 * H
        if best is None or inl.sum() > best.sum():
            best = inl
    # only where the lower outline IS one straight line (10-18, generality: a hull's or a fuselage's keel is; an owl's
    # round body is not — a line forced through a few of its columns was a structure the drawing does not have)
    if best is not None and best.sum() > 10 and best.mean() >= float(os.environ.get('SM_BELLY', '0.5')):
        p = np.polyfit(X[best], Y[best], 1)
        x0, x1 = X[best].min(), X[best].max()
        els.append(rec(x0, np.polyval(p, x0), x1, np.polyval(p, x1), 'belly'))
    # thin straight members on the skeleton
    sk = skeletonize(a)
    segs = cv2.HoughLinesP((sk * 255).astype(np.uint8), 1, np.pi / 360, threshold=25, minLineLength=int(SM_LINE * Lp), maxLineGap=8)
    for x0, y0, x1, y1 in (np.asarray(segs).reshape(-1, 4) if segs is not None else []):
        if abs(x1 - x0) < 1.7 * abs(y1 - y0):
            continue
        if x0 > x1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        els.append(rec(x0, y0, x1, y1, 'line'))
    # one element once (overlapping, at the same heights)
    els.sort(key=lambda e: (e['kind'] != 'belly', -(e['l1'] - e['l0'])))
    kept = []
    for e in els:
        if any(abs(e['h0'] - k['h0']) < 0.04 and abs(e['h1'] - k['h1']) < 0.04 and e['l0'] < k['l1'] and e['l1'] > k['l0'] for k in kept):
            continue
        kept.append(e)
    return dict(H_px=H, length=round(Lp / H, 3), lines=kept[:16], px=dict(ground=int(g), top=int(t), nose=int(xn)))


def main():
    run, prefix = sys.argv[1:3]
    rec = json.load(open(os.path.join(run, 'make_asset.json')))
    vdir = os.path.join(run, 'views')
    turn = (((rec.get('camera_fit') or {}).get('plan_turn') or {}).get('chosen') or {}).get('톱뷰', 0.0)
    A = {}
    for f, k in NAMES.items():
        p = os.path.join(vdir, f)
        if os.path.exists(p):
            A[k] = np.asarray(Image.open(p).convert('RGBA'))[..., 3] > 127
    out = dict(run=run)
    out['front'] = front_like(A['front'], False)
    out['rear'] = front_like(A['rear'], True)
    out['side'] = side_of(A['side'])
    top = np.rot90(A['top'], k=int(round(turn / 90)) % 4) if 'top' in A else None
    if top is not None:
        ys, xs = np.nonzero(top)
        out['top'] = dict(turned_deg=turn, length_over_width=round((ys.max() - ys.min()) / max(xs.max() - xs.min(), 1), 3))
    # proportions check (the cube: the views' shared extents must agree) — plan L/W against side length / front width
    out['proportions'] = dict(front_width=out['front']['width'], rear_width=out['rear']['width'], side_length=out['side']['length'],
                              side_L_over_front_W=round(out['side']['length'] / out['front']['width'], 3),
                              plan_L_over_W=out.get('top', {}).get('length_over_width'))
    # links (the side places each band along the length): a front band → the side element whose FRONT end stands
    # at its height (the front-most such), a rear band → the one whose REAR end does (the rear-most)
    fb, rb = out['front']['bands'], out['rear']['bands']
    sl = out['side']['lines']

    def link(b, end):
        cand = [k for k in range(len(sl)) if abs(sl[k]['h0' if end == 'front' else 'h1'] - b['h']) < 0.06]
        if not cand:
            return None
        return min(cand, key=lambda k: sl[k]['l0']) if end == 'front' else max(cand, key=lambda k: sl[k]['l1'])
    fl = [link(b, 'front') for b in fb]
    rl = [link(b, 'rear') for b in rb]
    out['links'] = [dict(view='front', band=i, line=k) for i, k in enumerate(fl) if k is not None] + \
                   [dict(view='rear', band=j, line=k) for j, k in enumerate(rl) if k is not None]
    # pairs: a front band and a rear band are one structure when the side links them to the same element (it runs
    # from the front to the rear at that height); otherwise by span (within 20 %), kind and height (0.1)
    pairs, used = [], set()
    for i, b in enumerate(fb):
        js = [j for j in range(len(rb)) if j not in used and fl[i] is not None and rl[j] == fl[i]]
        how = 'side'
        if not js:
            # by span and kind when the side does not say otherwise: one end unlinked, or linked to an element that
            # runs the whole length (front to rear); two ends linked to DIFFERENT local elements are two structures
            # (a biplane's head wing at the front, its tail box's plate at the rear)
            long_ = lambda k: k is None or (sl[k]['l1'] - sl[k]['l0']) >= 0.7 * out['side']['length']
            js = [j for j in range(len(rb)) if j not in used and rb[j]['kind'] == b['kind']
                  and abs(b['span'] - rb[j]['span']) / max(b["span"], rb[j]["span"]) < 0.2 and abs(b['h'] - rb[j]['h']) < 0.1
                  and (fl[i] is None or rl[j] is None) and long_(fl[i]) and long_(rl[j])]
            how = 'span'
        if js:
            j = min(js, key=lambda j: abs(rb[j]['h'] - b['h']))
            used.add(j)
            pairs.append(dict(front=i, rear=j, how=how, h_front=b['h'], h_rear=rb[j]['h'], dh=round(rb[j]['h'] - b['h'], 3),
                              span_front=b['span'], span_rear=rb[j]['span']))
    out['pairs'] = pairs
    out['front_only'] = [i for i in range(len(fb)) if i not in {p['front'] for p in pairs}]
    out['rear_only'] = [j for j in range(len(rb)) if j not in used]
    # vertical members, front ↔ rear by mirrored width position
    fv, rv = out['front']['verticals'], out['rear']['verticals']
    vp = [(i, j) for i, a_ in enumerate(fv) for j, b_ in enumerate(rv) if a_['kind'] == b_['kind'] and abs(a_['w'] - b_['w']) < 0.05]
    out['vertical_pairs'] = vp
    out['rear_only_verticals'] = [j for j in range(len(rv)) if j not in {q for _, q in vp}]
    out['front_only_verticals'] = [i for i in range(len(fv)) if i not in {p for p, _ in vp}]
    json.dump(out, open(prefix + '.json', 'w'), indent=1, ensure_ascii=False, default=float)
    draw(A, out, prefix + '.png', os.path.basename(os.path.abspath(run)))
    # the table
    print(f'[structure] {run}')
    for k in ('front', 'rear'):
        v = out[k]
        print(f'  {k}: 폭 {v["width"]} (높이 = 1)')
        for i, b in enumerate(v['bands']):
            tag = '공통' if any(p[k] == i for p in pairs) else '이 시점만'
            lk = [l['line'] for l in out['links'] if l['view'] == k and l['band'] == i]
            tag += f', 측면 요소 {lk[0]}' if lk else ', 측면 연결 없음'
            print(f'    {"띠" if b["kind"] == "band" else "선"} {i}: 높이 {b["h"]}, 두께 {b["thick"]}, 폭 {b["w0"]}…{b["w1"]} (길이 {b["span"]}) [{tag}]')
        for v_ in v['verticals']:
            print(f'    세로 {"판" if v_["kind"] == "plate" else "막대"}: 폭 위치 {v_["w"]}, 높이 {v_["h0"]}…{v_["h1"]}')
        print(f'    바퀴(아래 조각): {[(w["w"], w["h_bottom"], w["h_top"]) for w in v["wheels"]]}')
    print(f'  side: 길이 {out["side"]["length"]}')
    for i, s in enumerate(sl):
        print(f'    {s["kind"]} {i}: 길이 위치 {s["l0"]}…{s["l1"]}, 높이 {s["h0"]} → {s["h1"]}, 기울기 {s["slope_deg"]}°')
    print(f'  짝(정면↔후면, 근거): {[(p["front"], p["rear"], p["how"], p["h_front"], p["h_rear"], p["dh"]) for p in pairs]}')
    print(f'  정면만 띠 {out["front_only"]}, 후면만 띠 {out["rear_only"]}; 세로 짝 {out["vertical_pairs"]}, 후면만 세로 {out["rear_only_verticals"]}, 정면만 세로 {out["front_only_verticals"]}')
    print(f'  비율 확인: {out["proportions"]}')


def draw(A, out, path, title):
    font = label_font(18)
    T = 360
    tiles = []
    col = {'front': (230, 40, 40), 'rear': (150, 60, 200), 'side': (40, 120, 230)}
    for k in ('front', 'side', 'rear'):
        a = A[k]
        im = Image.fromarray(np.where(a[..., None], 200, 40).astype(np.uint8).repeat(3, 2))
        d = ImageDraw.Draw(im)
        v = out[k]
        if k in ('front', 'rear'):
            for i, b in enumerate(v['bands']):
                y = int(b['px']['y'])
                d.line([(b['px']['x0'], y), (b['px']['x1'], y)], fill=col[k], width=6)
                d.text((b['px']['x1'] + 6, y - 14), str(i), fill=col[k], font=label_font(30))
            for vv in v['verticals']:
                x = int(vv['px']['x'])
                d.line([(x, vv['px']['y0']), (x, vv['px']['y1'])], fill=(40, 200, 120) if vv['kind'] == 'plate' else (60, 110, 80), width=5 if vv['kind'] == 'plate' else 2)
            d.line([(0, v['px']['ground']), (a.shape[1], v['px']['ground'])], fill=(250, 200, 40), width=2)
        else:
            for i, s in enumerate(v['lines']):
                x0, y0, x1, y1 = s['px']
                d.line([(x0, y0), (x1, y1)], fill=col[k], width=5)
                d.text((x1 + 4, y1 - 14), str(i), fill=col[k], font=label_font(26))
            d.line([(0, v['px']['ground']), (a.shape[1], v['px']['ground'])], fill=(250, 200, 40), width=2)
        tiles.append(({'front': '정면', 'side': '측면', 'rear': '후면'}[k], im.resize((T, T))))
    # the structures laid on the shared axes: an oblique view like the hand sketch (width → right, height → up,
    # length → toward the viewer, down-left); front structures at the front end of their side element, rear ones at
    # its rear end, side elements on the middle plane
    S = 560
    ax = Image.new('RGB', (S, S), (30, 30, 34))
    d = ImageDraw.Draw(ax)
    L = out['side']['length']
    Wd = max(out['front']['width'], out['rear']['width'])
    sc = S * 0.92 / (Wd + 0.45 * L)
    P = lambda w, h, l: (S * 0.55 + sc * (w - 0.45 * (L / 2 - l)), S * 0.55 - sc * (h - 0.3 * (L / 2 - l)))
    for a_, b_ in ((P(-Wd / 2, 0, L / 2), P(Wd / 2, 0, L / 2)), (P(0, 0, L / 2), P(0, 1.1, L / 2)), (P(0, 0, -0.1), P(0, 0, L + 0.1))):
        d.line([a_, b_], fill=(90, 140, 200), width=1)
    d.text(P(0, 0, -0.15), '앞(기수)', font=label_font(14), fill=(150, 170, 200))
    sl = out['side']['lines']
    link = {(l['view'], l['band']): l['line'] for l in out['links']}
    for s_ in sl:
        d.line([P(0, s_['h0'], s_['l0']), P(0, s_['h1'], s_['l1'])], fill=col['side'], width=3)
    for k, lpos in (('front', 0.0), ('rear', L)):
        for i, b in enumerate(out[k]['bands']):
            li = link.get((k, i))
            lz = (sl[li]['l0'] if k == 'front' else sl[li]['l1']) if li is not None else lpos
            d.line([P(b['w0'], b['h'], lz), P(b['w1'], b['h'], lz)], fill=col[k], width=4)
        for vv in out[k]['verticals']:
            if vv['kind'] == 'plate':
                d.line([P(vv['w'], vv['h0'], lpos), P(vv['w'], vv['h1'], lpos)], fill=(40, 200, 120), width=3)
        for wh in out[k]['wheels']:
            x_, y_ = P(wh['w'], wh['h_bottom'], lpos)
            d.ellipse([x_ - 4, y_ - 4, x_ + 4, y_ + 4], outline=(250, 200, 40), width=2)
    tiles.append(('공통 축에 놓은 구조', ax.resize((T, T))))
    W = Image.new('RGB', (len(tiles) * (T + 8) + 8, T + 50), (22, 22, 24))
    dr = ImageDraw.Draw(W)
    dr.text((8, 6), title + ' — 빨강 정면 띠 · 보라 후면 띠 · 파랑 측면 선 · 초록 세로판 · 노랑 바닥선', font=font, fill='white')
    for k, (lab, im) in enumerate(tiles):
        W.paste(im, (8 + k * (T + 8), 40))
        dr.text((12 + k * (T + 8), 42), lab, font=font, fill=(255, 216, 74))
    W.save(path)


if __name__ == '__main__':
    main()
