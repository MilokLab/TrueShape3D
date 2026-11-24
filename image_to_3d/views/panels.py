"""Find the views on a turnaround sheet (runtime/envs/main/bin/python).

usage: panels.py <sheet.png> <out.json> <preview.png>

No hand-given boxes. The object pixels come from mask.py (the sheet's alpha when it has one; else BiRefNet general).
Specks are dropped by size only: no opening, so 1–2 px lines (a paraglider's lines, a biplane's wires) stay and keep a view in one piece.

The views are parted by cutting the sheet along its empty bands, recursively (XY-cut). A row or column with ≤ 0.4 %
foreground is a candidate band (a mast tip reaching toward the next view may cross it) — but a band is cut only where
no connected piece of the object has real mass (≥ 3 % of it) on both sides: a paraglider's lines join the canopy to
the harness, so the band between them is not a gap (2026-10-04: a sheet with fainter lines was cut there, the harness
part fell under the size limit and only the canopy was generated). Regions are then kept by size relative to the
largest view (a label or a spec line is small against it), not by a share of the sheet: a sailplane's head-on view,
all thin wing, is 1.12 % of its sheet and was dropped by the old 1.5 % rule.

Kinds:
  tile      a rectangular region (its box's edge ≥ 80 % foreground): on a plain tile (border colour even) the view
            inside is cut out again; a photo (uneven border) or a card whose content is small is an inset, left out
  inset     also a filled rectangle with its corners filled (≥ 82 % fill): a photo crop without a frame
  top       symmetric top–bottom (IoU ≥ 0.75) — but only a view whose height is NOT the one the others share
            (10-19: in orthographic views front, side and rear share the object's height, a plan shows its length or
            depth instead; a round owl's front and sides are top–bottom symmetric too and were all taken for plans) —
            or a left–right symmetric region much taller than the side view (a plan seen nose-up)
  elevations (10-19, any object — tuned on rendered turnarounds of ~300 Objaverse-OA object kinds):
            only views of the height most share (orthographic elevations share the object's height, ELEV_H). Two
            views mirror each other when one flipped matches the other's outline (≥ PAIR_SIL): front ↔ rear and the
            two sides. Of two mirror pairs the sides are the pair also alike in LOOK once flipped (DINOv3 features at
            the same patch, mirror_look — the same surface; front and rear show different ones). One pair: the sides
            if alike in look (≥ SIDE_APP), the front then the first other view; else front / rear, the side the other
            view read most surely. Front before rear in the sheet's order (left, above). A view left over (a 3/4 view)
            is not used. (A front / rear swap or a quarter turn is the same object turned — what must hold is that the
            views are 0°, 90°, 180° of one turn and the side's direction.)
  side      of the two the one whose nose points LEFT is used — Pixal3D's 90° camera stands at +X looking −X, the front
            (−Y) on the image's left. Nose score (nose_score): DINOv3 matches within the same height band against the
            front minus the rear, and MoGe-2's depth of the front view (how far it reaches out per row) against the
            side's left / right outline; under NOSE_MIN 'unsure' — the picture kept as drawn, the person decides
Too few views (no front or no side) is reported in out.json ('problem') and printed — make_asset.py stops on it
instead of generating from what is left.
"""
import itertools
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from image_to_3d import paths
from image_to_3d.paths import label_font
from scipy import ndimage

from image_to_3d.views import mask as M  # noqa: E402


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def resize_mask(m, shape):
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((shape[1], shape[0]), Image.NEAREST)) > 127


DINO = paths.DINO
# the nose score (in units of each cue's spread on the tuning half of the rendered turnarounds) below which the side's
# direction is 'unsure' (10-19, the tuning half with the roles chosen too: 78 % of the sides whose direction matters
# decided, 88 % of those right)
NOSE_MIN = float(os.environ.get('NOSE_MIN', '0.3'))
NOSE_SD = (0.2172, 1.0154)                            # the look and depth cues' spreads there (each cue → one unit)
# (10-20 user: the depth only where the look is unsure) the look alone decides from this score on, without MoGe-2.
# Rendered turnarounds, test half, 146 regular sheets, run for real: at 0.75 the same as always reading the depth
# (decided 79.5 %, right 77.6 %, confidently wrong 17.8 %); at 0.3 one more right but two more confidently wrong
NOSE_LOOK = float(os.environ.get('NOSE_LOOK', '0.75'))
_LIVE = []                                            # this sheet's views: the depth, when asked, is read for all at once
MONO_PY = paths.MONO_PY   # MoGe-2 (view_depth.py)
SIDE_APP = float(os.environ.get('SIDE_APP', '0.8'))   # look likeness (one flipped) from which a mirror pair is the sides
PAIR_SIL = float(os.environ.get('PAIR_SIL', '0.7'))   # outline likeness (one flipped) from which two views mirror each other
ELEV_H = float(os.environ.get('ELEV_H', '0'))         # the elevations' shared height, within this; 0 = off (drawn sheets keep no one scale)
PAIR_ASP = float(os.environ.get('PAIR_ASP', '0.2'))   # two mirror views have one aspect: |log(w/h ratio)| within this
_D = {}


def _model():
    import torch
    if 'model' not in _D:
        from transformers import AutoModel
        from image_to_3d import held
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        _D['model'] = held('dinov3', lambda: paths.built(lambda: AutoModel.from_pretrained(DINO, dtype=torch.float32))).to(dev).eval()   # (fp16: NaN features)
        _D['dev'] = dev


def grid_feats(rgb, mask, size):
    """DINOv3 patch features on a fixed grid: the view resized to `size` (h, w — multiples of 16), the object on mid
    grey → (unit features [gh·gw, C], each patch's object coverage [gh·gw])."""
    import torch
    _model()
    model, dev = _D['model'], _D['dev']
    h, w = size
    a = np.where(mask[..., None], rgb, 128).astype(np.uint8)
    x = torch.tensor(np.asarray(Image.fromarray(a).resize((w, h), Image.BICUBIC)), dtype=torch.float32, device=dev) / 255
    x = (x - torch.tensor([0.485, 0.456, 0.406], device=dev)) / torch.tensor([0.229, 0.224, 0.225], device=dev)
    with torch.no_grad():
        out = model(pixel_values=x.permute(2, 0, 1)[None])
    gh, gw = h // 16, w // 16
    f = torch.nn.functional.normalize(out.last_hidden_state[0, -gh * gw:].float(), dim=1).cpu()
    cov = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((gw, gh), Image.BOX), np.float32).ravel() / 255
    return f, cov


def mirror_look(a, b, im, long_side=384):
    """How alike two views look once b is flipped and laid on a (the same size): the mean cosine of DINOv3 features
    at the same patch, over the patches both cover — two side views of one object show the same surface there, a
    front and a flipped rear the same outline but other surfaces."""
    def crop(r, flip):
        x0, y0, x1, y1 = r['box']
        rgb, m = im[y0:y1, x0:x1].astype(np.uint8), resize_mask(r['mask'], (y1 - y0, x1 - x0))
        return (np.ascontiguousarray(rgb[:, ::-1]), np.ascontiguousarray(m[:, ::-1])) if flip else (rgb, m)
    ra, ma = crop(a, False)
    rb, mb = crop(b, True)
    H, W = ma.shape
    s = long_side / max(H, W)
    size = (max(16, int(round(H * s / 16)) * 16), max(16, int(round(W * s / 16)) * 16))
    fa, ca = grid_feats(ra, ma, size)
    fb, cb = grid_feats(np.asarray(Image.fromarray(rb).resize((W, H))), resize_mask(mb, (H, W)), size)
    on = (ca >= 0.5) & (cb >= 0.5)
    if on.sum() < 4:
        return None
    return float((fa[on] * fb[on]).sum(1).mean())


def _crop(r, im):
    x0, y0, x1, y1 = r['box']
    return im[y0:y1, x0:x1].astype(np.uint8), resize_mask(r['mask'], (y1 - y0, x1 - x0))


def _depths(rs, im):
    """MoGe-2 depth of each view (one process for all, view_depth.py in the mono3d environment) → r['_depth'];
    None where it cannot run (the nose score then has the look cue alone)."""
    import hashlib
    import subprocess
    import tempfile
    # DEPTH_CACHE=<dir>: each view's depth kept by its pixels (make_asset reads the sheet again after the page did;
    cache = os.environ.get('DEPTH_CACHE')
    todo = []
    for r in rs:
        if '_depth' in r:
            continue
        rgb, m = _crop(r, im)
        r['_dkey'] = hashlib.sha1(rgb.tobytes() + m.tobytes() + str(m.shape).encode()).hexdigest()[:20]
        f = os.path.join(cache, r['_dkey'] + '.npy') if cache else None
        if f and os.path.exists(f):
            r['_depth'] = np.load(f)
        else:
            todo.append(r)
    if not todo:
        return
    with tempfile.TemporaryDirectory() as d:
        z = {}
        for i, r in enumerate(todo):
            z[f'v{i}_rgb'], z[f'v{i}_m'] = _crop(r, im)
        np.savez(os.path.join(d, 'in.npz'), **z)
        try:
            from image_to_3d import serve, step, step_env
            args = [os.path.join(d, 'in.npz'), os.path.join(d, 'out.npz')]
            # the web page's MoGe-2 server (its weights already on the CPU: I3D_DEPTH_SOCK), else a process of its own
            code = serve.call(os.environ.get('I3D_DEPTH_SOCK'), 'image_to_3d.views.view_depth', args, step_env(),
                              os.path.join(d, 'depth.log'))
            if code is None:
                subprocess.run([MONO_PY, *step('view_depth'), *args], env=step_env(), check=True, capture_output=True,
                               timeout=600)
            elif code:
                raise RuntimeError(f'view_depth exit {code}: ' + open(os.path.join(d, 'depth.log')).read()[-200:])
            o = np.load(os.path.join(d, 'out.npz'))
            for i, r in enumerate(todo):
                r['_depth'] = o[f'v{i}'] if f'v{i}' in o.files else None
                if cache and r['_depth'] is not None:
                    os.makedirs(cache, exist_ok=True)
                    np.save(os.path.join(cache, r['_dkey'] + '.npy'), r['_depth'])
        except Exception as e:  # noqa: BLE001
            print(f'[panels] view depth unavailable ({str(e)[:120]}) — the side direction from the look alone', flush=True)
            for r in todo:
                r['_depth'] = None


def _row_profile(m, depth=None, n=48):
    """Per height row (n bands of the view's box): the outline's left and right end (0…1 of the width) and, with a
    depth map, the nearest depth in the row."""
    H, W = m.shape
    out = np.full((n, 3), np.nan)
    for i in range(n):
        y0 = int(i * H / n)
        y1 = max(y0 + 1, int((i + 1) * H / n))
        mm = m[y0:y1]
        if not mm.any():
            continue
        c = np.nonzero(mm.any(0))[0]
        out[i, 0], out[i, 1] = c.min() / W, c.max() / W
        if depth is not None:
            v = np.where(mm, depth[y0:y1], np.nan)
            out[i, 2] = np.nanmin(v) if np.isfinite(v).any() else np.nan
    return out


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8 or a[ok].std() < 1e-6 or b[ok].std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _row_feats(r, im):
    """DINOv3 patch features at a common scale (the view's height → 384 px; the elevations share the height) with each
    patch's row and column, 0…1 over the object."""
    if '_rowf' not in r:
        rgb, m = _crop(r, im)
        H, W = m.shape
        s = 384 / H
        size = (max(16, int(round(H * s / 16)) * 16), max(16, min(1024, int(round(W * s / 16)) * 16)))
        f, cov = grid_feats(rgb, m, size)
        gw = size[1] // 16
        rr, cc = np.divmod(np.arange(len(cov)), gw)
        on = cov >= 0.5
        if on.sum() < 4:
            r['_rowf'] = None
        else:
            rr, cc = rr[on], cc[on]
            r['_rowf'] = (f[on], (rr - rr.min()) / max(1, rr.max() - rr.min()), (cc - cc.min()) / max(1, cc.max() - cc.min()))
    return r['_rowf']


def nose_score(r, im, front, rear):
    """The side view's nose score (> 0: the nose — the end toward the front view — on the picture's left), None
    when it cannot be read. Two independent cues (10-19, chosen on rendered turnarounds of ~300 Objaverse-OA object
    kinds — the tuning half):
      look   DINOv3: each patch of the side and the front view's patches IN THE SAME HEIGHT BAND (±0.1 of the height;
             orthographic views share it) — mutual nearest neighbours — minus the same with the rear; the left third's
             share minus the right third's
      depth  MoGe-2: how far the front reaches out per height row (its nearest depth) against the side's left / right
             outline, and how far the back reaches out (the rear view) against the other end
    score = look / its spread + depth / its spread (NOSE_SD)."""
    A, B = _row_feats(r, im), _row_feats(front, im) if front is not None else None
    if A is None or B is None:
        return None
    C = _row_feats(rear, im) if rear is not None else None
    F, ry, cx = A

    def mutual(ref):
        Fr, rr, _ = ref
        sim = (F @ Fr.T).numpy()
        sim = np.where(np.abs(ry[:, None] - rr[None, :]) <= 0.1, sim, -1)
        a, b = sim.argmax(1), sim.argmax(0)
        return ((b[a] == np.arange(len(a))) & (sim.max(1) > 0)).astype(float)
    v = mutual(B) - (mutual(C) if C is not None else 0)
    L, R = cx <= 1 / 3, cx >= 2 / 3
    look = float(v[L].mean() - v[R].mean()) if L.any() and R.any() else 0.0
    if abs(look / NOSE_SD[0]) >= NOSE_LOOK:
        r['_nose_parts'] = (round(look, 4), None)          # (the look is sure: no depth read)
        return look / NOSE_SD[0]
    if '_depth' not in front or (rear is not None and '_depth' not in rear):
        _depths(_LIVE or [x for x in (front, rear) if x is not None], im)
    dep = 0.0
    side_m = _crop(r, im)[1]
    if front.get('_depth') is not None:
        sp = _row_profile(side_m)
        fp = _row_profile(_crop(front, im)[1], front['_depth'])
        dep = _corr(sp[:, 0], fp[:, 2]) - _corr(sp[:, 1], -fp[:, 2])
        if rear is not None and rear.get('_depth') is not None:
            rp = _row_profile(_crop(rear, im)[1], rear['_depth'])
            dep += _corr(sp[:, 1], -rp[:, 2]) - _corr(sp[:, 0], rp[:, 2])
    r['_nose_parts'] = (round(look, 4), round(dep, 4))
    return look / NOSE_SD[0] + dep / NOSE_SD[1]


def nose_dir(r, im, front, rear):
    """r['bow_right'], r['nose_by'], r['nose_score'] from nose_score; |score| < NOSE_MIN: 'unsure' (as drawn)."""
    sc = nose_score(r, im, front, rear)
    if sc is None:
        r['bow_right'], r['nose_by'], r['nose_score'] = False, 'unsure (no front view)', 0.0
        return
    r['nose_score'] = round(sc, 4)
    r['nose_parts'] = r.get('_nose_parts')
    r['bow_right'] = bool(sc < 0) if abs(sc) >= NOSE_MIN else False
    by = 'look' if (r.get('_nose_parts') or (0, None))[1] is None or front.get('_depth') is None else 'look+depth'
    r['nose_by'] = by if abs(sc) >= NOSE_MIN else 'unsure'


def write_mask_preview(img, regions, path):
    """(11-04 user: a box says where a view was found, not what of it is used — a domino's box held the whole block and
    only its printed bear was kept, seen after the whole run) The masks the views step will use, read now: every pixel
    no box's mask keeps tinted, the rest clear, the size of the picture, for the web page's check. The masks go in
    MASK_CACHE, so the views step reads them from there. A failure here costs the picture only, never the reading."""
    try:
        from image_to_3d.views import prepare_views as PV
        keep = np.zeros((img.height, img.width), bool)
        for r in regions:
            x0, y0, x1, y1 = PV.margin_box(img, r['box'])
            keep[y0:y1, x0:x1] |= PV.panel_mask(img, r['box'], M)[1]
        tint = np.zeros((img.height, img.width, 4), np.uint8)
        tint[~keep] = (255, 0, 255, 150)
        Image.fromarray(tint, 'RGBA').save(path)
    except Exception as e:  # noqa: BLE001
        print(f'[panels] no mask preview: {e}', flush=True)


def main(src, out, prev):
    """The sheet's views → out.json and the preview (callable in one process for many sheets: models loaded once)."""
    img = Image.open(src)
    im = np.asarray(img.convert('RGB')).astype(np.float32)
    H, W, _ = im.shape
    fg, minfo = M.object_mask(img)
    # pieces that belong together: the mask closed a little, then connected
    lab, nlab = ndimage.label(ndimage.binary_closing(fg, np.ones((5, 5))), np.ones((3, 3)))
    cells = []

    def cut_ok(x0, y0, x1, y1, ax, pos):
        """A cut at `pos` (rows if ax == 0, else columns) of the cell parts no piece with mass on both sides — unless
        only one or two strands cross there: two views touching (a tug's mast tip reaching the view above), not an
        object held together by its lines (a paraglider's lines cross the gap in dozens)."""
        line = (fg[y0 + pos, x0:x1] if ax == 0 else fg[y0:y1, x0 + pos]).astype(np.int8)
        strands = int(((np.diff(np.r_[0, line, 0])) == 1).sum())
        cell = fg[y0:y1, x0:x1]
        ma, mb = (cell[:pos].sum(), cell[pos:].sum()) if ax == 0 else (cell[:, :pos].sum(), cell[:, pos:].sum())
        if strands <= 2 and min(ma, mb) >= 0.25 * max(ma, mb):
            return True                 # (both sides view-sized: a harness hanging under a canopy is not)
        sub = lab[y0:y1, x0:x1]
        a, b = (sub[:pos], sub[pos:]) if ax == 0 else (sub[:, :pos], sub[:, pos:])
        ca = np.bincount(a.ravel(), minlength=nlab + 1)
        cb = np.bincount(b.ravel(), minlength=nlab + 1)
        both = (ca[1:] > 0) & (cb[1:] > 0)
        tot = ca[1:] + cb[1:]
        small = np.minimum(ca[1:], cb[1:])
        return not np.any(both & (tot > 200) & (small >= 0.03 * tot))

    def cut(x0, y0, x1, y1, axis, depth):
        sub = fg[y0:y1, x0:x1]
        if sub.sum() < 50:
            return
        for ax in (axis, 1 - axis):
            prof = sub.sum(1 - ax)                            # ax 0: per row, ax 1: per column
            span = sub.shape[1 - ax]
            empty = prof <= max(2, 0.004 * span)
            runs, start = [], None
            for i, e in enumerate(np.r_[empty, False]):
                if e and start is None:
                    start = i
                if not e and start is not None:
                    if i - start >= 6 and start > 0 and i < len(empty):
                        runs.append((start, i))
                    start = None
            runs = [r for r in runs if cut_ok(x0, y0, x1, y1, ax, (r[0] + r[1]) // 2)]
            if not runs and ax == 0 and depth < 8:
                # no empty band: two views stacked with no gap (a tug's mast tip meets the propellers of the view
                # above). A valley row instead — ≤ 6 % of the fullest row, crossed by one or two strands for ≥ 3
                # rows, with ≥ 20 % of the mass on each side; rows only (a glider's thin wing runs across columns)
                cnt = sub.sum(1).astype(float)
                strands = (np.diff(np.c_[np.zeros(len(sub)), sub.astype(np.int8), np.zeros(len(sub))], axis=1) == 1).sum(1)
                low = (cnt <= 0.06 * cnt.max()) & (strands <= 2) & (cnt > 0)
                tot = cnt.sum()
                cum = np.cumsum(cnt)
                best_v = None
                k = 0
                while k < len(low):
                    if low[k]:
                        j = k
                        while j < len(low) and low[j]:
                            j += 1
                        if j - k >= 3:
                            r = k + int(np.argmin(cnt[k:j]))
                            if 0.2 * tot <= cum[r] <= 0.8 * tot:
                                best_v = r if best_v is None or cnt[r] < cnt[best_v] else best_v
                        k = j
                    else:
                        k += 1
                if best_v is not None:
                    runs = [(best_v, best_v + 1)]
            if runs and depth < 8:
                cuts = [0] + [(a_ + b_) // 2 for a_, b_ in runs] + [len(empty)]
                for lo, hi in zip(cuts[:-1], cuts[1:]):
                    if ax == 0:
                        cut(x0, y0 + lo, x1, y0 + hi, 1, depth + 1)
                    else:
                        cut(x0 + lo, y0, x0 + hi, y1, 0, depth + 1)
                return
        cells.append((x0, y0, x1, y1))

    cut(0, 0, W, H, 0, 0)

    # pieces of one view cut apart where a thin part crosses (10-25 user: a tower crane's side cut through its mast, a
    # biplane's plan through its tail booms — each half a box of its own, the view lost): two cells side by side whose
    # border the object crosses (foreground on the cut line, no gap) are one view when the smaller object is narrower
    # than PANEL_JOIN of the larger across the cut and stands within its span. Two views that merely touch (a tug's
    # mast tip meeting the view above) are about as wide as each other — the same object's length — and stay apart
    def obox(c):
        ys, xs = np.nonzero(fg[c[1]:c[3], c[0]:c[2]])
        return (c[0] + xs.min(), c[1] + ys.min(), c[0] + xs.max() + 1, c[1] + ys.max() + 1) if len(ys) else None
    JOIN = float(os.environ.get('PANEL_JOIN', '0.6'))
    merged = True
    while merged:
        merged = False
        for i in range(len(cells)):
            for k in range(len(cells)):
                a, b = cells[i], cells[k]
                if i == k:
                    continue
                for ax in (0, 1):                  # 0: b below a (a row cut), 1: b right of a (a column cut)
                    if (a[3] if ax == 0 else a[2]) != (b[1] if ax == 0 else b[0]):
                        continue
                    lo, hi = (max(a[0], b[0]), min(a[2], b[2])) if ax == 0 else (max(a[1], b[1]), min(a[3], b[3]))
                    if hi - lo < 2:
                        continue
                    edge = a[3] if ax == 0 else a[2]
                    band = fg[max(edge - 2, 0):edge + 2, lo:hi] if ax == 0 else fg[lo:hi, max(edge - 2, 0):edge + 2]
                    oa, ob = obox(a), obox(b)
                    if not band.any() or oa is None or ob is None:
                        continue
                    sa, sb = ((oa[0], oa[2]), (ob[0], ob[2])) if ax == 0 else ((oa[1], oa[3]), (ob[1], ob[3]))
                    small, large = sorted((sa, sb), key=lambda s: s[1] - s[0])
                    inside = max(0, min(small[1], large[1]) - max(small[0], large[0])) / max(small[1] - small[0], 1)
                    if (small[1] - small[0]) < JOIN * (large[1] - large[0]) and inside >= 0.8:
                        cells[i] = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                        cells.pop(k)
                        merged = True
                        break
                if merged:
                    break
            if merged:
                break
    regions = []
    for (cx0, cy0, cx1, cy1) in cells:
        cm = fg[cy0:cy1, cx0:cx1]
        ys, xs = np.nonzero(cm)
        sl = (slice(cy0 + ys.min(), cy0 + ys.max() + 1), slice(cx0 + xs.min(), cx0 + xs.max() + 1))
        m = ndimage.binary_fill_holes(fg[sl])          # (the outline only: kinds and sizes, not the view's mask)
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        kind = None
        edge = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
        if edge.mean() >= 0.8 and m.shape[0] > 20 and m.shape[1] > 20:
            # a rectangle: a tile. A view on a plain tile (its border one even colour) is cut out of it again; a photo
            # (sea, a cockpit) or a specification card (the object inside small) is an inset and left out
            tile = im[y0:y1, x0:x1]
            tb = np.concatenate([tile[:4].reshape(-1, 3), tile[-4:].reshape(-1, 3), tile[:, :4].reshape(-1, 3), tile[:, -4:].reshape(-1, 3)])
            if tb.std(0).max() < 12:
                inner = np.linalg.norm(tile - np.median(tb, 0), axis=2) > 28
                inner = M.drop_specks(inner)
                il, k = ndimage.label(ndimage.binary_closing(inner, np.ones((5, 5))))
                if k:
                    big = 1 + int(np.argmax(ndimage.sum(np.ones_like(il), il, range(1, k + 1))))
                    mi = ndimage.binary_fill_holes(il == big)
                    if mi.sum() >= 0.3 * m.size:
                        ys, xs = np.nonzero(mi)
                        y0, y1, x0, x1 = y0 + ys.min(), y0 + ys.max() + 1, x0 + xs.min(), x0 + xs.max() + 1
                        m = mi[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                    else:
                        kind = 'inset'
                else:
                    kind = 'inset'
            else:
                kind = 'inset'
        # a filled rectangle with its corners in it is a photo crop even without a frame
        c = max(2, min(m.shape) // 20)
        corners = np.mean([m[:c, :c].mean(), m[:c, -c:].mean(), m[-c:, :c].mean(), m[-c:, -c:].mean()])
        if kind is None and m.mean() >= 0.82 and corners >= 0.8:
            kind = 'inset'
        rows = np.nonzero(m.any(1))[0]
        hull = m[rows[0] + int((rows[-1] - rows[0]) * 0.55):rows[-1] + 1]
        hc = np.nonzero(hull.any(0))[0]
        hull = hull[:, hc[0]:hc[-1] + 1] if len(hc) else hull
        regions.append(dict(box=[int(x0), int(y0), int(x1), int(y1)], mask=m, fill=float(m.mean()), kind=kind,
                            px=int(fg[y0:y1, x0:x1].sum()), lr=float(iou(m, m[:, ::-1])), tb=float(iou(m, m[::-1])),
                            aspect=(x1 - x0) / (y1 - y0), lr_hull=float(iou(hull, hull[:, ::-1])),
                            aspect_hull=hull.shape[1] / max(1, hull.shape[0])))
    # labels, spec lines, specks: small against the largest view (box area and pixels both)
    if regions:
        amax = max((r['box'][2] - r['box'][0]) * (r['box'][3] - r['box'][1]) for r in regions)
        pmax = max(r['px'] for r in regions)
        regions = [r for r in regions if (r['box'][2] - r['box'][0]) * (r['box'][3] - r['box'][1]) >= 0.06 * amax
                   or r['px'] >= 0.1 * pmax]
    hgt = lambda r: r['box'][3] - r['box'][1]
    # the height the elevation views share (10-19): front, side and rear of one object drawn at one scale have the
    # same height; the view that most others match within 8 % gives it (no two alike: no shared height known)
    cand_h = [r for r in regions if r['kind'] in (None, 'inset')]
    share = {id(r): sum(1 for q in cand_h if q is not r and abs(hgt(q) - hgt(r)) <= 0.08 * max(hgt(q), hgt(r))) for r in cand_h}
    best_share = max(share.values(), default=0)
    h_ref = max((hgt(r) for r in cand_h if share[id(r)] == best_share), default=0) if best_share >= 1 else None
    shares_h = lambda r: h_ref is not None and abs(hgt(r) - h_ref) <= 0.08 * max(hgt(r), h_ref)
    # a filled rectangle of the height the views share is a box-like object's view (a thermostat, a book), not a
    # photo inset: the elevations of one object share that height, an inset photo has its own
    for r in regions:
        if r['kind'] == 'inset' and shares_h(r) and best_share >= 1:
            r['kind'] = None
    # plan views: symmetric top–bottom and clearly more than left–right (a plan with the nose to one side)
    for r in regions:
        # (or symmetric both ways: a vessel's plan with rounded ends — a vehicle's front or rear is never top–bottom
        # symmetric: 0.27–0.55 on the test sheets, a tug's plan 0.94) — and not of the elevations' shared height
        if r['kind'] is None and r['tb'] >= 0.75 and (r['tb'] > r['lr'] + 0.2 or (r['tb'] >= 0.8 and r['lr'] >= 0.6)) \
                and not shares_h(r):
            r['kind'] = 'top'
    live = [r for r in regions if r['kind'] is None]
    # elevations by mirror pairs (10-19, any object): the two side views are mirror images — one flipped matches the
    # other in outline AND in look (DINOv3, the same surface); front and rear are mirror images in outline only (they
    # show different surfaces). So: the side pair = the pair most alike in look once one is flipped (≥ SIDE_APP); the
    # front / rear pair = of the rest, the pair most alike in outline once flipped; a single side = the view left over.
    # Which of front / rear is the front: the sheet's order (left, or above). A view left over beyond these (a 3/4
    # view) is not used.
    rear = front = None
    best = -1
    pairs = [(a, b) for k, a in enumerate(live) for b in live[k + 1:]]
    sil = {(id(a), id(b)): iou(a['mask'], resize_mask(b['mask'][:, ::-1], a['mask'].shape)) for a, b in pairs}
    look = {(id(a), id(b)): mirror_look(a, b, im) for a, b in pairs}
    order = lambda r: (round(r['box'][0] / (0.1 * W)), r['box'][1])
    _LIVE[:] = live                                   # (the depth only when a side's look is unsure: nose_score)
    best = max((v for v in look.values() if v is not None), default=-1)
    # (10-19, tuned on the rendered turnarounds' tuning half) only the views of the
    # height most share (ELEV_H): the elevations; then mirror pairs — outline likeness once flipped ≥ PAIR_SIL
    el = [r for r in live if not ELEV_H or h_ref is None or abs(hgt(r) - h_ref) <= ELEV_H * max(hgt(r), h_ref)]
    if len(el) < 2:
        el = live
    lk = lambda a, b: look.get((id(a), id(b)), look.get((id(b), id(a)))) or 0
    sl = lambda a, b: sil.get((id(a), id(b)), sil.get((id(b), id(a)))) or 0
    # (the outlines are compared resized to one box, so the aspect is checked apart: a ship's stern view is not the
    # mirror of its long side however alike the two outlines look once squeezed)
    asp = lambda r: (r['box'][2] - r['box'][0]) / max(1, r['box'][3] - r['box'][1])
    mp = [(a, b) for k, a in enumerate(el) for b in el[k + 1:]
          if sl(a, b) >= PAIR_SIL and abs(np.log(asp(a) / asp(b))) <= PAIR_ASP]
    two = [(sl(*p1) + sl(*p2), p1, p2) for p1, p2 in itertools.combinations(mp, 2) if len({id(x) for x in (*p1, *p2)}) == 4]
    nose_abs = lambda k, f_, r_: abs(nose_score(k, im, f_, r_) or 0)
    if two and len(el) >= 4:
        # two mirror pairs: the sides are the pair alike in look too (front and rear show different surfaces)
        _, p1, p2 = max(two, key=lambda t: t[0])
        sp_, fp_ = (p1, p2) if lk(*p1) >= lk(*p2) else (p2, p1)
        front, rear = sorted(fp_, key=order)
        cand = list(sp_)
    elif mp and len(el) >= 3:
        P_ = max(mp, key=lambda p: sl(*p))
        rest = [r for r in el if r not in P_]
        # front and rear of a left–right symmetric object are themselves left–right symmetric, its side is not: a
        # pair alike in look whose two views are both symmetric while the rest are clearly less is front / rear (a
        # biplane's front and rear look alike — wings and struts)
        # (11-24 user: a paraglider's fourth picture, its canopy from below, is symmetric too — every rest clearly less
        # symmetric was asked) a view clearly less symmetric among the rest — the side — is enough
        sym_pair = min(r['lr'] for r in P_) >= 0.8 and min(r['lr'] for r in rest) < min(r['lr'] for r in P_) - 0.1
        if lk(*P_) >= SIDE_APP and not sym_pair:
            cand, front, rear = list(P_), min(rest, key=order), None      # the pair is the two sides
        else:
            front, rear = sorted(P_, key=order)                           # the pair is front and rear
            # (11-24 user: the plan has a nose and a tail too — the nose score alone picked a biplane's plan as its
            # side) the side shares the elevations' height: of the rest, those nearest front / rear in height (within
            # ×1.25 of the nearest), and of these the surest nose
            h_fr = (hgt(front) + hgt(rear)) / 2
            hr_ = {id(k): abs(np.log(max(hgt(k), 1) / h_fr)) for k in rest}
            near_h = [k for k in rest if hr_[id(k)] <= min(hr_.values()) + np.log(1.25)]
            cand = [max(near_h, key=lambda k: nose_abs(k, front, rear))]
    elif len(el) >= 2:
        ks = sorted(el, key=lambda r: -r['lr'])
        front = ks[0] if ks[0]['lr'] - ks[1]['lr'] > 0.03 else min(el, key=order)
        rear = None
        cand = [max([r for r in el if r is not front], key=lambda k: nose_abs(k, front, None))]
        # (10-26) no mirror pair (the shuttle's rear shows its engines, its outline 'not the front flipped'): an
        # elevation left over that is left–right symmetric as a front is (≥ 0.8) is the rear, not dropped
        left = [r for r in el if r is not front and r not in cand and r['lr'] >= 0.8]
        if left:
            rear = max(left, key=lambda r: r['lr'])
            if order(rear) < order(front):
                front, rear = rear, front
    else:
        cand, front, rear = [], (live[0] if live else None), None
    hs = min((hgt(r) for r in cand), default=0)
    ls = max((r['box'][2] - r['box'][0] for r in cand), default=0)
    # a plan seen nose-up: much taller than the side and as tall as the side is long (a sheet drawn at one scale —
    # without the second test the tall front of a ship drawn larger than its sides was taken for a plan)
    nose_up = lambda r: hs and hgt(r) > 1.6 * hs and abs(hgt(r) - ls) <= 0.25 * ls
    for r in [x for x in (front, rear) if x is not None]:
        if nose_up(r):
            r['kind'] = 'top'
    if front is not None and front['kind'] == 'top':
        front, rear = (rear, None) if rear is not None and rear['kind'] is None else (None, None)
    if rear is not None and rear['kind'] == 'top':
        rear = None
    for r in live:
        if r['kind'] is None and r not in cand and r is not front and r is not rear and nose_up(r) and r['lr'] >= 0.6:
            r['kind'] = 'top'                           # (the same for a view left over)
    # (11-24 user: by what is left, not by a size threshold — an AI sheet draws each view at its own scale) the
    # left–right symmetric views left over once the front and the side are known: one that shares the elevations'
    # height (as near the front's as the side's, ×1.25) is the rear when none is yet; the one sharing it least is
    # the plan when none is yet
    if front is not None and cand:
        rest_ = [r for r in live if r['kind'] is None and r not in cand and r is not front and r is not rear and r['lr'] >= 0.6]
        dev = lambda r: abs(np.log(max(hgt(r), 1) / max(hgt(front), 1)))
        lim = min(dev(c) for c in cand) + np.log(1.25)
        elev_ = [r for r in rest_ if dev(r) <= lim]
        if rear is None and elev_:
            rear = max(elev_, key=lambda r: r['lr'])
        plan_ = [r for r in rest_ if r is not rear and r not in elev_]
        if plan_ and not any(r['kind'] == 'top' for r in regions):
            max(plan_, key=dev)['kind'] = 'top'
    if front is not None:
        front['kind'] = 'front'
    if rear is not None:
        rear['kind'] = 'rear'
    side = None
    for r in cand:
        nose_dir(r, im, front, rear)
    if cand:
        # the side used is the one whose nose points left; of two sure ones the surer, of none the larger
        left = [r for r in cand if not r['bow_right'] and not r['nose_by'].startswith('unsure')]
        side = max(left, key=lambda r: abs(r['nose_score'])) if left else max(cand, key=lambda r: r['mask'].sum())
        side['kind'] = 'side'
        for r in cand:
            if r is not side:
                r['kind'] = 'side_mirror'
    res = {'sheet': src, 'size': [W, H], 'mask': minfo, 'side_pair_iou': round(float(best), 3) if best >= 0 else None,
           'shared_height': h_ref,
           'regions': [dict({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith('_') and k != 'mask'}, index=i)
                       for i, r in enumerate(regions)]}
    pick = {r['kind']: r['box'] for r in regions if r['kind'] in ('front', 'side', 'rear', 'side_mirror', 'top')}
    res['views'] = pick
    res['side_flip'] = bool(side is not None and side.get('bow_right', False))   # the 90° view wants the nose LEFT
    res['side_nose'] = None if side is None else side.get('nose_by')
    missing = [k for k in ('front', 'side') if k not in pick]
    # (10-29 user: one picture must make an asset too) a sheet of one object is the front alone — a run of its own
    # (make_asset, 10-16); with more objects on it a missing side is a panel the detection lost and stops the run
    if missing == ['side'] and len(regions) == 1:
        missing = []
    if missing:
        res['problem'] = f'no {" and no ".join(missing)} view found — check the sheet or give the boxes by hand'
    json.dump(res, open(out, 'w'), indent=1, ensure_ascii=False)
    if os.environ.get('PANEL_PREVIEW') == '1':
        write_mask_preview(img, regions, os.path.splitext(prev)[0] + '_mask.png')
    # (11-23 user) drawn as a person sees the sheet: its alpha over black — the colours a background tool left under
    # alpha ≈ 0 were shown as a pastel smear
    pv_ = Image.open(src)
    if pv_.mode in ('RGBA', 'LA') or (pv_.mode == 'P' and 'transparency' in pv_.info):
        pv = Image.new('RGB', pv_.size, (0, 0, 0))
        pv.paste(pv_.convert('RGBA'), mask=pv_.convert('RGBA').getchannel('A'))
    else:
        pv = pv_.convert('RGB')
    d = ImageDraw.Draw(pv)
    font = label_font(26)
    col = {'front': (220, 40, 40), 'side': (40, 160, 40), 'rear': (40, 90, 220), 'side_mirror': (120, 120, 120),
           'top': (200, 140, 20), 'inset': (90, 90, 90), None: (160, 0, 160)}
    names = {'front': '정면', 'side': '측면(사용)', 'rear': '후면', 'side_mirror': '측면(거울)', 'top': '평면', 'inset': '확대(제외)', None: '?'}
    for i, r in enumerate(regions):
        x0, y0, x1, y1 = r['box']
        d.rectangle([x0, y0, x1, y1], outline=col[r['kind']], width=5)
        t = f'#{i} ' + names[r['kind']] + (((' ?앞(판단 보류)' if r.get('nose_by', '').startswith('unsure') else
                                              ' ▶앞(뒤집어 씀)' if r.get('bow_right') else ' ◀앞')) if r['kind'] == 'side' else '')
        d.text((x0 + 6, y0 + 4), t, fill=col[r['kind']], font=font)
    if missing:
        d.text((10, H - 40), '⚠ ' + res['problem'], fill=(255, 40, 40), font=font)
    pv.save(prev)
    print(f'[panels] mask {minfo}; {len(regions)} regions; views {pick}; side flip {res["side_flip"]}'
          + (f'; PROBLEM: {res["problem"]}' if missing else '') + f' → {out}', flush=True)
    return res


def draw_choice(src, auto, final, path):
    """(11-24 user: the preview showed the detection, not the boxes the run used) the sheet with the views the
    detection found (thin, '자동') beside the ones set by the person (thick, '확정'); one box where both agree.
    auto / final: {'views': {kind: [x0, y0, x1, y1]}, 'side_flip': bool} (final may hold 'files': views cut from
    a picture of their own — not drawn on the sheet)."""
    pv_ = Image.open(src)
    if pv_.mode in ('RGBA', 'LA') or (pv_.mode == 'P' and 'transparency' in pv_.info):
        pv = Image.new('RGB', pv_.size, (0, 0, 0))
        pv.paste(pv_.convert('RGBA'), mask=pv_.convert('RGBA').getchannel('A'))
    else:
        pv = pv_.convert('RGB')
    d = ImageDraw.Draw(pv)
    font = label_font(24)
    col = {'front': (220, 40, 40), 'side': (40, 160, 40), 'rear': (40, 90, 220), 'side_mirror': (120, 120, 120),
           'top': (200, 140, 20)}
    names = {'front': '정면', 'side': '측면', 'rear': '후면', 'side_mirror': '측면(거울)', 'top': '평면'}
    av, fv = (auto or {}).get('views', {}), (final or {}).get('views', {})
    own = set((final or {}).get('files') or {})
    for k in [k for k in names if k in av or k in fv]:
        a, f = av.get(k), (fv.get(k) if k not in own else None)
        if a is not None and f is not None and list(a) == list(f):
            d.rectangle(list(f), outline=col[k], width=6)
            d.text((f[0] + 6, f[1] + 4), f'{names[k]} (자동 = 확정)', fill=col[k], font=font)
            continue
        if a is not None:
            d.rectangle(list(a), outline=col[k], width=2)
            d.text((a[0] + 6, a[3] - 30), f'자동: {names[k]}', fill=col[k], font=font)
        if f is not None:
            d.rectangle(list(f), outline=col[k], width=6)
            d.text((f[0] + 6, f[1] + 4), f'확정: {names[k]}', fill=col[k], font=font)
        elif k in own:
            d.text((10, pv.height - 34 - 30 * len([x for x in own if x < k])), f'확정: {names[k]} — 다른 그림에서', fill=col[k], font=font)
    fa, ff = (auto or {}).get('side_flip'), (final or {}).get('side_flip')
    if fa is not None and ff is not None and bool(fa) != bool(ff):
        d.text((10, 10), f'측면 방향: 자동 {"뒤집음" if fa else "그대로"} → 확정 {"뒤집음" if ff else "그대로"}', fill=(255, 255, 255), font=font)
    pv.save(path)


if __name__ == '__main__':
    main(*sys.argv[1:4])
