"""The base colour painted per region of the 3D shape (11-01 user: the tower crane came out grey all over — no colour
at all —, the gantry one yellow all over — its railings, tyres, machinery and warning stripes gone; every texture
switch tried). Regions are decided on the surface, not in the pictures or per texel; a region is painted one colour,
roughness and metallic (10-29 user: the material regions painted again — the views' colours a reference only).
No learned component (runtime/envs/main/bin/python; bake.py, TEX_MODE=parts — the default since 11-01).

  1 observe  per face and drawn view: points on the face (its centre and three inside it) seen by the view (depth test,
             facing over 0.3) read on the original sheet. A point off the picture's object by a few pixels (a lattice
             member one or two pixels wide, a camera a little off) reads the nearest object pixel within TEX_SNAP_PX
             (3 at 1024) — the nearest inner one first (the outline's pixels are mixed with the background). Where
             views disagree, of the well-facing ones the one nearest the others (weighted; 11-01: "the darker one"
             took the dark gap between lattice members a camera a little off reads — the gantry speckled black;
             the highlights are the light step's)
  2 parts    stage 6's parts on the surface (the nearest stage-6 vertex; none — the surface's connected pieces)
  2' light   per view and part the drawing's light taken out (11-01: the wrecking ball, one dark metal, came out in ten
             greys — its highlight and shading painted as regions; the highlight sits on every view, so a view-wise
             rule could not drop it). The light multiplies the linear RGB: log luminance = the paint's own (per chroma
             group) + a quadratic of the face's normal in that view's camera, fitted robustly (Tukey: residuals over
             3 × TEX_SHADE_C (0.15) weigh nothing — a stripe of another paint is an outlier), + what that leaves as
             the median per cell of the camera-frame normal (a highlight); the linear RGB divided by that light over
             its mean, at most e^TEX_SHADE_MAX (1.1: × 3). TEX_UNSHADE=0: off
  2'' shadows each view's light found (light_of, on the regions — so after a first pass of 3–5) and the faces it sees
             whose way to that light the shape blocks (rays): cast shadows, which no normal explains — their darkening
             (the regions' shadowed against lit residuals, median) taken back when over 10 %, then 2'–5 again.
             TEX_SHADOWS=0: off
  3 colours  per part its observed faces' colours clustered (weighted k-means in Lab, k from 1 up to TEX_KMAX (10)
             until no more than TEX_TAIL (0.5 %) of the weight lies beyond TEX_DE / 2 of its centre — a "90 %
             within" rule lumped a stripe of 3 % and a corner of 2 % together; centres nearer than TEX_DE (12)
             merged) — a
             small region keeps its colour: no share threshold, no island merge (the gantry's stripes and railings);
             scattered highlights make a colour of their own that the next step's majority takes away
  4 labels   each observed face its part's nearest colour; a face whose neighbours hold another colour over
             TEX_MAJORITY (0.6) of their area takes it (three rounds: a speck goes, a stripe a few faces wide stays),
             and a run of one colour under TEX_SPECK (8) faces, or TEX_SPECK_SHARE (0.01 %) of its part's (the
             gantry's 826 k faces: 8 faces are specks of a pixel), takes its surroundings' (a highlight two or three faces
             big; a railing or a stripe is one run of many faces — the texel islands' merge cut those by size);
             a colour of one part lying as spots — 3 runs or more, none over 5 % of the part — whose hue and chroma
             (a, b within TEX_SHADE_AB (10)) and lightness (within TEX_SHADE_L (20)) are a heavier colour's of that
             part becomes it: one material weathered or lit unevenly (the wrecking ball's darker and lighter spots),
             where lightness alone could not tell a spot from a black paint (a black region lies in few large runs);
             and a part's chromatic colours (chroma 15 or more) within TEX_HUE_MERGE (25°) of hue of its widest
             chromatic colour become it — a rendered sheet's shade turns a yellow orange and brown, not by a factor
             (the gantry, after the light step: yellow 32 %, orange 11 %, brown 7 %, olive 4 %); the widest only, not
             a chain; greys and blacks untouched;
             an unseen face the colour of the nearest observed face of its part over the surface; a part no view saw,
             the colour nearest the generator's there
  5 palette  colours of all parts within TEX_MERGE (6) of each other made one (one paint, one colour)
  6 paint    a region's colour from its own faces' observations (the faces it held before spots and shades joined
             it: the lit yellow; lightness, a and b their medians); roughness from the region's gloss — each view's
             light found (the direction a diffuse model log(0.2 + max(n·l, 0)) fits best, 400 directions, the
             regions' paints apart) and the light its residual holds along the mirror direction (its bin medians
             against max(n·h, 0)^32 — a drawing's scratches and lines are not there; over the views; TEX_GLOSS_LO
             (0.1) matt, TEX_GLOSS_FULL (0.5) glossy; or the sky it mirrors, max(r·up, 0)², the larger — 3-2: the
             base colour loses a reflection as it loses the light, by the normal, and its strength is the gloss) — or
             the views' disagreement, whichever glossier; metallic for an unsaturated glossy region at any lightness;
             roughness from the views' lightness disagreement (glossy 0.12 … matt 0.7), metallic for a light, grey,
             glossy region (as T2); every texel its face's region; the UV islands' gutters padded
"""
import json
import os

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

DE = float(os.environ.get('TEX_DE', '12'))
KMAX = int(os.environ.get('TEX_KMAX', '10'))
TAIL = float(os.environ.get('TEX_TAIL', '0.005'))
SPECK = int(os.environ.get('TEX_SPECK', '8'))
SPECK_SHARE = float(os.environ.get('TEX_SPECK_SHARE', '1e-4'))
SHADE_L = float(os.environ.get('TEX_SHADE_L', '20'))
GLOSS_FULL = float(os.environ.get('TEX_GLOSS_FULL', '0.5'))
GLOSS_LO = float(os.environ.get('TEX_GLOSS_LO', '0.1'))
HUE_MERGE = float(os.environ.get('TEX_HUE_MERGE', '25'))
SHADE_AB = float(os.environ.get('TEX_SHADE_AB', '10'))
MAJ = float(os.environ.get('TEX_MAJORITY', '0.6'))
MERGE = float(os.environ.get('TEX_MERGE', '6'))
SNAP = float(os.environ.get('TEX_SNAP_PX', '3'))
UNSHADE = os.environ.get('TEX_UNSHADE', '1') == '1'
SHADOWS = os.environ.get('TEX_SHADOWS', '1') == '1'
SHADE_C = float(os.environ.get('TEX_SHADE_C', '0.15'))
SHADE_MAX = float(os.environ.get('TEX_SHADE_MAX', '1.1'))


def lab_of(rgb):
    """sRGB 0–1 [n, 3] → CIE Lab (OpenCV's float conversion)."""
    return cv2.cvtColor(np.ascontiguousarray(np.asarray(rgb, np.float32).reshape(-1, 1, 3)), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def rgb_of(lab):
    return np.clip(cv2.cvtColor(np.ascontiguousarray(np.asarray(lab, np.float32).reshape(-1, 1, 3)), cv2.COLOR_LAB2RGB).reshape(-1, 3), 0, 1)


# ---- 1 observe: the sheet's pixel for a point (CPU, per view) ----

def snap_maps(alpha, inner_px):
    """For every pixel of a view's sheet: (the nearest inner object pixel, its distance), (the nearest object pixel, its
    distance). inner = the object eroded by inner_px (its outline mixed with the background)."""
    obj = alpha > 0.5
    inner = ndimage.binary_erosion(obj, iterations=max(1, int(inner_px))) if obj.any() else obj
    out = []
    for m in (inner, obj):
        if m.any():
            d, (iy, ix) = ndimage.distance_transform_edt(~m, return_indices=True)
        else:
            d, iy, ix = np.full(m.shape, np.inf), np.zeros(m.shape, int), np.zeros(m.shape, int)
        out.append((iy, ix, d))
    return out


def read_points(src, maps, px, py, reach):
    """Colours (RGB 0–1) of the sheet at pixel positions (px, py) and whether each was read: the nearest inner object
    pixel within reach, else the nearest object pixel within reach, else none."""
    H, W = src.shape[:2]
    xi, yi = np.clip(np.round(px).astype(int), 0, W - 1), np.clip(np.round(py).astype(int), 0, H - 1)
    inside = (px >= -0.5) & (px < W - 0.5) & (py >= -0.5) & (py < H - 0.5)
    col = np.zeros((len(px), 3), np.float32)
    ok = np.zeros(len(px), bool)
    for iy, ix, d in maps:                                # inner first, then the outline
        take = inside & ~ok & (d[yi, xi] <= reach)
        col[take] = src[iy[yi[take], xi[take]], ix[yi[take], xi[take]], :3]
        ok |= take
    return col, ok


def face_colour(lab_v, w_v):
    """Per face from its views' colours [nV, nF, 3] (nan: not seen) and weights [nV, nF]: of the views facing it at
    least half as well as the best, the one nearest the others (the weighted medoid; with two, the better facing) →
    (Lab [nF, 3] nan unseen, weight [nF], lightness spread across the views [nF])."""
    nV, nF = w_v.shape
    seen = w_v > 0
    wmax = w_v.max(0)
    good = seen & (w_v >= 0.5 * wmax[None])
    X = np.nan_to_num(lab_v)
    gw = np.where(good, w_v, 0.0)
    cost = np.zeros((nV, nF))
    for j in range(nV):
        cost += gw[j][None] * np.linalg.norm(X - X[j][None], axis=-1)
    cost = np.where(good, cost - 1e-3 * w_v, np.inf)       # (a tie: the better facing)
    pick = cost.argmin(0)
    out = lab_v[pick, np.arange(nF)].astype(np.float64)
    out[~seen.any(0)] = np.nan
    Ls = np.where(seen, np.nan_to_num(lab_v[..., 0]), np.nan)
    import warnings
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)            # (an all-nan column: a face no view saw)
        spread = np.where(seen.sum(0) > 1, np.nanmax(Ls, 0) - np.nanmin(Ls, 0), 0.0)
    return out, wmax, np.nan_to_num(spread)


# ---- 2' the drawing's light (CPU) ----

def lin_of(lab):
    """Lab → linear RGB (0–1)."""
    srgb = rgb_of(np.nan_to_num(lab))
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def lab_lin(lin):
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)
    return lab_of(np.clip(srgb, 0, 1))


def unshade(lab, ncam, w, part, c=SHADE_C, cap=SHADE_MAX, iters=10):
    """One view's face colours lab [nF, 3] (nan unseen) with the faces' normals in its camera ncam [nF, 3] (towards
    the camera) → (the colours with the light taken out, per part the fitted span of the light as a factor).
    The light multiplies the linear RGB (a shaded yellow is a darker yellow, not a brown — fitted on L and a, b
    scaled, the gantry's yellow came out yellow, orange, brown and olive): log luminance = the paint's own (per chroma
    group) + the normal's quadratic + its leftover per normal cell; the linear RGB divided by that light."""
    out = lab.copy()
    seen = ~np.isnan(lab[:, 0])
    a, b = np.nan_to_num(lab[:, 1]), np.nan_to_num(lab[:, 2])
    chroma, hue = np.hypot(a, b), np.arctan2(b, a)
    group = np.where(chroma < 10, 0, 1 + (((hue + np.pi) / (2 * np.pi) * 8).astype(int) % 8))
    lin = lin_of(lab)
    Y = np.maximum(lin @ np.array([0.2126, 0.7152, 0.0722]), 1e-4)
    logY = np.log(Y)
    nx, ny, nz = ncam[:, 0], ncam[:, 1], ncam[:, 2]
    phi = np.stack([nx, ny, nz, nx * nx, ny * ny, nx * ny, nx * nz, ny * nz], 1)   # (nz² = 1 − nx² − ny²: out)
    cell = lambda q: (np.clip(((ncam[q, 0] + 1) / 2 * 10).astype(int), 0, 9) * 10
                      + np.clip(((ncam[q, 1] + 1) / 2 * 10).astype(int), 0, 9))
    spans = {}
    for p in np.unique(part[seen]):
        idx = np.nonzero(seen & (part == p))[0]
        if len(idx) < 60:
            continue
        gs, gcount = np.unique(group[idx], return_counts=True)
        gs = gs[gcount >= 20]
        use = idx[np.isin(group[idx], gs)]
        if len(use) < 60:
            continue
        G = (group[use][:, None] == gs[None]).astype(np.float64)
        X = np.concatenate([G, phi[use]], 1)
        y = logY[use]
        wt = np.maximum(w[use], 1e-6).astype(np.float64)
        rw = np.ones(len(use))
        for _ in range(iters):
            sw = np.sqrt(wt * rw)
            beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
            r = y - X @ beta
            rw = np.where(np.abs(r) < c * 3, (1 - (r / (c * 3)) ** 2) ** 2, 0.0)
        f = phi[idx] @ beta[len(gs):]
        fm = np.average(phi[use] @ beta[len(gs):], weights=wt * np.maximum(rw, 1e-6))
        # and what the quadratic leaves (a highlight is sharper than it): the inliers' residual, its median per cell
        # of the camera-frame normal (10 × 10 over nx, ny) where 15 faces hold it — the light depends on the normal
        # alone, a stripe of another paint is a minority in its cell
        inl = rw > 0
        cu, res = cell(use)[inl], r[inl]
        hl = np.zeros(100)
        for k_ in np.unique(cu):
            rk = res[cu == k_]
            if len(rk) >= 15:
                hl[k_] = np.median(rk)
        f = f + hl[cell(idx)]
        d = np.clip(f - fm, -cap, cap)
        out[idx] = lab_lin(np.clip(lin[idx] * np.exp(-d)[:, None], 0, 1))
        spans[int(p)] = round(float(np.exp(np.percentile(f, 95) - np.percentile(f, 5))), 2)
    return out, spans


def light_of(lab, ncam, w, part, n_dir=400, sample=20000, amb=0.2, seed=0):
    """One view's light: the direction l (its camera frame) for which log luminance = the paint's own (per `part` —
    the regions' labels: with one level per stage-6 part, a part's black and yellow paints threw the direction off) +
    b · log(amb + max(n·l, 0)) fits best (the least squares of its 90 % best fitted faces; 400 directions over the sphere, 20 k faces) → (l, b, the residual per
    face — nan unseen). What it leaves above is the gloss (a highlight is light a diffuse surface does not give back);
    the direction is the shadows' (cast_shadows)."""
    seen = ~np.isnan(lab[:, 0])
    Y = np.log(np.maximum(lin_of(lab) @ np.array([0.2126, 0.7152, 0.0722]), 1e-4))
    idx = np.nonzero(seen)[0]
    if len(idx) < 60:
        return None, 0.0, np.full(len(lab), np.nan)
    rng = np.random.default_rng(seed)
    sub = idx if len(idx) <= sample else rng.choice(idx, sample, replace=False, p=w[idx] / w[idx].sum())
    ps, pinv = np.unique(part[sub], return_inverse=True)
    G = np.eye(len(ps))[pinv]
    k = np.arange(n_dir) + 0.5                                   # (Fibonacci directions over the sphere)
    zz, th = 1 - 2 * k / n_dir, np.pi * (1 + 5 ** 0.5) * k
    D = np.stack([np.sqrt(1 - zz ** 2) * np.cos(th), np.sqrt(1 - zz ** 2) * np.sin(th), zz], 1)
    best = (np.inf, None, 0.0)
    for l in D:
        x = np.log(amb + np.clip(ncam[sub] @ l, 0, None))
        X = np.concatenate([G, x[:, None]], 1)
        beta = np.linalg.lstsq(X, Y[sub], rcond=None)[0]
        if beta[-1] <= 0:
            continue
        r = Y[sub] - X @ beta
        sc = np.sort(r * r)[:int(0.9 * len(r))].mean()        # (trimmed: the highlights out; a median let the
        #  directions that leave most faces in shadow — a constant — win)
        if sc < best[0]:
            best = (sc, l, beta[-1])
    if best[1] is None:
        return None, 0.0, np.full(len(lab), np.nan)
    l, b = best[1], best[2]
    x = np.log(amb + np.clip(ncam[idx] @ l, 0, None))
    pidx = np.searchsorted(ps, part[idx])
    off = np.zeros(len(ps))
    known = np.isin(part[idx], ps)
    r0 = Y[idx] - b * x
    for j in range(len(ps)):                                     # (each part's own level, by its median)
        m = known & (pidx == j)
        if m.any():
            off[j] = np.median(r0[m])
    res = np.full(len(lab), np.nan)
    res[idx] = np.where(known, r0 - off[np.clip(pidx, 0, len(ps) - 1)], np.nan)
    return l, float(b), res


def binned_slope(x, y, edges):
    """The slope of y's bin medians over x (bins by edges, 8 faces at least, 3 bins at least) — a drawing's texture
    is everywhere, the light it fits only where x is: nan where it cannot say."""
    bi = np.digitize(x, edges) - 1
    xs, ys, ws = [], [], []
    for q in range(len(edges) - 1):
        sel = bi == q
        if sel.sum() >= 8:
            xs.append(np.median(x[sel]))
            ys.append(np.median(y[sel]))
            ws.append(np.sqrt(sel.sum()))
    if len(xs) < 3 or max(xs) <= 0.2:
        return np.nan
    X = np.stack([np.ones(len(xs)), xs], 1)
    W = np.array(ws)
    return float(np.linalg.lstsq(X * W[:, None], np.array(ys) * W, rcond=None)[0][1])


def region_gloss(lab_v, ncam_v, lights, flab, k, amb=0.2, lobe=32, min_faces=60, ups=None):
    """Per region (label), over the views: how much light comes back as a mirror would — the residual of that view's
    diffuse fit (light l, b) against a specular lobe max(n·h, 0)^lobe (h halfway between the light and the camera)
    and (3-2, ups: the world's up in each camera) the sky the reflected view ray looks at, max(r·up, 0)²: the slopes
    of the residual's medians in bins of each (a highlight and a reflection are where those are; a drawing's
    scratches, lines and grime are everywhere — the p99 of the residual took those for gloss: a wrecking ball 99.6 %
    metal), the larger. lab_v [nV, nF, 3] before the light is taken out. → gloss [k] in log luminance (nan: no view
    held it)"""
    out = [[] for _ in range(k)]
    edges = np.array([0.0, 0.02, 0.08, 0.2, 0.4, 0.7, 1.01])
    for vi, (lab, ncam, lb) in enumerate(zip(lab_v, ncam_v, lights)):
        if lb[0] is None:
            continue
        l, b = lb
        h = l + np.array([0.0, 0.0, 1.0])
        h /= max(np.linalg.norm(h), 1e-9)
        seen = ~np.isnan(lab[:, 0]) & (flab >= 0)
        Y = np.log(np.maximum(lin_of(lab) @ np.array([0.2126, 0.7152, 0.0722]), 1e-4))
        r = Y - b * np.log(amb + np.clip(ncam @ l, 0, None))
        sp = np.clip(ncam @ h, 0, None) ** lobe
        sky = None
        if ups is not None and ups[vi] is not None:
            refl = 2 * ncam[:, 2:3] * ncam - np.array([0.0, 0.0, 1.0])      # (the view ray mirrored about the normal)
            sky = np.clip(refl @ ups[vi], 0, None) ** 2
        for j in np.unique(flab[seen]):
            m = seen & (flab == j)
            if m.sum() < min_faces:
                continue
            cs = [binned_slope(sp[m], r[m], edges)] + ([binned_slope(sky[m], r[m], edges)] if sky is not None else [])
            cs = [c for c in cs if not np.isnan(c)]
            if cs:
                out[j].append(max(max(cs), 0.0))
    return np.array([np.median(g) if g else np.nan for g in out])


def shadows(W, F, cen, nw_v, seen_v, light_w, eps):
    """Per view: the faces the view sees, lit side towards its light, whose way to the light the shape blocks — cast
    shadows (3-1; a shade by the normal is the diffuse fit's). nw_v [nV, nF, 3] the faces' normals towards each camera
    (world), light_w [nV] the light's world direction or None. → [nV] bool [nF]"""
    import cumesh
    from image_to_3d.mesh.bvh import BVH
    import torch
    bvh = BVH(torch.tensor(W, dtype=torch.float32, device='cuda'), torch.tensor(F, dtype=torch.int32, device='cuda'))
    out = []
    for nw, seen, L in zip(nw_v, seen_v, light_w):
        m = np.zeros(len(F), bool)
        if L is not None:
            q = np.nonzero(seen & ((nw @ L) > 0.05))[0]
            if len(q):
                o = cen[q] + eps * nw[q]
                _, fid, _ = bvh.ray_trace(torch.tensor(o, dtype=torch.float32, device='cuda'),
                                          torch.tensor(np.tile(L, (len(q), 1)), dtype=torch.float32, device='cuda'))
                m[q] = fid.cpu().numpy() >= 0
        out.append(m)
    return out


def unshadow(lab_v, ncam_v, lights, flab, occ_v, amb=0.2, cap=SHADE_MAX):
    """Per view the cast shadow's darkening (the median over the regions — 20 shadowed and 20 lit faces each at
    least — of their residuals' median difference, under the diffuse fit) taken back from the shadowed faces' linear
    RGB, when it darkens by over 10 % (at most e^cap). → (lab_v corrected, the factors per view)"""
    out, rec = lab_v.copy(), []
    for vi, (lab, ncam, lb, occ) in enumerate(zip(lab_v, ncam_v, lights, occ_v)):
        if lb[0] is None or not occ.any():
            rec.append(None)
            continue
        l, b = lb
        Y = np.log(np.maximum(lin_of(lab) @ np.array([0.2126, 0.7152, 0.0722]), 1e-4))
        x = ncam @ l
        r = Y - b * np.log(amb + np.clip(x, 0, None))
        seen = ~np.isnan(lab[:, 0]) & (flab >= 0)
        lit = seen & ~occ & (x > 0.05)
        ds, ws = [], []
        for j in np.unique(flab[seen & occ]):
            a_, c_ = occ & seen & (flab == j), lit & (flab == j)
            if a_.sum() >= 20 and c_.sum() >= 20:
                ds.append(np.median(r[a_]) - np.median(r[c_]))
                ws.append(np.sqrt(min(a_.sum(), c_.sum())))
        if not ds:
            rec.append(None)
            continue
        o = np.argsort(ds)
        cw = np.cumsum(np.array(ws)[o]) / np.sum(ws)
        d = float(np.array(ds)[o][np.searchsorted(cw, 0.5)])
        rec.append(round(d, 3))
        if d < np.log(0.9):
            q = occ & seen
            out[vi][q] = lab_lin(np.clip(lin_of(lab[q]) * np.exp(min(-d, cap)), 0, 1))
    return out, rec


def material(col, rough_spread, gloss, lo=GLOSS_LO, hi=GLOSS_FULL):
    """Roughness and metallic per region: the gloss (the lobe's light over GLOSS_LO (0.1) up to GLOSS_FULL (0.5):
    glossy) or the views' disagreement, whichever glossier; metallic for an
    unsaturated glossy region at any lightness (11-01: "light, grey and glossy" left a wrecking ball's dark steel at 0;
    a black gloss may be paint — the settings' 금속성 강도 scales it)."""
    g = np.clip((np.nan_to_num(gloss, nan=0.0) - lo) / max(hi - lo, 1e-6), 0, 1)
    rough = np.minimum(rough_spread, np.clip(0.7 - 0.58 * g, 0.12, 0.7))
    chroma = np.linalg.norm(col[:, 1:], axis=1)
    return rough.astype(np.float32), ((chroma < 10) & (rough < 0.35)).astype(np.float32)


# ---- 3–5 colours, labels, palette (CPU) ----

def kmeans(X, w, k, iters=40, seed=0):
    """Weighted k-means (k-means++ start, fixed seed) → (centres [k, 3], label per row)."""
    rng = np.random.default_rng(seed)
    p = w / w.sum()
    C = [X[rng.choice(len(X), p=p)]]
    for _ in range(1, k):
        d2 = ((X[:, None] - np.array(C)[None]) ** 2).sum(-1).min(1) * w
        if d2.sum() <= 0:
            break
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    C = np.array(C, np.float64)
    for _ in range(iters):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        Cn = np.array([np.average(X[lab == j], 0, w[lab == j]) if (lab == j).any() else C[j] for j in range(len(C))])
        if np.allclose(Cn, C, atol=1e-3):
            break
        C = Cn
    return C, ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)


def merge_close(C, wts, de):
    """Centres nearer than de joined (weighted means, the heaviest first) → (centres, old → new index)."""
    order = np.argsort(-wts)
    keep, sums, ws, mapping = [], [], [], np.zeros(len(C), int)
    for i in order:
        d = [np.linalg.norm(C[i] - (s / w_)) for s, w_ in zip(sums, ws)]
        j = int(np.argmin(d)) if d else -1
        if d and d[j] < de:
            sums[j] = sums[j] + C[i] * wts[i]
            ws[j] += wts[i]
            mapping[i] = j
        else:
            keep.append(i)
            sums.append(C[i] * wts[i])
            ws.append(wts[i])
            mapping[i] = len(keep) - 1
    return np.array([s / max(w_, 1e-12) for s, w_ in zip(sums, ws)]), mapping


def part_colours(X, w, de=DE, kmax=KMAX, cap=20000, seed=0, tail=TAIL):
    """One part's colours: k from 1 up until no more than `tail` of the weight lies beyond de / 2 of its centre (at
    most kmax), centres nearer than de merged. (Split at de itself, two colours 13 apart shared a centre between them —
    a dark weathering spot went with a black paint.) → centres [k, 3]"""
    if len(X) > cap:                                     # (a large part: a weighted sample of its faces)
        idx = np.random.default_rng(seed).choice(len(X), cap, replace=False, p=w / w.sum())
        X, w = X[idx], np.ones(cap)
    best = None
    for k in range(1, min(kmax, len(X)) + 1):
        C, lab = kmeans(X, w, k, seed=seed)
        best = C
        if w[np.linalg.norm(X - C[lab], axis=1) > de / 2].sum() <= tail * w.sum():
            break
    wts = np.array([w[((X[:, None] - best[None]) ** 2).sum(-1).argmin(1) == j].sum() for j in range(len(best))])
    keep = wts > 0
    return merge_close(best[keep], wts[keep], de)[0]


def face_adjacency(F, V=None):
    """Edge-adjacent face pairs (vertices merged by position when V is given: a UV seam is no edge)."""
    F = np.asarray(F, np.int64)
    if V is not None:
        V = np.asarray(V, np.float64)
        q = np.round(V / max(float(np.ptp(V, 0).max()), 1e-12) * 2 ** 22).astype(np.int64)
        F = np.unique(q, axis=0, return_inverse=True)[1].reshape(-1)[F]
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    fid = np.tile(np.arange(len(F)), 3)
    o = np.lexsort((e[:, 1], e[:, 0]))
    e, fid = e[o], fid[o]
    same = (e[1:] == e[:-1]).all(1)
    return np.stack([fid[:-1][same], fid[1:][same]], 1)


def smooth_labels(lab, part, adj, area, rounds=3, share=MAJ):
    """A face whose neighbours (edge-adjacent, the same part) hold one other label over `share` of their area takes it."""
    lab = lab.copy()
    a_, b_ = adj[:, 0], adj[:, 1]
    same = part[a_] == part[b_]
    a_, b_ = a_[same], b_[same]
    for _ in range(rounds):
        ok = (lab[a_] >= 0) & (lab[b_] >= 0)
        src = np.concatenate([a_[ok], b_[ok]])
        nb = np.concatenate([b_[ok], a_[ok]])
        key = src * (lab.max() + 1) + lab[nb]
        uk, inv = np.unique(key, return_inverse=True)
        s = np.bincount(inv, weights=area[nb])
        f_, l_ = uk // (lab.max() + 1), uk % (lab.max() + 1)
        tot = np.bincount(f_, weights=s, minlength=len(lab))
        o = np.lexsort((-s, f_))
        first = np.ones(len(o), bool)
        first[1:] = f_[o][1:] != f_[o][:-1]
        top_f, top_l, top_s = f_[o][first], l_[o][first], s[o][first]
        change = (top_l != lab[top_f]) & (top_s > share * tot[top_f])
        if not change.any():
            break
        lab[top_f[change]] = top_l[change]
    return lab


def drop_specks(lab, part, adj, area, speck=SPECK, share=SPECK_SHARE):
    """A run of one label (edge-adjacent faces of one part) under `speck` faces, or `share` of its part's faces, takes the
    label its border holds most."""
    from scipy.sparse.csgraph import connected_components
    lab = lab.copy()
    n = len(lab)
    a_, b_ = adj[:, 0], adj[:, 1]
    same = (part[a_] == part[b_]) & (lab[a_] == lab[b_]) & (lab[a_] >= 0)
    _, run = connected_components(coo_matrix((np.ones(int(same.sum())), (a_[same], b_[same])), shape=(n, n)), directed=False)
    size = np.bincount(run, minlength=run.max() + 1)
    pn = np.bincount(part)
    small = (size[run] < np.maximum(speck, share * pn[part])) & (lab >= 0)
    if not small.any():
        return lab
    # the border: neighbours of a small run's faces in the same part, not in that run, labelled
    bd = (part[a_] == part[b_]) & (run[a_] != run[b_])
    src = np.concatenate([a_[bd], b_[bd]])
    nb = np.concatenate([b_[bd], a_[bd]])
    keep = small[src] & (lab[nb] >= 0) & ~small[nb]
    src, nb = src[keep], nb[keep]
    if not len(src):
        return lab
    base = lab.max() + 1
    key = run[src] * base + lab[nb]
    uk, inv = np.unique(key, return_inverse=True)
    s = np.bincount(inv, weights=area[nb])
    r_, l_ = uk // base, uk % base
    o = np.lexsort((-s, r_))
    first = np.ones(len(o), bool)
    first[1:] = r_[o][1:] != r_[o][:-1]
    to = dict(zip(r_[o][first], l_[o][first]))
    f = np.nonzero(small)[0]
    has = np.array([run[i] in to for i in f])
    lab[f[has]] = [to[run[i]] for i in f[has]]
    return lab


def merge_spots(lab, part, adj, area, pal, dl=SHADE_L, dab=SHADE_AB, runs_min=3, run_share=0.05):
    """A colour of a part lying as spots (runs_min runs or more, none over run_share of the part's faces) whose hue,
    chroma and lightness are near a heavier colour of that part (a, b within dab, L within dl) becomes that colour."""
    from scipy.sparse.csgraph import connected_components
    lab = lab.copy()
    n = len(lab)
    a_, b_ = adj[:, 0], adj[:, 1]
    same = (part[a_] == part[b_]) & (lab[a_] == lab[b_]) & (lab[a_] >= 0)
    _, run = connected_components(coo_matrix((np.ones(int(same.sum())), (a_[same], b_[same])), shape=(n, n)), directed=False)
    for p in np.unique(part):
        fp = np.nonzero((part == p) & (lab >= 0))[0]
        if not len(fp):
            continue
        labs, cnt = np.unique(lab[fp], return_counts=True)
        wts = np.bincount(lab[fp], weights=area[fp], minlength=len(pal))
        for l_ in labs[np.argsort(wts[labs])]:                  # the lightest first
            f_ = fp[lab[fp] == l_]
            if not len(f_):
                continue
            rs, rc = np.unique(run[f_], return_counts=True)
            if len(rs) < runs_min or rc.max() > run_share * len(fp):
                continue
            near = [m for m in labs if m != l_ and wts[m] > wts[l_] and abs(pal[m, 0] - pal[l_, 0]) < dl
                    and np.linalg.norm(pal[m, 1:] - pal[l_, 1:]) < dab]
            if near:
                to = max(near, key=lambda m: wts[m])
                lab[f_] = to
                wts[to] += wts[l_]
                wts[l_] = 0
    return lab


def merge_hues(lab, part, area, pal, deg=HUE_MERGE, cmin=15.0):
    """Per part: its chromatic colours (chroma ≥ cmin) within deg of hue of its widest chromatic colour become it."""
    lab = lab.copy()
    ch = np.hypot(pal[:, 1], pal[:, 2])
    hue = np.degrees(np.arctan2(pal[:, 2], pal[:, 1]))
    for p in np.unique(part):
        fp = np.nonzero((part == p) & (lab >= 0))[0]
        if not len(fp):
            continue
        wts = np.bincount(lab[fp], weights=area[fp], minlength=len(pal))
        chrom = np.nonzero((wts > 0) & (ch >= cmin))[0]
        if len(chrom) < 2:
            continue
        top = chrom[np.argmax(wts[chrom])]
        dh = np.abs((hue[chrom] - hue[top] + 180) % 360 - 180)
        for m in chrom[(dh < deg) & (chrom != top)]:
            lab[fp[lab[fp] == m]] = top
    return lab


def fill_unseen(lab, part, adj, cen):
    """Unseen faces (−1) the label of the nearest labelled face of their part, along the surface (edge-adjacent face
    centres). → labels (−1 where a part has none)"""
    seen = np.nonzero(lab >= 0)[0]
    if not len(seen) or (lab >= 0).all():
        return lab
    a_, b_ = adj[:, 0], adj[:, 1]
    same = part[a_] == part[b_]
    a_, b_ = a_[same], b_[same]
    n = len(lab)
    w = np.linalg.norm(cen[a_] - cen[b_], axis=1) + 1e-12
    # one source node joined to every labelled face: one Dijkstra gives each face its nearest labelled one
    G = coo_matrix((np.concatenate([w, w, np.full(len(seen), 1e-12)]),
                    (np.concatenate([a_, b_, np.full(len(seen), n)]), np.concatenate([b_, a_, seen]))), shape=(n + 1, n + 1)).tocsr()
    d, pred = dijkstra(G, indices=n, return_predecessors=True)
    out = lab.copy()
    todo = np.nonzero((lab < 0) & np.isfinite(d[:n]))[0]
    for f in todo[np.argsort(d[todo])]:                  # nearer first: a predecessor is labelled before its successors
        out[f] = out[pred[f]]
    return out


def regions(fobs, fw, fspread, farea, adj, part, cen, gen_lab=None, de=DE, merge=MERGE):
    """The core (no GPU): per-face observations → (face label [nF], palette Lab [k, 3], roughness [k], metallic [k],
    record). fobs nan where no view saw the face; gen_lab the generator's colour per face (for parts no view saw)."""
    nF = len(fobs)
    seen = ~np.isnan(fobs[:, 0])
    pal, plist, flab = [], [], np.full(nF, -1)
    for p in np.unique(part):
        fp = np.nonzero((part == p) & seen)[0]
        if not len(fp):
            continue
        C = part_colours(fobs[fp], np.maximum(fw[fp] * farea[fp], 1e-12), de)
        base = len(pal)
        pal.extend(C)
        plist.extend([p] * len(C))
        flab[fp] = base + ((fobs[fp][:, None] - C[None]) ** 2).sum(-1).argmin(1)
    pal = np.array(pal, np.float64).reshape(-1, 3)
    flab = smooth_labels(flab, part, adj, farea)
    flab = drop_specks(flab, part, adj, farea)
    own = flab.copy()                                         # (each face's colour before the spots and hues joined)
    if len(pal):
        flab = merge_spots(flab, part, adj, farea, pal)
        flab = merge_hues(flab, part, farea, pal)
    flab = fill_unseen(flab, part, adj, cen)
    # a part no view saw: the colour nearest the generator's there (or, without it, the surface's main colour)
    rest = flab < 0
    if rest.any():
        if not len(pal):
            g = np.nanmedian(gen_lab, 0) if gen_lab is not None else np.array([60.0, 0.0, 0.0])
            pal = g[None].astype(np.float64)
        for p in np.unique(part[rest]):
            fp = np.nonzero(rest & (part == p))[0]
            g = np.nanmedian(gen_lab[fp], 0) if gen_lab is not None else pal[0]
            flab[fp] = int(np.linalg.norm(pal - g[None], axis=1).argmin())
    # one paint, one colour: the palette's near colours made one (by area)
    used = np.bincount(flab, weights=farea, minlength=len(pal))
    merged, mp = merge_close(pal, np.maximum(used, 1e-12), merge)
    flab = mp[flab]
    live = np.unique(flab)                                    # (colours no face kept — a highlight's — out)
    merged = merged[live]
    flab = np.searchsorted(live, flab)
    om = np.where(own >= 0, mp[np.maximum(own, 0)], -1)
    own_m = np.where(np.isin(om, live), np.searchsorted(live, om), -1)
    k = len(merged)
    # each colour from its faces' observations: lightness, a and b their medians (the highlights are the light step's)
    col = merged.copy()
    rough = np.full(k, 0.5)
    for j in range(k):
        fj = np.nonzero((flab == j) & seen)[0]
        if not len(fj):
            continue
        # (the faces of the colour it was before the spots and the shades joined it, where it keeps any: the lit
        # yellow, not the orange shade averaged in)
        mine = fj[own_m[fj] == j]
        if len(mine):
            fj = mine
        wj = farea[fj]
        o = np.argsort(fobs[fj, 0])
        L = fobs[fj, 0][o][np.searchsorted(np.cumsum(wj[o]) / wj.sum(), 0.5)]
        ab = [np.median(fobs[fj, c]) for c in (1, 2)]
        col[j] = [L, ab[0], ab[1]]
        gl = np.clip(np.average(fspread[fj], weights=wj) / 30, 0, 1)
        rough[j] = float(np.clip(0.7 - 0.58 * gl, 0.12, 0.7))
    rough, metal = material(col, rough, np.full(k, np.nan))         # (the gloss: paint() gives it, after the labels)
    share = np.bincount(flab, weights=farea, minlength=k) / max(farea.sum(), 1e-12)
    rec = dict(parts=int(len(np.unique(part))), part_colours=len(pal), colours=k, seen_faces=round(float(seen.mean()), 3),
               palette=['#' + ''.join(f'{int(round(v * 255)):02x}' for v in c) + f' {s:.1%}' for c, s in zip(rgb_of(col), share)])
    return flab, col, rough, metal.astype(np.float32), rec


# ---- 2 parts on the surface ----

def face_parts(V_gen, F, shape_pt):
    """Per face: stage 6's part (the nearest stage-6 vertex to the face's centre; shape_pt's sibling shape_parts.npz),
    else the surface's connected piece."""
    from scipy.spatial import cKDTree
    cen = np.asarray(V_gen, np.float64)[np.asarray(F)].mean(1)
    sp = os.path.join(os.path.dirname(shape_pt or ''), 'shape_parts.npz')
    if shape_pt and os.path.exists(shape_pt) and os.path.exists(sp):
        import torch
        Vs = torch.load(shape_pt, weights_only=False)['vertices'].float().numpy()
        vp = np.load(sp)['vpart'].astype(np.int64)
        if len(vp) == len(Vs):
            return vp[cKDTree(Vs).query(cen, workers=-1)[1]], 'stage 6 parts'
    adj = face_adjacency(F, V_gen)
    n = len(F)
    G = coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(n, n))
    from scipy.sparse.csgraph import connected_components
    return connected_components(G, directed=False)[1], 'connected pieces'


# ---- the whole (GPU: the views' depth and the texel raster) ----

def paint(gen, uv, verts_glb, faces, normals_glb, views_dir, shape_pt=None, master=None):
    """gen uint8 [H, W, 3] (the generator's bake) → (base colour uint8 [H, W, 3], (roughness, metallic) float [H, W],
    record) — bake.py's TEX_MODE=parts.

    master (11-02 user): dict(V the dense master's vertices in the generator's frame, F, gen_rgb its faces' generator
    colour 0–1, cov / fid the texels' master faces — high_low.texels —, cache a file or None) → the regions decided
    on the master's faces (once: the cache keeps them for the next LOD) and each texel its master face's region. Without
    it the regions are this mesh's own faces' (a cut mesh's large triangles one colour each)."""
    from image_to_3d.output import texture_color as TC
    H, W = gen.shape[:2]
    if master is None:
        G = np.asarray(verts_glb, np.float64)
        V_gen = np.stack([G[:, 0], -G[:, 2], G[:, 1]], 1)        # (to_glb's (x, z, −y) back to the generator's)
        F = np.asarray(faces, np.int64)
        dr, rast, ft = TC._uv_raster(uv, F, H, W)
        cov = (rast[0, ..., 3] > 0).cpu().numpy()
        tid = (rast[0, ..., 3].long() - 1).cpu().numpy()[cov]
        # the generator's colour per face (for a part no view saw)
        gl = lab_of(gen[cov].astype(np.float32) / 255)
        gsum = np.zeros((len(F), 3))
        np.add.at(gsum, tid, gl)
        gcnt = np.bincount(tid, minlength=len(F))
        gen_lab = np.where(gcnt[:, None] > 0, gsum / np.maximum(gcnt, 1)[:, None], np.nan)
        flab, col, rough_k, metal_k, rec = paint_faces(V_gen, F, views_dir, shape_pt, gen_lab)
    else:
        cov, tid = master['cov'], master['fid']
        got = load_cache(master.get('cache'), master['key'])
        if got is None:
            flab, col, rough_k, metal_k, rec = paint_faces(np.asarray(master['V'], np.float64), np.asarray(master['F'], np.int64),
                                                           views_dir, shape_pt, lab_of(np.asarray(master['gen_rgb'], np.float32)))
            save_cache(master.get('cache'), master['key'], flab, col, rough_k, metal_k, rec)
        else:
            flab, col, rough_k, metal_k, rec = got
            print(f'[texture] parts: the master\'s regions from {master["cache"]}', flush=True)
        rec = dict(rec, painted_on='master', master_faces=int(len(master['F'])))
    out = np.zeros((H, W, 3), np.uint8)
    out[cov] = (rgb_of(col)[flab[tid]] * 255).round().astype(np.uint8)
    rough = np.full((H, W), 0.5, np.float32)
    metal = np.zeros((H, W), np.float32)
    rough[cov], metal[cov] = rough_k[flab[tid]], metal_k[flab[tid]]
    if (~cov).any():                                             # the gutters padded with the nearest covered texel
        _, (iy, ix) = ndimage.distance_transform_edt(~cov, return_indices=True)
        out[~cov] = out[iy[~cov], ix[~cov]]
        rough[~cov] = rough[iy[~cov], ix[~cov]]
        metal[~cov] = metal[iy[~cov], ix[~cov]]
    return out, (rough, metal), rec


def load_cache(path, key):
    """(flab, col, rough, metal, record) a run before left for this key, or None."""
    if not path or not os.path.exists(path):
        return None
    try:
        z = np.load(path, allow_pickle=False)
        if str(z['key']) != key:
            return None
        return z['flab'], z['col'], z['rough'], z['metal'], json.loads(str(z['rec']))
    except Exception:
        return None


def save_cache(path, key, flab, col, rough, metal, rec):
    if path:
        np.savez(path, key=key, flab=flab, col=col, rough=rough, metal=metal, rec=json.dumps(rec, ensure_ascii=False))


def paint_faces(V_gen, F, views_dir, shape_pt, gen_lab):
    """The regions on a mesh's faces (V_gen the generator's frame): (face label [nF], palette Lab [k, 3], roughness [k],
    metallic [k], record). gen_lab the generator's colour per face (Lab, nan none)."""
    import torch
    from image_to_3d.output import texture_color as TC
    from image_to_3d.output import texture_regions as TR
    from image_to_3d.repair import zoom_check as ZC
    nF = len(F)
    Wv = np.stack([V_gen[:, 0], -V_gen[:, 2], V_gen[:, 1]], 1)   # the cameras' world (zoom_check.render's)
    fn = np.cross(Wv[F[:, 1]] - Wv[F[:, 0]], Wv[F[:, 2]] - Wv[F[:, 0]])
    farea = np.linalg.norm(fn, axis=1) / 2
    fn /= np.maximum(2 * farea, 1e-20)[:, None]
    bary = np.array([[1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    pts = np.einsum('kj,fjd->fkd', bary, Wv[F])                  # [nF, 4, 3]
    tol = 0.004 * float(np.ptp(V_gen, 0).max())
    views, fov = TC._views(views_dir, mirror=True)
    f_ = 1.0 / np.tan(fov / 2)
    nV = len(views)
    lab_v = np.full((nV, nF, 3), np.nan, np.float32)
    w_v = np.zeros((nV, nF), np.float32)
    n_v = np.zeros((nV, nF, 3), np.float32)              # (the faces' normals in each view's camera, towards it)
    rec = dict(views={})
    for vi, (name, src, c2w, S, off, placed) in enumerate(views):
        hs, ws = src.shape[:2]
        src = src.copy()
        bg = src[..., :3][src[..., 3] < 0.5]
        if len(bg) > 100 and np.median(bg[:, 1]) > 1.5 * max(np.median(bg[:, 0]), np.median(bg[:, 2])) + 0.05:
            src[..., 1] = np.minimum(src[..., 1], np.maximum(src[..., 0], src[..., 2]))   # (a green screen's spill)
        maps = snap_maps(src[..., 3], max(2, ws // 300))
        reach = SNAP * ws / 1024
        rend, dep, _ = ZC.render(V_gen, F, c2w, fov, S)
        pic_a = np.asarray(Image.open(os.path.join(views_dir, name)).convert('RGBA'))[..., 3] > 127
        iou, sc, tx, ty = TR.align(rend >= 0, pic_a, S)
        w2c = np.linalg.inv(c2w)
        cam = c2w[:3, 3]
        P = pts.reshape(-1, 3)
        c = P @ w2c[:3, :3].T + w2c[:3, 3]
        wz = -c[:, 2]
        x, y = f_ * c[:, 0] / wz, f_ * c[:, 1] / wz
        col_, row_ = (x + 1) / 2 * S, (1 - y) / 2 * S
        ci, ri = np.clip(col_.astype(int), 0, S - 1), np.clip(row_.astype(int), 0, S - 1)
        facing = np.abs((np.repeat(fn, 4, 0) * (cam[None] - P)).sum(1) / np.maximum(np.linalg.norm(cam[None] - P, axis=1), 1e-12))
        vis = (np.abs(x) < 1) & (np.abs(y) < 1) & (wz > 0) & (np.abs(wz - dep[ri, ci]) <= tol) & (facing > 0.3)
        ca, ra = (col_ - S / 2) * sc + S / 2 + tx, (row_ - S / 2) * sc + S / 2 + ty
        px, py = (ca - off[0]) * (ws / placed[0]) - 0.5, (ra - off[1]) * (hs / placed[1]) - 0.5
        rgb, ok = read_points(src, maps, px, py, reach)
        ok &= vis
        lab = np.full((len(P), 3), np.nan, np.float32)
        if ok.any():
            lab[ok] = lab_of(rgb[ok])
        lab = lab.reshape(nF, 4, 3)
        okf = ok.reshape(nF, 4)
        cnt = okf.sum(1)
        with np.errstate(all='ignore'):
            lab_v[vi] = np.where(cnt[:, None] > 0, np.nansum(lab, 1) / np.maximum(cnt, 1)[:, None], np.nan)
        w_v[vi] = np.where(cnt > 0, (facing.reshape(nF, 4) * okf).sum(1) / np.maximum(cnt, 1), 0) ** 2 * (cnt / 4)
        nc = fn @ w2c[:3, :3].T
        n_v[vi] = nc * np.where(nc[:, 2:3] < 0, -1.0, 1.0)  # (the camera looks down −z: towards it is +z)
        own = maps[1][2][np.clip(np.round(py).astype(int), 0, hs - 1), np.clip(np.round(px).astype(int), 0, ws - 1)] == 0
        rec['views'][name] = dict(align=dict(iou=round(iou, 3), scale=round(sc, 3), shift_px=[round(tx, 1), round(ty, 1)]),
                                  faces=int((cnt > 0).sum()),
                                  read_off_the_object=int((ok & ~own).sum()))
        torch.cuda.empty_cache()
    part, how = face_parts(V_gen, F, shape_pt)
    lab_raw = lab_v.copy()                                       # (the light kept: the gloss and the shadows read it)
    if UNSHADE:
        rec['light_span'] = {}
        for vi in range(nV):
            lab_v[vi], sp_ = unshade(lab_v[vi], n_v[vi], w_v[vi], part)
            rec['light_span'][views[vi][0]] = sp_
    fobs, fw, fspread = face_colour(lab_v, w_v)
    adj = face_adjacency(F, V_gen)
    flab, col, rough_k, metal_k, r2 = regions(fobs, fw, fspread, farea, adj, part, pts[:, 0], gen_lab)
    # each view's light, its paints the regions' (before the light is taken out): its direction, for the gloss and
    # the shadows
    lights = [light_of(lab_raw[vi], n_v[vi], w_v[vi], flab)[:2] for vi in range(nV)]
    rec['light_dir_camera'] = {views[vi][0]: (None if lb[0] is None else [round(float(x), 3) for x in lb[0]])
                               for vi, lb in enumerate(lights)}
    Rv = [views[vi][2][:3, :3] for vi in range(nV)]
    ups = [R.T @ np.array([0.0, 0.0, 1.0]) for R in Rv]               # (the world's up — W's z — in each camera)
    if SHADOWS:
        # (3-1) cast shadows: the faces each view sees whose way to its light the shape blocks, darkened by that view's
        # shadow factor in the regions both sides hold — taken back, and the colours and regions made again
        nw_v = np.stack([n_v[vi] @ Rv[vi].T for vi in range(nV)])
        seen_v = [~np.isnan(lab_raw[vi][:, 0]) for vi in range(nV)]
        lw = [None if lights[vi][0] is None else Rv[vi] @ lights[vi][0] for vi in range(nV)]
        occ = shadows(Wv, F, pts[:, 0], nw_v, seen_v, lw, 1e-3 * float(np.ptp(Wv, 0).max()))
        lab_raw, fac = unshadow(lab_raw, n_v, lights, flab, occ)
        rec['cast_shadow'] = {views[vi][0]: dict(faces=int(occ[vi].sum()), log_darkening=fac[vi]) for vi in range(nV)}
        if any(f_ is not None and f_ < np.log(0.9) for f_ in fac):
            lab_v = lab_raw.copy()
            if UNSHADE:
                for vi in range(nV):
                    lab_v[vi] = unshade(lab_v[vi], n_v[vi], w_v[vi], part)[0]
            fobs, fw, fspread = face_colour(lab_v, w_v)
            flab, col, rough_k, metal_k, r2 = regions(fobs, fw, fspread, farea, adj, part, pts[:, 0], gen_lab)
    gl_k = region_gloss(lab_raw, n_v, lights, flab, len(col), ups=ups)
    rough_k, metal_k = material(col, rough_k, gl_k)
    r2['gloss'] = [None if np.isnan(g) else round(float(g), 3) for g in gl_k]
    r2['metal_colours'] = int(metal_k.sum())
    rec.update(r2, parts_from=how)
    print(f'[texture] parts: {json.dumps(rec, ensure_ascii=False)}', flush=True)
    if os.environ.get('TEX_RECORD'):                               # (make_asset's camera_corrections read it)
        json.dump(rec, open(os.environ['TEX_RECORD'], 'w'), indent=1, ensure_ascii=False)
    return flab, col, rough_k, metal_k, rec
