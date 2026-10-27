"""
Zoomed comparison with the original sheet (prescription 2, user 10-13): a person seeing the whole shape from afar does
not tell what is wrong; zoomed in on the sheet they do — so is a machine, when it compares close up. A library for
stages 5 and 6 (repair_merge.py, stage6_shape.py): the comparison is a tool, its score recorded, not the judge (10-26).

  render       our mesh at S² under a view's camera: triangle id, depth, face normal
  compare      per view, the original sheet's pixels (view*_src.png: the panel's object at the sheet's own resolution)
               and our shape rendered under the view's fitted camera at ZC_RES²: drawing lines (Canny on the sheet) and
               our lines (silhouette, depth jumps, creases ≥ ZC_CREASE°); a line pixel of ours is supported when a
               drawing line of the same direction (±30°) lies within ZC_TOL px
  score        the comparison summed per view and overall
  face_index   per face, where its pixels fell (the repairs' evidence)
Native resolution bounds the zoom: the sheet holds the front view 793 px wide (the 512 analysis grid ~465) — zooming
gains ~1.7× over the analysis, no more; our render has no such bound. The per-part verdicts and the structure carve of
its CLI (stage 4 of the path before 10-26) were taken out 10-27.
(runtime/envs/main/bin/python)
"""
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
from image_to_3d.parts import part_split as PS  # noqa: E402

R = PS.R
ZC_RES = int(os.environ.get('ZC_RES', '2048'))
ZC_TOL = float(os.environ.get('ZC_TOL', '10'))            # px at ZC_RES (≈ 2.5 at 512: the cameras' fit)
ZC_CREASE = float(os.environ.get('ZC_CREASE', '35'))
ZC_MIN_PX = int(os.environ.get('ZC_MIN_PX', '150'))
ZC_REL = float(os.environ.get('ZC_REL', '0.6'))
ZC_OBS_T = float(os.environ.get('ZC_OBS_T', '0.6'))


def render(V, F, c2w, fov, S):
    """Our mesh at S²: triangle id (−1 empty), depth, face normal — as relations.Raster at another size."""
    from image_to_3d import raster as dr
    ctx = dr.RasterizeCudaContext()
    P = torch.tensor(V, dtype=torch.float32, device='cuda')
    W = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
    Ft = torch.tensor(F, dtype=torch.int32, device='cuda')
    w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
    c = W @ w2c[:3, :3].T + w2c[:3, 3]
    f = 1.0 / np.tan(fov / 2)
    w = -c[:, 2]
    clip = torch.stack([f * c[:, 0], f * c[:, 1], (w - 2.0) / 3.0 * w, w], 1)[None].contiguous()
    rast, _ = dr.rasterize(ctx, clip, Ft, (S, S))
    dep, _ = dr.interpolate(w[None, :, None].contiguous(), rast, Ft)
    tri = (rast[0, ..., 3].long() - 1).flip(0).cpu().numpy()
    dep = dep[0, ..., 0].flip(0).cpu().numpy()
    a, b, cc = (W[Ft[:, k].long()] for k in range(3))
    fn = torch.nn.functional.normalize(torch.cross(b - a, cc - a, dim=1), dim=1).cpu().numpy()
    del ctx
    torch.cuda.empty_cache()
    return tri, dep, fn


def our_lines(tri, dep, fn, extent):
    on = tri >= 0
    n = np.where(on[..., None], fn[np.maximum(tri, 0)], 0.0)
    L = np.zeros(tri.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = (slice(0, tri.shape[0] - dy), slice(0, tri.shape[1] - dx))
        b = (slice(dy, None), slice(dx, None))
        sil = on[a] != on[b]
        both = on[a] & on[b]
        jump = both & (np.abs(dep[a] - dep[b]) > 0.01 * extent)
        crease = both & ((n[a] * n[b]).sum(-1) < np.cos(np.radians(ZC_CREASE)))
        e = sil | jump | crease
        L[a] |= e & on[a] & (~on[b] | (dep[a] <= dep[b]))     # the line on the nearer side
        L[b] |= e & on[b] & (~on[a] | (dep[b] < dep[a]))
    return L


def direction(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.arctan2(gy, gx) % np.pi


def sheet_source(views_dir, fname):
    """The original sheet's own pixels of a view (view*_src.png — the panel cut from the sheet as it is, RGBA, the
    mirrored side flipped) and where prepare_views placed it in the view picture: (src uint8 [h, w, 4], offset (x, y)
    and placed size (w, h) in the 1024 frame). A view-picture position (col, row) is the sheet pixel
    ((col − offset_x)·w / placed_w, (row − offset_y)·h / placed_h) — sheet_lines draws it so; texture_color reads colours."""
    vinfo = json.load(open(os.path.join(views_dir, 'views.json')))['views']
    vi = {v['file']: v for v in vinfo.values()}[fname]
    src = np.asarray(Image.open(os.path.join(views_dir, fname[:-4] + '_src.png')).convert('RGBA'))
    return src, vi['offset'], vi['placed']


def sheet_lines(views_dir, fname, S):
    """The original sheet's lines in a view's frame at S² (Canny on view*_src.png placed as prepare_views placed it), its
    direction field, and the drawn object (alpha) at S²."""
    vinfo = json.load(open(os.path.join(views_dir, 'views.json')))['views']
    vi = {v['file']: v for v in vinfo.values()}[fname]
    src = np.asarray(Image.open(os.path.join(views_dir, fname[:-4] + '_src.png')).convert('RGBA'))
    bgc = np.median(src[src[..., 3] == 0][:, :3], 0) if (src[..., 3] == 0).any() else np.array([255, 255, 255])
    k_ = S / 1024
    canvas = Image.new('RGB', (S, S), tuple(int(x) for x in bgc))
    w_, h_ = round(vi['placed'][0] * k_), round(vi['placed'][1] * k_)
    canvas.paste(Image.fromarray(src[..., :3]).resize((w_, h_), Image.Resampling.BICUBIC), (round(vi['offset'][0] * k_), round(vi['offset'][1] * k_)))
    gray = cv2.GaussianBlur(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2GRAY), (0, 0), 1.5 * k_ / max(vi['scale'], 1e-6) / 2)
    med = float(np.median(gray))
    Dl = cv2.Canny(gray, int(max(0, 0.5 * med * 0.33)), int(min(255, 0.5 * med * 0.66 + 40))) > 0
    Dl = cv2.Canny(gray, 20, 60) > 0 if Dl.sum() < 500 else Dl
    alpha = np.asarray(Image.open(os.path.join(views_dir, fname)).convert('RGBA').resize((S, S), Image.Resampling.NEAREST))[..., 3] > 127
    return Dl, direction(gray.astype(np.float32)), alpha


def compare(V, F, views_dir, S=None, lines='struct', sheets=None, cover_faces=None):
    """Our shape against the original sheet, close up, in every drawn view (the comparison this file was made for,
    now the stage-5 index — user 10-15). Our lines: 'struct' = silhouette and depth jumps only (10-14 test 5-2: the
    creases of a big plate's mesh drew a checkerboard of false lines; the structure lines kept the signal), 'all' =
    with creases. A line pixel of ours is supported when a drawing line of its direction lies within ZC_TOL px; a
    drawing line pixel is covered when a line of ours lies within ZC_TOL px.
    → per view: file, c2w, tri, L (our lines), sup, Dl (drawing lines), cov (covered drawing lines), off (our pixels
    off the drawn object, 3 px slack)"""
    S = S or ZC_RES
    extent = float((V.max(0) - V.min(0)).max())
    vlist, fov = PS.views_of(views_dir)
    out = []
    for fname, c2w in vlist:
        tri, dep, fn = render(V, F, c2w, fov, S)
        if lines == 'struct':
            on = tri >= 0
            L = np.zeros(tri.shape, bool)
            for dy, dx in ((0, 1), (1, 0)):
                a = (slice(0, tri.shape[0] - dy), slice(0, tri.shape[1] - dx))
                b = (slice(dy, None), slice(dx, None))
                e = (on[a] != on[b]) | (on[a] & on[b] & (np.abs(dep[a] - dep[b]) > 0.01 * extent))
                L[a] |= e & on[a] & (~on[b] | (dep[a] <= dep[b]))
                L[b] |= e & on[b] & (~on[a] | (dep[b] < dep[a]))
        else:
            L = our_lines(tri, dep, fn, extent)
        if sheets is not None and fname in sheets:
            Dl, th_d, alpha = sheets[fname]
        else:
            Dl, th_d, alpha = sheet_lines(views_dir, fname, S)
            if sheets is not None:
                sheets[fname] = (Dl, th_d, alpha)
        # the drawing's own distance field and the drawn object widened: the same for every shape compared against this
        # sheet — kept with it (10-15 time: stages 5–6 compare 20–40 shapes, the drawing's EDT was most of each)
        dkey = ('_derived', fname)
        if sheets is not None and dkey in sheets:
            dist, iy, ix, alpha_w = sheets[dkey]
        else:
            dist, (iy, ix) = ndimage.distance_transform_edt(~Dl, return_indices=True)
            alpha_w = ndimage.binary_dilation(alpha, iterations=3)
            if sheets is not None:
                sheets[dkey] = (dist, iy, ix, alpha_w)
        shade = np.where(tri >= 0, 0.35 + 0.6 * np.abs(fn[np.maximum(tri, 0)] @ np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])), 0.12)
        th_o = direction((shade * 255).astype(np.float32))
        ok_dir = np.abs(((th_o - th_d[iy, ix]) + np.pi / 2) % np.pi - np.pi / 2) <= np.radians(30)
        sup = L & (dist <= ZC_TOL) & ok_dir
        # what counts as covering the drawing: our structure — with cover_faces given, only those faces (10-15: loose
        # specks beside a drawn wire 'covered' it and their removal read as worse)
        body = (tri >= 0) if cover_faces is None else ((tri >= 0) & cover_faces[np.maximum(tri, 0)])
        # OpenCV's exact EDT (float32; scipy's float64 differs by < 1e-4 px) — only "within ZC_TOL px" is read, and at the
        # default 10 the nearest pixel distances either side are √99 ≈ 9.95 and √101 ≈ 10.05: the same pixels (checked
        # on three views at 2048², 10-15), 15 times faster
        cov = Dl & (cv2.distanceTransform((~(L & body)).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= ZC_TOL)
        off = (tri >= 0) & ~alpha_w
        miss = alpha & ~ndimage.binary_dilation(body, iterations=3)
        out.append(dict(file=fname, c2w=c2w, tri=tri, L=L, sup=sup, Dl=Dl, cov=cov, off=off, miss=miss, alpha=alpha))
    return out


def score(cmp):
    """Per view: unsupported share of our lines, covered share of the drawing's lines, our pixels off the drawing —
    the drawn object we do not cover, and one number (covered − unsupported − off − 2·missing): the re-measurement a
    repair must not lower (user's acceptance rule)."""
    per = {}
    for v in cmp:
        nL, nD = max(int(v['L'].sum()), 1), max(int(v['Dl'].sum()), 1)
        on = max(int((v['tri'] >= 0).sum()), 1)
        u, c, o = 1 - v['sup'].sum() / nL, v['cov'].sum() / nD, v['off'].sum() / on
        mi = v['miss'].sum() / max(int(v['alpha'].sum()), 1)
        per[v['file']] = dict(unsupported=round(float(u), 4), covered=round(float(c), 4), off=round(float(o), 4), missing=round(float(mi), 4))
    # (10-15) the drawn object we no longer cover counts against too — cutting away what the original does not hold
    # line for line (a wing tip drawn in perspective) must not read as better
    total = float(np.mean([x['covered'] - x['unsupported'] - x['off'] - 2 * x['missing'] for x in per.values()]))
    return dict(per_view=per, total=round(total, 4))


def face_index(cmp, nF):
    """Per face and view: our line pixels on it, how many of them unsupported, and its pixels off the drawing —
    what the stage-5 repairs read (counts, F × views)."""
    nv = len(cmp)
    line = np.zeros((nF, nv), np.int32)
    uns = np.zeros((nF, nv), np.int32)
    offp = np.zeros((nF, nv), np.int32)
    vis = np.zeros((nF, nv), np.int32)
    for k, v in enumerate(cmp):
        t = v['tri']
        ok = t >= 0
        np.add.at(vis[:, k], t[ok], 1)
        m = v['L'] & ok
        np.add.at(line[:, k], t[m], 1)
        m2 = m & ~v['sup']
        np.add.at(uns[:, k], t[m2], 1)
        m3 = v['off'] & ok
        np.add.at(offp[:, k], t[m3], 1)
    return dict(line=line, uns=uns, off=offp, vis=vis)
