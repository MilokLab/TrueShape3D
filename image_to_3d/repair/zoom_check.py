"""
Zoomed comparison with the original sheet (prescription 2, user 10-13): a person seeing the whole shape from afar does
not tell what is wrong; zoomed in on the sheet they do — so is a machine, when it compares close up.

The silhouette checks (stage 4's carve, stage 5's differences.py) see only what falls outside every view's outline;
what grew inside it (a second head wing over the cockpit) needs the inside of the drawing: its lines. Per part stage 3
flagged 'out of place', per view that sees the part (stage 3's visibility ≥ ZC_OBS_T):
  the original sheet's pixels (view*_src.png: the panel's object at the sheet's own resolution, background kept) and
  our shape rendered under the view's fitted camera, both at ZC_RES² over the view's frame, cut to the part's box;
  drawing lines: Canny on the sheet; our lines: silhouette, depth jumps and creases (face normals ≥ ZC_CREASE°) of the
  part's own visible pixels; a line pixel of ours is supported when a drawing line of the same direction (±30°) lies
  within ZC_TOL px. Support = the supported share of the part's line pixels (judged when ≥ ZC_MIN_PX).
  wrong part: support below ZC_REL × that view's median support over all parts, in two judging views (or the only one)
  carve: the structure's cells (32³) of a wrong part, each by its own support inside its footprint where it has ≥ 30
  line pixels, else by the part's verdict
Native resolution bounds the zoom: the sheet holds the front view 793 px wide (the 512 analysis grid ~465) — zooming
gains ~1.7× over the analysis, no more; our render has no such bound.
(runtime/envs/main/bin/python)
usage: zoom_check.py <stage-2 dir (raw.pt)> <stage-3 dir (relations.json, parts3.npz)> <views_fit dir> <structure .npz (coords32)> <out dir>
→ structure_zoom.npz, zoom_check.json, z1_확대대조.png
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from image_to_3d.paths import label_font
from scipy import ndimage
from scipy.spatial import cKDTree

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


def main():
    from image_to_3d import tick
    tick('zoom_check start-up (interpreter, imports)')
    s2, s3, views_dir, struct, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    r = torch.load(os.path.join(s2, 'raw.pt'), weights_only=False)
    V, F = r['vertices'].float().numpy().astype(np.float64), r['faces'].numpy()
    extent = float((V.max(0) - V.min(0)).max())
    vpart = np.load(os.path.join(s3, 'parts3.npz'))['vpart']
    rel = json.load(open(os.path.join(s3, 'relations.json')))
    labels = {x['part']: x for x in rel['labels']}
    flags = {v['part']: v['flags'] for v in rel['relations']['part_verdicts']}
    npart = int(vpart.max() + 1)
    vinfo = json.load(open(os.path.join(views_dir, 'views.json')))['views']
    by_file = {v['file']: v for v in vinfo.values()}
    vlist, fov = PS.views_of(views_dir)
    files = [f for f, _ in vlist]
    seen = np.ones((npart, len(files)), np.float32)
    for row in rel['relations']['visibility']:
        for k, f in enumerate(files):
            if row['views'].get(f) is not None:
                seen[row['part'], k] = row['views'][f]['seen']
    S = ZC_RES
    tpart = vpart[F[:, 0]]
    views = []
    for k, (fname, c2w) in enumerate(vlist):
        tri, dep, fn = render(V, F, c2w, fov, S)
        L = our_lines(tri, dep, fn, extent)
        pmap = np.where(tri >= 0, tpart[np.maximum(tri, 0)], -1)
        # the original sheet's pixels in the view's frame at S²: _src.png placed as prepare_views placed it (scale, offset
        # of the 1024 frame), the background colour around
        vi = by_file[fname]
        src = np.asarray(Image.open(os.path.join(views_dir, fname[:-4] + '_src.png')).convert('RGBA'))
        bgc = np.median(src[src[..., 3] == 0][:, :3], 0) if (src[..., 3] == 0).any() else np.array([255, 255, 255])
        k_ = S / 1024
        canvas = Image.new('RGB', (S, S), tuple(int(x) for x in bgc))
        w_, h_ = round(vi['placed'][0] * k_), round(vi['placed'][1] * k_)
        canvas.paste(Image.fromarray(src[..., :3]).resize((w_, h_), Image.Resampling.BICUBIC),
                     (round(vi['offset'][0] * k_), round(vi['offset'][1] * k_)))
        sheet = np.asarray(canvas)
        gray = cv2.GaussianBlur(cv2.cvtColor(sheet, cv2.COLOR_RGB2GRAY), (0, 0), 1.5 * k_ / max(vi['scale'], 1e-6) / 2)
        med = float(np.median(gray))
        Dl = cv2.Canny(gray, int(max(0, 0.5 * med * 0.33)), int(min(255, 0.5 * med * 0.66 + 40))) > 0
        Dl = cv2.Canny(gray, 20, 60) > 0 if Dl.sum() < 500 else Dl
        dist, (iy, ix) = ndimage.distance_transform_edt(~Dl, return_indices=True)
        th_d = direction(gray.astype(np.float32))
        shade = np.where(tri >= 0, 0.35 + 0.6 * np.abs(fn[np.maximum(tri, 0)] @ np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])), 0.12)
        th_o = direction((shade * 255).astype(np.float32))
        ok_dir = np.abs(((th_o - th_d[iy, ix]) + np.pi / 2) % np.pi - np.pi / 2) <= np.radians(30)
        sup = L & (dist <= ZC_TOL) & ok_dir
        views.append(dict(file=fname, c2w=c2w, tri=tri, pmap=pmap, L=L, sup=sup, Dl=Dl, sheet=sheet, shade=shade))
        print(f'[zoom] {fname}: our line px {int(L.sum())}, drawing line px {int(Dl.sum())}, supported {sup.sum() / max(L.sum(), 1):.2f}', flush=True)

    # support per part and view
    table = {}
    med = {}
    for k, v in enumerate(views):
        vals = []
        for p in range(npart):
            m = v['L'] & (v['pmap'] == p)
            n_ = int(m.sum())
            if n_ >= ZC_MIN_PX and seen[p, k] >= ZC_OBS_T:
                s_ = float((v['sup'] & m).sum() / n_)
                table.setdefault(p, {})[v['file']] = dict(line_px=n_, support=round(s_, 3))
                vals.append(s_)
        med[v['file']] = float(np.median(vals)) if vals else 0.0
    # ZC_ALL=1 (user, 10-14: every part, not the head alone — the whole shape compared with the sheet close up)
    cand = list(range(npart)) if os.environ.get('ZC_ALL', '0') == '1' else [p for p in range(npart) if 'out of place' in flags.get(p, [])]
    wrong = {}
    for p in cand:
        js = table.get(p, {})
        low = [f for f, x in js.items() if x['support'] < ZC_REL * med[f]]
        if js and len(low) >= min(2, len(js)):
            wrong[p] = low
    # carve the structure cells of the wrong parts
    s32 = np.load(struct)['coords32'].astype(int)
    cen = (s32 + 0.5) / 32 - 0.5
    cell_p = vpart[cKDTree(V).query(cen)[1]]
    corners = np.array([[dx, dy, dz] for dx in (-0.5, 0.5) for dy in (-0.5, 0.5) for dz in (-0.5, 0.5)]) / 32
    carve = np.zeros(len(s32), bool)
    how = dict(own=0, part=0, kept=0)
    for i in np.nonzero(np.isin(cell_p, list(wrong)))[0]:
        p = int(cell_p[i])
        lows, judged = 0, 0
        for k, v in enumerate(views):
            if v['file'] not in table.get(p, {}):
                continue
            uv = PS.project(cen[i] + corners, v['c2w'], fov) * S / R
            x0, y0 = np.clip(uv.min(0).astype(int), 0, S - 1)
            x1, y1 = np.clip(uv.max(0).astype(int) + 1, 1, S)
            m = v['L'][y0:y1, x0:x1] & (v['pmap'][y0:y1, x0:x1] == p)
            if m.sum() >= 30:
                judged += 1
                lows += (v['sup'][y0:y1, x0:x1] & m).sum() / m.sum() < ZC_REL * med[v['file']]
        if judged:
            c_ = lows >= min(2, judged)
            how['own' if c_ else 'kept'] += 1
        else:
            c_ = True
            how['part'] += 1
        carve[i] = c_
    fixed = s32[~carve]
    np.savez_compressed(os.path.join(out, 'structure_zoom.npz'), coords32=fixed.astype(np.int32))
    rec = dict(stage2=s2, stage3=s3, structure=struct, res=S, tol=ZC_TOL, crease=ZC_CREASE, rel=ZC_REL, obs_t=ZC_OBS_T,
               median_support=med, candidates=[labels[p]['name'] for p in cand],
               support={labels[p]['name']: x for p, x in table.items()},
               wrong={labels[p]['name']: lows for p, lows in wrong.items()},
               cells=dict(before=int(len(s32)), carved=int(carve.sum()), after=int(len(fixed)), **how))
    json.dump(rec, open(os.path.join(out, 'zoom_check.json'), 'w'), indent=1, ensure_ascii=False, default=float)
    print(f'[zoom] median support per view {({f[:6]: round(x, 2) for f, x in med.items()})}; candidates {len(cand)}, wrong '
          f'{[labels[p]["name"] for p in wrong]}; structure {len(s32)} → {len(fixed)} ({how})', flush=True)

    # picture: per candidate part and judging view — sheet | ours | lines (blue drawing, green supported, red not)
    font = label_font(15)
    T = 220
    rows = []
    for p in cand:
        for k, v in enumerate(views):
            if v['file'] not in table.get(p, {}):
                continue
            ys, xs = np.nonzero(v['pmap'] == p)
            pad = 40
            x0, x1 = max(0, xs.min() - pad), min(S, xs.max() + pad)
            y0, y1 = max(0, ys.min() - pad), min(S, ys.max() + pad)
            side = max(x1 - x0, y1 - y0)
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
            x1, y1 = min(S, x0 + side), min(S, y0 + side)
            sl = (slice(y0, y1), slice(x0, x1))
            a = Image.fromarray(v['sheet'][sl]).resize((T, T))
            sh = (v['shade'][sl] * 255).astype(np.uint8)
            mine = np.stack([sh] * 3, -1)
            mine[v['pmap'][sl] == p] = (mine[v['pmap'][sl] == p] * np.array([1.0, 0.75, 0.45])).astype(np.uint8)
            b = Image.fromarray(mine).resize((T, T))
            ov = np.full(sh.shape + (3,), 20, np.uint8)
            ov[v['Dl'][sl]] = (70, 120, 255)
            mp = v['L'][sl] & (v['pmap'][sl] == p)
            ov[mp & v['sup'][sl]] = (60, 220, 90)
            ov[mp & ~v['sup'][sl]] = (240, 60, 60)
            c = Image.fromarray(ov).resize((T, T), Image.Resampling.NEAREST)
            x = table[p][v['file']]
            tag = f'{labels[p]["name"]} · {v["file"][:13]} · 지지 {x["support"]:.2f} (중앙값 {med[v["file"]]:.2f})' + (' → 틀림' if p in wrong and v['file'] in wrong[p] else '')
            rows.append((tag, [a, b, c], p in wrong))
    if rows:
        W_ = 3 * (T + 6) + 8
        out_im = Image.new('RGB', (W_, 40 + len(rows) * (T + 28)), (16, 16, 18))
        d = ImageDraw.Draw(out_im)
        d.text((8, 8), '확대 대조: 원본 시트 | 우리 형상(부품 주황) | 선 — 파랑 그림 선, 초록 받쳐진 우리 선, 빨강 안 받쳐진 우리 선', font=font, fill='white')
        y = 40
        for tag, ims, bad in rows:
            d.text((8, y), tag, font=font, fill=(255, 120, 120) if bad else 'yellow')
            for j, im in enumerate(ims):
                out_im.paste(im, (8 + j * (T + 6), y + 22))
            y += T + 28
        out_im.save(os.path.join(out, 'z1_확대대조.png'))


def load_mesh(path):
    if path.endswith('.pt'):
        r = torch.load(path, weights_only=False)
        return r['vertices'].float().numpy().astype(np.float64), r['faces'].numpy()
    import trimesh
    m = trimesh.load(path, process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces)


def score_main(mesh, views_dir, out_json):
    """zoom_check.py score <mesh .pt|.ply> <views_fit dir> <out.json>: the re-measurement (score) of one shape."""
    V, F = load_mesh(mesh)
    sc = score(compare(V, F, views_dir))
    json.dump(sc, open(out_json, 'w'), indent=1)
    print(f'[zoom] score {mesh}: {sc["total"]}', flush=True)


def fuse_main(mesh, views_dir, out_npz):
    """zoom_check.py fuse <mesh> <views_fit dir> <out.npz>: the view trust per place from the close-up comparison
    (user 10-14: signal C into one view trust that stage 4 reads — the structure stage's turned-down places in the
    same format, FUSE_PARTS). Per 64³ place and view, the share of our lines there the original holds; a view that
    alone does not hold a place (≤ 0.15) that two other views hold (≥ 0.5) is turned down there (1:3) to ZC_DOWN."""
    V, F = load_mesh(mesh)
    cmp = compare(V, F, views_dir)
    fi = face_index(cmp, len(F))
    G = 64
    cen = V[F].mean(1)
    cell = np.clip(((cen + 0.5) * G).astype(int), 0, G - 1)
    key = (cell[:, 0] * G + cell[:, 1]) * G + cell[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    nv = len(cmp)
    ln = np.zeros((len(uk), nv))
    un = np.zeros((len(uk), nv))
    np.add.at(ln, inv, fi['line'])
    np.add.at(un, inv, fi['uns'])
    judged = ln >= 6
    sup = np.where(judged, 1 - un / np.maximum(ln, 1), np.nan)
    down = float(os.environ.get('ZC_DOWN', '0.25'))
    cells, seen = [], []
    for i in range(len(uk)):
        row = sup[i]
        held = np.nan_to_num(row, nan=0) >= 0.5
        if held.sum() < 2:
            continue
        odd = np.isfinite(row) & (row <= 0.15)
        if odd.sum() != 1:
            continue
        cells.append([uk[i] // (G * G), (uk[i] // G) % G, uk[i] % G])
        seen.append(np.where(odd, down, 1.0))
    files = [v['file'] for v in cmp]
    if cells:
        np.savez_compressed(out_npz, cells64=np.array(cells, np.int16), part=np.arange(len(cells), dtype=np.int32),
                            seen=np.array(seen, np.float32), files=np.array(files))
    print(f'[zoom] view trust per place: {len(cells)} places where one view alone does not hold what two others do → {out_npz}', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'score':
        score_main(*sys.argv[2:5])
    elif len(sys.argv) > 1 and sys.argv[1] == 'fuse':
        fuse_main(*sys.argv[2:5])
    else:
        main()
