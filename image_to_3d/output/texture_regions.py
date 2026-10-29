"""The base colour painted again from the drawn views' material colours, the light taken out by comparing the views
(10-29 user: a photo's sky and surroundings reflected on glossy paint were painted on as colour; glass not told apart).
Meshy's asset of the same car keeps a dark albedo and a low roughness (0.15–0.2) — the reflections are the viewer's,
not the texture's. No learned component (runtime/envs/main/bin/python; bake.py, TEX_MODE=regions).

  1 per view   the original sheet's pixels (not the view picture: its lines are thickened) split into regions where the
               colour changes sharply (Felzenszwalb); a region's colour its darker side (the median of its pixels
               between the 10th and 40th lightness percentile — a reflection or a highlight only adds light); its
               highlight the spread of its lightness (95th − 30th percentile)
  2 alignment  per view our silhouette fitted to the picture's by a shift and a scale (IoU)
  3 per point  each texel's point seen by the views (depth test, facing within 72°): its material colour the darkest
               of the views' region colours of like chroma (the light the views disagree on is not paint), its gloss
               the views' lightness disagreement and the regions' highlights
  4 palette    from those material colours over the surface (texels weighted alike), TEX_PAL_K (12) Lab clusters,
               close centres and one chroma's shades merged
  5 labels     seen texels the palette colour nearest their material; unseen ones their panel's majority (folds over
               10°), else the generator's colour (calibrated on the seen) nearest; islands under TEX_ISLAND texels
               (400 at 4096²) taken into the label around them
  6 maps       roughness from the gloss (0.12 glossy … 0.7 matt; unseen: the panel's), metallic 0; the gutters padded
               with the nearest covered texel
"""
import json
import math
import os

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from image_to_3d.output import texture_color as TC


def lab_of(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb.reshape(-1, 1, 3), np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def lab_gpu(rgb):
    """sRGB 0–1 [n, 3] (cuda) → CIE Lab [n, 3] (D65, as OpenCV's float conversion), on the GPU."""
    c = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = torch.tensor([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]],
                     device=rgb.device, dtype=rgb.dtype)
    xyz = c @ M.T / torch.tensor([0.950456, 1.0, 1.088754], device=rgb.device, dtype=rgb.dtype)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=1e-12) ** (1 / 3), 7.787 * xyz + 16 / 116)
    return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def regions_of(pic):
    """pic RGBA float [H, W, 4] → (region id per pixel, −1 off the object; region Lab colours [n, 3]; areas [n])."""
    from skimage.segmentation import felzenszwalb
    H, W = pic.shape[:2]
    a = pic[..., 3] > 0.5
    rgb = np.where(a[..., None], pic[..., :3], 0)
    seg = felzenszwalb(rgb, scale=float(os.environ.get('TEX_SEG_SCALE', '300')), sigma=0.8,
                       min_size=max(20, H * W // 6000))
    seg = np.where(a, seg, -1)
    ids, inv = np.unique(seg[a], return_inverse=True)
    lab = lab_of(rgb[a])
    n = len(ids)
    col = np.zeros((n, 3), np.float32)
    area = np.bincount(inv, minlength=n).astype(np.float64)
    order = np.argsort(inv, kind='stable')
    starts = np.r_[0, np.cumsum(area[:-1]).astype(int)]
    for k in range(n):
        px = lab[order[starts[k]:starts[k] + int(area[k])]]
        lo, hi = np.percentile(px[:, 0], [20, 80])
        mid = px[(px[:, 0] >= lo) & (px[:, 0] <= hi)]
        col[k] = np.median(mid if len(mid) else px, 0)
    rid = -np.ones((H, W), int)
    rid[a] = inv
    # absorption: a smaller region mostly bordered by one larger region of nearly its hue, its lightness within 40
    parent = np.arange(n)
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for _ in range(2):
        pairs = []
        for dy, dx in ((0, 1), (1, 0)):
            p, q = rid[:H - dy, :W - dx], rid[dy:, dx:]
            m = (p >= 0) & (q >= 0) & (p != q)
            pairs.append(np.stack([p[m], q[m]], 1))
        pr = np.concatenate(pairs)
        pr = np.concatenate([pr, pr[:, ::-1]])
        key, cnt = np.unique(pr[:, 0] * n + pr[:, 1], return_counts=True)
        a_, b_ = key // n, key % n
        border = np.bincount(a_, weights=cnt, minlength=n)
        merged = False
        best = {}
        for i, j, c in zip(a_, b_, cnt):
            if c > best.get(i, (0, -1))[0]:
                best[i] = (c, j)
        for i, (c, j) in best.items():
            if c < 0.6 * border[i] or area[i] >= area[j]:
                continue
            dL = abs(col[i, 0] - col[j, 0])
            dab = np.linalg.norm(col[i, 1:] - col[j, 1:])
            if dL < 40 and dab < 12:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
                    merged = True
        if not merged:
            break
        root = np.array([find(i) for i in range(n)])
        rid = np.where(rid >= 0, root[np.maximum(rid, 0)], -1)
        _, inv2 = np.unique(rid[rid >= 0], return_inverse=True)
        uniq = np.unique(root)
        area2 = np.array([area[root == r].sum() for r in uniq])
        col2 = np.array([(col[root == r] * area[root == r, None]).sum(0) / area[root == r].sum() for r in uniq], np.float32)
        rid2 = -np.ones_like(rid)
        rid2[rid >= 0] = inv2
        rid, col, area, n = rid2, col2, area2, len(uniq)
        parent = np.arange(n)
    return rid, col, area


def palette_of(cols, w, k):
    """Weighted Lab k-means, then the close centres merged → centres [m, 3]."""
    rng = np.random.default_rng(0)
    k = min(k, len(cols))
    c = cols[rng.choice(len(cols), k, replace=False, p=w / w.sum())].astype(np.float64)
    for _ in range(40):
        d = np.linalg.norm(cols[:, None] - c[None], axis=-1)
        lab = d.argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                c[j] = (cols[m] * w[m, None]).sum(0) / w[m].sum()
    cnt = np.array([w[lab == j].sum() for j in range(k)])
    keep = cnt > 0
    c, cnt = c[keep], cnt[keep]
    mab, mL = float(os.environ.get('TEX_PAL_AB', '6')), float(os.environ.get('TEX_PAL_L', '16'))
    while len(c) > 1:
        dab = np.linalg.norm(c[:, None, 1:] - c[None, :, 1:], axis=-1)
        dl = np.abs(c[:, None, 0] - c[None, :, 0])
        de = np.linalg.norm(c[:, None] - c[None], axis=-1)
        ok = (((dab < mab) & (dl < mL)) | (de < 8)) & ~np.eye(len(c), dtype=bool)
        if not ok.any():
            break
        i, j = np.unravel_index(np.argmin(np.where(ok, de, 1e9)), ok.shape)
        hi_, lo_ = (i, j) if cnt[i] >= cnt[j] else (j, i)
        cnt[hi_] += cnt[lo_]
        c, cnt = np.delete(c, lo_, 0), np.delete(cnt, lo_)
    return c.astype(np.float32), cnt / cnt.sum()


def align(ours, pic, S):
    """A shift (px) and a scale about the centre taking our silhouette onto the picture's (IoU, searched at 256)."""
    s_ = 256
    A = torch.tensor(cv2.resize(ours.astype(np.uint8), (s_, s_), interpolation=cv2.INTER_NEAREST), device='cuda').float()
    B = torch.tensor(cv2.resize(pic.astype(np.uint8), (s_, s_), interpolation=cv2.INTER_NEAREST), device='cuda').float()
    best = (-1, 1.0, 0.0, 0.0)
    yy, xx = torch.meshgrid(torch.arange(s_, device='cuda').float(), torch.arange(s_, device='cuda').float(), indexing='ij')
    for sc in np.arange(0.96, 1.041, 0.01):
        for ty in range(-10, 11):
            for tx in range(-10, 11):
                # the picture's pixel (x, y) shows our point at ((x − c − t) / s + c)
                sx = ((xx - s_ / 2 - tx) / sc + s_ / 2).round().long()
                sy = ((yy - s_ / 2 - ty) / sc + s_ / 2).round().long()
                ok = (sx >= 0) & (sx < s_) & (sy >= 0) & (sy < s_)
                W_ = torch.zeros_like(A)
                W_[ok] = A[sy[ok], sx[ok]]
                iou = float((W_ * B).sum() / ((W_ + B) > 0).sum().clamp(min=1))
                if iou > best[0]:
                    best = (iou, float(sc), tx * S / s_, ty * S / s_)
    return best


def face_graph(V, F):
    """Edge-adjacent face pairs (vertices merged by position: a UV seam is no edge) and their fold angle (degrees)."""
    import trimesh
    q = np.round(V / max(float(np.ptp(V, 0).max()), 1e-12) * 2 ** 22).astype(np.int64)
    _, top = np.unique(q, axis=0, return_inverse=True)
    m = trimesh.Trimesh(np.zeros((top.max() + 1, 3)), top.reshape(-1)[F], process=False)
    adj = m.face_adjacency
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fa = np.linalg.norm(fn, axis=1)
    fn /= np.maximum(fa, 1e-20)[:, None]
    ang = np.degrees(np.arccos(np.clip((fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1), -1, 1)))
    return adj, ang, fa / 2


def segment_faces(col, area, adj, ang, k, fold, min_area):
    """Felzenszwalb's graph segmentation on the faces: an edge's weight its two faces' colour difference (ΔE), a fold
    over `fold` degrees a boundary outright; regions under min_area merged into the most alike neighbour."""
    w = np.linalg.norm(col[adj[:, 0]] - col[adj[:, 1]], axis=1)
    w = np.where(ang > fold, 1e9, w)
    order = np.argsort(w, kind='stable')
    n = len(col)
    parent = np.arange(n)
    size = area.copy()
    inner = np.zeros(n)
    def find(i):
        r = i
        while parent[r] != r:
            r = parent[r]
        while parent[i] != r:
            parent[i], i = r, parent[i]
        return r
    tot = float(area.sum())
    for e in order:
        if w[e] >= 1e9:
            break
        a, b = find(adj[e, 0]), find(adj[e, 1])
        if a == b:
            continue
        # the threshold grows for small regions (k per area share): a region's inside spread against its border
        if w[e] <= min(inner[a] + k * tot / size[a] * 1e-4, inner[b] + k * tot / size[b] * 1e-4):
            parent[b] = a
            size[a] += size[b]
            inner[a] = max(inner[a], inner[b], w[e])
    # small regions into their most alike neighbour (folds allowed — a sliver between two folds is no region)
    for _ in range(3):
        root = np.array([find(i) for i in range(n)])
        rs = np.bincount(root, weights=area, minlength=n)
        small = rs < min_area
        if not small[root].any():
            break
        ra, rb = root[adj[:, 0]], root[adj[:, 1]]
        cand = (ra != rb) & (small[ra] | small[rb])
        if not cand.any():
            break
        wc = np.linalg.norm(col[adj[cand, 0]] - col[adj[cand, 1]], axis=1)
        for e_, ww in sorted(zip(np.nonzero(cand)[0], wc), key=lambda t: t[1]):
            a, b = find(adj[e_, 0]), find(adj[e_, 1])
            if a != b and (small[a] or small[b]):
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]
    root = np.array([find(i) for i in range(n)])
    return np.unique(root, return_inverse=True)[1]


def gaussians_in_frame(splat_dir, views_dir, name, c2w, fov, V_gen, F, keep_box=None):
    """A view's 3DGS (splat.py's TripoSplat ply) — its face patch only, the Gaussians facing that view's camera that
    stage 4 takes as evidence (10-29 user: the reliable part, never the whole cloud) — carried into the generator
    frame: its fitted input camera (the silhouette search, as splat.evidence) and its box onto the view picture, the
    depth's shift fitted to our shape on that patch → (points [n, 3], Lab colours [n, 3]), or None."""
    from image_to_3d.evidence import splat as SP
    from image_to_3d.evidence import integrate as I
    from image_to_3d.repair import zoom_check as ZC
    ply = os.path.join(splat_dir, name[:-4] + '.ply')
    seen_png = os.path.join(splat_dir, name[:-4] + '_input.png')
    if not (os.path.exists(ply) and os.path.exists(seen_png)):
        return None
    v = SP.read_ply(ply)
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    opq = 1 / (1 + np.exp(-np.asarray(v['opacity'], np.float64))) > SP.OP_MIN
    rgb = np.clip(0.5 + 0.28209479 * np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], 1), 0, 1)
    seen = np.asarray(Image.open(seen_png).convert('RGB')).astype(int).sum(-1) > 40
    seen = ndimage.binary_opening(seen, iterations=1)
    ax0, ay0, ax1, ay1 = SP.box_of(seen)
    idx = np.nonzero(opq)[0]
    sub = xyz[np.random.default_rng(0).choice(idx, min(SP.SUB, len(idx)), replace=False)]
    top = 'top' in name
    _, (r, u, f) = SP.search(sub, SP.boxed(seen), (ax1 - ax0) / (ay1 - ay0), 0.5 if top else 0.15, 20 if top else -15)
    Q = xyz @ np.stack([r, u, f]).T
    _, face = SP.face_patch(Q, opq)
    lo, hi = np.percentile(Q[opq, :2], 0.5, axis=0), np.percentile(Q[opq, :2], 99.5, axis=0)
    s_gs = math.sqrt((ax1 - ax0) / (hi[0] - lo[0]) * (ay1 - ay0) / (hi[1] - lo[1]))
    c_ply = np.array([(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2])
    S = SP.S
    al = np.asarray(Image.open(os.path.join(views_dir, name)).convert('RGBA'))[..., 3]
    pm = np.asarray(Image.fromarray(al).resize((S, S), Image.NEAREST)) > 127
    bx0, by0, bx1, by1 = SP.box_of(pm)
    sx, sy = (bx1 - bx0) / (ax1 - ax0), (by1 - by0) / (ay1 - ay0)
    px_seen = (np.stack([Q[:, 0], -Q[:, 1]], 1) - c_ply) * s_gs + [(ax0 + ax1) / 2, (ay0 + ay1) / 2]
    px = np.stack([bx0 + (px_seen[:, 0] - ax0) * sx, by0 + (px_seen[:, 1] - ay0) * sy], 1)
    depth = Q[:, 2] * s_gs * math.sqrt(sx * sy) / SP.PX_PER_UNIT
    _, dep, _ = ZC.render(V_gen, F, c2w, fov, S)
    k = face & opq
    xi, yi = px[k, 0].astype(int).clip(0, S - 1), px[k, 1].astype(int).clip(0, S - 1)
    ok = np.isfinite(dep[yi, xi]) & (dep[yi, xi] > 0) & (dep[yi, xi] < 1e3)
    if ok.sum() < 200:
        return None
    shift = float(np.median(dep[yi[ok], xi[ok]] - depth[k][ok]))
    pts = I.backproject(px[k, 0], px[k, 1], depth[k] + shift, c2w, fov)
    lab = lab_of(rgb[k].astype(np.float32))
    if keep_box is not None:
        # only the Gaussians near the places asked about (10-29 user: not the whole cloud)
        lo_, hi_ = keep_box
        m = ((pts >= lo_) & (pts <= hi_)).all(1)
        pts, lab = pts[m], lab[m]
    return pts, lab


def paint(gen, uv, verts_glb, faces, normals_glb, views_dir):
    """gen uint8 [H, W, 3] (the generator's bake) → (base colour uint8 [H, W, 3], roughness float [H, W], record).

    (10-29 user's design) regions of the surface, then per region a vote over every view's observations of its texels:
      observe  per texel and view (depth test, facing within 72°, the view's silhouette fitted, the sheet's own
               pixels, its edge left out): the colour, with its facing as the weight
      regions  the faces grouped by their observed colour and folds (Felzenszwalb on the face graph)
      vote     per region the observations binned in Lab (TEX_BIN, 10); a bin passes with TEX_VOTE (8 %) of the region's
               weight; a bright bin one view alone holds (≥ 15 L over the region's main colour) is a reflection, not
               paint — left out, counted as gloss
      thin     a region with no bin passing (or no view): the other views' 3DGS face patches near it vote at 0.3, then
               the panel majority (folds over 10°), then the generator's colour (T0)
      paint    an observed texel the passing colour nearest its own observation (so a drawn line with its votes stays,
               at the texture's resolution); an unobserved texel its region's main colour; all colours snapped to one
               palette (one paint, one colour — T1b's merging); islands under TEX_ISLAND (400 at 4096²) merged
      maps     roughness from the left-out reflections and the views' lightness spread in the main colour (glossy 0.12
               … matt 0.7), metallic none; the gutters padded
    """
    from image_to_3d.repair import zoom_check as ZC
    H, W = gen.shape[:2]
    dr, rast, ft = TC._uv_raster(uv, faces, H, W)
    G = torch.tensor(verts_glb, dtype=torch.float32, device='cuda')
    P = torch.stack([G[:, 0], -G[:, 2], G[:, 1]], 1)
    Wv = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
    Ng = torch.tensor(normals_glb, dtype=torch.float32, device='cuda')
    Np = torch.stack([Ng[:, 0], -Ng[:, 2], Ng[:, 1]], 1)
    Nw = torch.nn.functional.normalize(torch.stack([Np[:, 0], -Np[:, 2], Np[:, 1]], 1), dim=1)
    cov = rast[0, ..., 3] > 0
    tid = (rast[0, ..., 3].long() - 1)[cov]
    pos, _ = dr.interpolate(Wv[None].contiguous(), rast.contiguous(), ft)
    nrm, _ = dr.interpolate(Nw[None].contiguous(), rast.contiguous(), ft)
    pos, nrm = pos[0][cov], torch.nn.functional.normalize(nrm[0][cov], dim=1)
    V_gen, F = P.cpu().numpy().astype(np.float64), np.asarray(faces)
    nF, T = len(F), len(pos)
    tol = 0.004 * float((V_gen.max(0) - V_gen.min(0)).max())
    views, fov = TC._views(views_dir, mirror=True)
    f_ = 1.0 / np.tan(fov / 2)
    nV = len(views)
    rec = dict(views={})
    obs = torch.full((nV, T, 3), float('nan'), device='cuda', dtype=torch.float16)
    wgt = torch.zeros(nV, T, device='cuda', dtype=torch.float16)
    for vi, (name, src, c2w, S, off, placed) in enumerate(views):
        hs, ws = src.shape[:2]
        src = src.copy()
        # (10-29: a green-screen sheet's spill tinted the edges and undersides green) when the sheet's background is
        # green, the green no channel of the object exceeds the larger of red and blue — the usual despill
        bg = src[..., :3][src[..., 3] < 0.5]
        if len(bg) > 100 and np.median(bg[:, 1]) > 1.5 * max(np.median(bg[:, 0]), np.median(bg[:, 2])) + 0.05:
            src[..., 1] = np.minimum(src[..., 1], np.maximum(src[..., 0], src[..., 2]))
        src[..., 3] = ndimage.binary_erosion(src[..., 3] > 0.5, iterations=max(2, ws // 300)).astype(np.float32)
        rend, dep, _ = ZC.render(V_gen, F, c2w, fov, S)
        pic_a = np.asarray(Image.open(os.path.join(views_dir, name)).convert('RGBA'))[..., 3] > 127
        iou, sc, tx, ty = align(rend >= 0, pic_a, S)
        dep = torch.tensor(dep, device='cuda')
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
        img = torch.tensor(src, device='cuda').permute(2, 0, 1)[None]
        cam = torch.tensor(c2w[:3, 3], dtype=torch.float32, device='cuda')
        n_ok = 0
        for s0 in range(0, T, 1 << 21):
            sl = slice(s0, s0 + (1 << 21))
            c = pos[sl] @ w2c[:3, :3].T + w2c[:3, 3]
            w = -c[:, 2]
            x, y = f_ * c[:, 0] / w, f_ * c[:, 1] / w
            col_, row_ = (x + 1) / 2 * S, (1 - y) / 2 * S
            ci, ri = col_.long().clamp(0, S - 1), row_.long().clamp(0, S - 1)
            cosv = (nrm[sl] * torch.nn.functional.normalize(cam[None] - pos[sl], dim=1)).sum(1).abs()
            vis = (x.abs() < 1) & (y.abs() < 1) & (w > 0) & ((w - dep[ri, ci]).abs() <= tol) & (cosv > 0.3)
            ca, ra = (col_ - S / 2) * sc + S / 2 + tx, (row_ - S / 2) * sc + S / 2 + ty
            gx = (ca - off[0]) * (ws / placed[0]) / ws * 2 - 1
            gy = (ra - off[1]) * (hs / placed[1]) / hs * 2 - 1
            smp = torch.nn.functional.grid_sample(img, torch.stack([gx, gy], 1)[None, None], mode='bilinear',
                                                  align_corners=False)[0, :, 0].T
            ok = vis & (smp[:, 3] > 0.99)
            if ok.any():
                lab = lab_gpu(smp[ok, :3]).half()                 # (on the GPU: the CPU conversion was the slow part)
                idx = torch.arange(s0, s0 + len(ok), device='cuda')[ok]
                obs[vi, idx] = lab
                wgt[vi, idx] = (cosv[ok] ** 2).half()
                n_ok += int(ok.sum())
        rec['views'][name] = dict(align=dict(iou=round(iou, 3), scale=round(sc, 3)), texels=n_ok)
    seenT = (wgt > 0).any(0)
    best = wgt.float().argmax(0)
    bobs = obs[best, torch.arange(T, device='cuda')].float()                       # each texel's best-facing view
    # the faces' colours for the regions: their observed texels' mean (else the generator's)
    gtex = torch.tensor(gen, device='cuda').float() / 255
    glab = lab_gpu(gtex[cov])
    tcol = torch.where(seenT[:, None], torch.nan_to_num(bobs), glab)
    fsum = torch.zeros(nF, 3, device='cuda').index_add_(0, tid, tcol)
    fcnt = torch.bincount(tid, minlength=nF).float().clamp(min=1)
    fc = (fsum / fcnt[:, None]).cpu().numpy()
    adj, ang, farea = face_graph(np.asarray(verts_glb, np.float64), F)
    reg = segment_faces(fc.astype(np.float64), farea, adj, ang, k=float(os.environ.get('TEX_SEG_K', '12')),
                        fold=float(os.environ.get('TEX_FOLD', '35')), min_area=float(os.environ.get('TEX_MIN_AREA', '0.0002')) * farea.sum())
    nr = int(reg.max()) + 1
    regT = torch.tensor(reg, device='cuda').long()[tid]
    # the vote by cells (10-29 user): per view, the observations pooled in TEX_CELL (4)² texel cells of one region,
    # each cell's colour the weighted mean of itself and its 3×3 neighbours of that region — fewer, steadier votes;
    # the painting below stays per texel
    B = float(os.environ.get('TEX_BIN', '10'))
    cs = int(os.environ.get('TEX_CELL', '4'))
    yy, xx = torch.nonzero(cov, as_tuple=True)
    nCy, nCx = (H + cs - 1) // cs, (W + cs - 1) // cs
    cell = (yy // cs) * nCx + (xx // cs)
    ckey = regT * (nCy * nCx) + cell                                                # one region's part of a cell
    uc, cinv = torch.unique(ckey, return_inverse=True)
    nc = len(uc)
    vl, wl, rl = [], [], []
    creg = uc // (nCy * nCx)
    ccell = uc % (nCy * nCx)
    cy, cx = ccell // nCx, ccell % nCx
    for vi in range(nV):
        wv = wgt[vi].float()
        csum = torch.zeros(nc, 3, device='cuda').index_add_(0, cinv, torch.nan_to_num(obs[vi].float()) * wv[:, None])
        cw = torch.zeros(nc, device='cuda').index_add_(0, cinv, wv)
        # the 3×3 neighbours of one region: look the neighbour keys up among the cells
        nsum, nw = csum.clone(), cw.clone()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = cy + dy, cx + dx
                okn = (ny >= 0) & (ny < nCy) & (nx >= 0) & (nx < nCx)
                nk = creg * (nCy * nCx) + ny.clamp(0, nCy - 1) * nCx + nx.clamp(0, nCx - 1)
                pos_ = torch.searchsorted(uc, nk).clamp(max=nc - 1)
                hit = okn & (uc[pos_] == nk)
                nsum[hit] += csum[pos_[hit]]
                nw[hit] += cw[pos_[hit]]
        m = cw > 0
        vl.append(torch.full((int(m.sum()),), vi, device='cuda', dtype=torch.long))
        wl.append((cw[m], nsum[m] / nw[m, None]))
        rl.append(creg[m])
    vi_ = torch.cat(vl)
    ow = torch.cat([w for w, _ in wl])
    ol = torch.cat([c for _, c in wl])
    orr = torch.cat(rl)
    nb_ab = int(256 // B) + 1
    bL = (ol[:, 0] / B).long().clamp(0, int(100 // B))
    ba = ((ol[:, 1] + 128) / B).long().clamp(0, nb_ab - 1)
    bb = ((ol[:, 2] + 128) / B).long().clamp(0, nb_ab - 1)
    nbins = (int(100 // B) + 1) * nb_ab * nb_ab
    key = orr * nbins + (bL * nb_ab + ba) * nb_ab + bb
    uk, inv = torch.unique(key, return_inverse=True)
    kw = torch.zeros(len(uk), device='cuda').index_add_(0, inv, ow)
    ksum = torch.zeros(len(uk), 3, device='cuda').index_add_(0, inv, ol * ow[:, None])
    kview = torch.zeros(len(uk), nV, device='cuda').index_add_(0, inv, torch.nn.functional.one_hot(vi_, nV).float() * ow[:, None])
    kreg = (uk // nbins).cpu().numpy()
    kw_np, kc = kw.cpu().numpy(), (ksum / kw[:, None].clamp(min=1e-9)).cpu().numpy()
    kv = (kview > 0.05 * kw[:, None]).sum(1).cpu().numpy()
    rw = np.bincount(kreg, weights=kw_np, minlength=nr)
    vote = float(os.environ.get('TEX_VOTE', '0.08'))
    groups = [[] for _ in range(nr)]                  # per region: (colour Lab, weight)
    gloss = np.zeros(nr)
    order = np.argsort(-kw_np)
    main = np.full((nr, 3), np.nan)
    for i in order:
        r = kreg[i]
        if np.isnan(main[r, 0]):
            main[r] = kc[i]
    for i in order:
        r = kreg[i]
        if kw_np[i] < vote * rw[r]:
            continue
        if kv[i] <= 1 and kc[i, 0] > main[r, 0] + 15 and nV > 1:
            gloss[r] += kw_np[i] / rw[r]               # a bright colour one view alone holds: a reflection
            continue
        groups[r].append((kc[i], kw_np[i]))
    # thin regions: no passing colour — the other views' 3DGS face patches, then the panel majority, then T0
    thin = [r for r in range(nr) if not groups[r]]
    gs_used = 0
    splat_dir = os.path.join(os.path.dirname(os.path.abspath(views_dir)), 'splat')
    if thin and os.path.isdir(splat_dir) and os.environ.get('TEX_GS', '1') == '1':
        from scipy.spatial import cKDTree
        cen_g = V_gen[F].mean(1)
        rad = 0.01 * float((V_gen.max(0) - V_gen.min(0)).max())
        tf = np.isin(reg, thin)
        box = (cen_g[tf].min(0) - 2 * rad, cen_g[tf].max(0) + 2 * rad)
        gs = []
        for vi, (name, _s, c2w, _S, _o, _p) in enumerate(views):
            if name == 'view03_azim270.png':
                continue
            try:
                g_ = gaussians_in_frame(splat_dir, views_dir, name, c2w, fov, V_gen, F, keep_box=box)
            except Exception as e:
                print(f'[texture] 3DGS {name}: not used ({e})', flush=True)
                g_ = None
            if g_ is not None and len(g_[0]):
                gs.append((cKDTree(g_[0]), g_[1]))
        for r in thin:
            fr_ = np.nonzero(reg == r)[0]
            fr_ = fr_[np.random.default_rng(0).choice(len(fr_), min(len(fr_), 200), replace=False)]
            cols = []
            for tree, glb_ in gs:
                hits = np.unique(np.concatenate([np.asarray(h, int) for h in tree.query_ball_point(cen_g[fr_], rad)] + [np.zeros(0, int)]))
                if len(hits) >= 20:
                    cols.append(np.median(glb_[hits], 0))
            if cols:
                groups[r].append((np.median(np.array(cols), 0), 1.0))
                gs_used += 1
    rec['regions_from_3dgs'] = gs_used
    panel = TC.panels_of(np.asarray(verts_glb, np.float64), F, float(os.environ.get('TEX_PANEL_DEG', '10')))
    # one palette over the passing colours (T1b's merging), every colour snapped to it
    allg = [(c, w) for r in range(nr) for c, w in groups[r]]
    if allg:
        pal, share = palette_of(np.array([c for c, _ in allg], np.float64), np.array([w for _, w in allg]),
                                int(os.environ.get('TEX_PAL_K', '16')))
    else:
        pal, share = lab_of(gtex[cov].mean(0, keepdim=True).cpu().numpy()), np.ones(1)
    snap = lambda c: int(np.linalg.norm(pal - np.asarray(c)[None], axis=1).argmin())
    rgroups = [sorted({snap(c) for c, _ in groups[r]}) for r in range(nr)]
    rmain = np.array([snap(max(groups[r], key=lambda t: t[1])[0]) if groups[r] else -1 for r in range(nr)])
    # panel majority for the regions still without a colour, then the generator's colour
    k = len(pal)
    fmain = rmain[reg]
    pv = np.zeros((int(panel.max()) + 1, k))
    okf = fmain >= 0
    np.add.at(pv, (panel[okf], fmain[okf]), farea[okf])
    for r in range(nr):
        if rmain[r] >= 0:
            continue
        fr_ = np.nonzero(reg == r)[0]
        pvr = pv[panel[fr_]].sum(0)
        if pvr.sum() > 0:
            rmain[r] = int(pvr.argmax())
        else:
            rmain[r] = snap(np.median(fc[fr_], 0))
        rgroups[r] = [rmain[r]]
    # paint: an observed texel the passing colour of its region nearest its own observation; else the main colour
    palt = torch.tensor(pal, device='cuda')
    lab_t = torch.full((T,), -1, dtype=torch.long, device='cuda')
    maxg = max(len(g) for g in rgroups)
    gtab = torch.full((nr, maxg), -1, dtype=torch.long, device='cuda')
    for r, g in enumerate(rgroups):
        gtab[r, :len(g)] = torch.tensor(g, device='cuda')
    # (10-29) a texel judged by its cell's mean observation (TEX_CELL² texels of its region), not its own pixel: a
    # drawing's weathering specks are no paint; lines wider than a cell stay
    sv = seenT.float()
    cms = torch.zeros(nc, 3, device='cuda').index_add_(0, cinv, torch.nan_to_num(bobs) * sv[:, None])
    cmw = torch.zeros(nc, device='cuda').index_add_(0, cinv, sv)
    bobs = torch.where((cmw[cinv] > 0)[:, None], cms[cinv] / cmw[cinv].clamp(min=1)[:, None], bobs)
    cand = gtab[regT]                                                               # [T, maxg]
    d = torch.where(cand >= 0, (palt[cand.clamp(min=0)] - torch.nan_to_num(bobs)[:, None]).norm(dim=-1), torch.full(cand.shape, 1e9, device='cuda'))
    near = cand.gather(1, d.argmin(1, keepdim=True))[:, 0]
    rm_t = torch.tensor(rmain, device='cuda').long()[regT]
    lab_t = torch.where(seenT, near, rm_t)
    rec.update(regions=nr, seen_texels=round(float(seenT.float().mean()), 3), palette_colours=k)
    cov_np = cov.cpu().numpy()
    lab_img = -np.ones((H, W), int)
    lab_img[cov_np] = lab_t.cpu().numpy()
    isl = int(round(float(os.environ.get('TEX_ISLAND', '400')) * (H / 4096) ** 2))
    for j in range(k):
        cc, n_ = ndimage.label(lab_img == j)
        if not n_:
            continue
        sz = np.bincount(cc.ravel())
        small = np.isin(cc, np.nonzero(sz < isl)[0][1:])
        ring = ndimage.binary_dilation(small) & ~small & (lab_img >= 0)
        if small.any() and ring.any():
            idx = ndimage.distance_transform_edt(~ring, return_distances=False, return_indices=True)
            lab_img[small] = lab_img[idx[0][small], idx[1][small]]
    rgb_p = np.clip(cv2.cvtColor(pal.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(-1, 3), 0, 1)
    out = np.zeros((H, W, 3), np.uint8)
    out[cov_np] = (rgb_p[lab_img[cov_np]] * 255).round().astype(np.uint8)
    if os.environ.get('TEX_SNAP', '0') != '1':
        # (10-29 user: the palette posterised everything; Meshy's base colour is continuous) a seen texel keeps its
        # cell's observed colour, continuous; only an unseen texel takes its region's voted colour (not the
        # generator's blotches)
        cl = torch.nan_to_num(bobs).cpu().numpy()
        rgb_c = np.clip(cv2.cvtColor(cl.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(-1, 3), 0, 1)
        seen_np = seenT.cpu().numpy()
        cur = out[cov_np]
        cur[seen_np] = (rgb_c[seen_np] * 255).round().astype(np.uint8)
        out[cov_np] = cur
        # (10-29 user: the cells showed as blocks — pixel-art) the colour smoothed over TEX_SMOOTH (3) texels inside
        # the covered texels (normalised; the gutters lend nothing)
        sg = float(os.environ.get('TEX_SMOOTH', '3')) * (H / 4096)
        if sg > 0:
            m = cov_np.astype(np.float32)
            num = cv2.GaussianBlur(out.astype(np.float32) * m[..., None], (0, 0), sg)
            den = cv2.GaussianBlur(m, (0, 0), sg)[..., None]
            sm = np.clip(num / np.maximum(den, 1e-6), 0, 255).astype(np.uint8)
            out[cov_np] = sm[cov_np]
    # roughness: the reflections left out of the vote, and the views' lightness spread
    Lw = torch.nan_to_num(obs[..., 0].float(), nan=-1)
    spread_t = torch.where((wgt > 0).sum(0) > 1, Lw.max(0).values - torch.where(wgt > 0, Lw, torch.full_like(Lw, 1e9)).min(0).values,
                           torch.zeros(T, device='cuda'))
    rs = np.bincount(regT.cpu().numpy(), weights=spread_t.cpu().numpy(), minlength=nr) / np.maximum(np.bincount(regT.cpu().numpy(), minlength=nr), 1)
    gl = np.clip(gloss * 2 + rs / 30, 0, 1)
    rr = np.clip(0.7 - 0.58 * gl, 0.12, 0.7).astype(np.float32)
    # T2 (10-29, minimal): metallic per region — a light, grey (low chroma), glossy region is metal (chrome, steel)
    rcol = np.array([pal[rmain[r]] for r in range(nr)])
    chroma = np.linalg.norm(rcol[:, 1:], axis=1)
    rm = ((rcol[:, 0] > 60) & (chroma < 8) & (rr < 0.35)).astype(np.float32)
    rough = np.full((H, W), 0.5, np.float32)
    metal = np.zeros((H, W), np.float32)
    rt = regT.cpu().numpy()
    rough[cov_np] = rr[rt]
    metal[cov_np] = rm[rt]
    # T4 (10-29, minimal): UV island borders — texels of two islands at one surface point take their mean colour, so a
    # seam does not step; then the gutters padded
    isl, _ = ndimage.label(cov_np)
    edge = cov_np & ~ndimage.binary_erosion(cov_np)
    ey, ex = np.nonzero(edge)
    if len(ey) > 1:
        from scipy.spatial import cKDTree
        pos_img = np.zeros((H, W, 3), np.float32)
        pos_img[cov_np] = pos.cpu().numpy()
        P_e = pos_img[ey, ex]
        pairs = cKDTree(P_e).query_pairs(0.6 / max(H, W), output_type='ndarray')
        if len(pairs):
            diff = isl[ey[pairs[:, 0]], ex[pairs[:, 0]]] != isl[ey[pairs[:, 1]], ex[pairs[:, 1]]]
            pairs = pairs[diff]
            if len(pairs):
                a_, b_ = pairs[:, 0], pairs[:, 1]
                m_ = ((out[ey[a_], ex[a_]].astype(np.float32) + out[ey[b_], ex[b_]].astype(np.float32)) / 2).astype(np.uint8)
                out[ey[a_], ex[a_]] = m_
                out[ey[b_], ex[b_]] = m_
                rec['seam_pairs'] = int(len(pairs))
    if (~cov_np).any():
        _, (iy, ix) = ndimage.distance_transform_edt(~cov_np, return_indices=True)
        out[~cov_np] = out[iy[~cov_np], ix[~cov_np]]
        rough[~cov_np] = rough[iy[~cov_np], ix[~cov_np]]
        metal[~cov_np] = metal[iy[~cov_np], ix[~cov_np]]
    rec['metal_regions'] = int(rm.sum())
    rec['palette'] = ['#' + ''.join(f'{int(round(v * 255)):02x}' for v in c_) + f' {s_:.1%}' for c_, s_ in zip(rgb_p, share)]
    print(f'[texture] regions: {json.dumps(rec, ensure_ascii=False)}', flush=True)
    return out, (rough, metal), rec
