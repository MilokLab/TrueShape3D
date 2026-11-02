"""The baked texture's colours from the drawn views themselves (bake.py: project, then match; 10-15 user: the generator's colours
fell short of the sheet — "an eyedropper on the original"). Two ways, tried side by side:

  match    the generator's texture kept, its colours moved to the drawn object's: in CIE Lab, the lightness by histogram
           matching and the chroma a / b by mean and spread, fitted on the texels the bake wrote and on the views'
           object pixels (the old v1 color_fix.py, TRELLIS: its colours came out ≈ 0.4 of the input's)
  project  each texel's colour read from the original sheet where the views see it: the texel's 3D point (the mesh rasterised in UV space)
           projected with each view's fitted camera, kept where that view's depth buffer shows this surface (not one
           in front of it), the sheet's object mask covers it and the view faces it within 60° (TEX_PROJ_MINCOS); of
           those, the views within 85 % of the most squarely facing one (TEX_PROJ_REL) blended by |cos|⁴; a texel no view sees keeps the generator's colour. The mirrored side (view03, the
           side view flipped) is used too unless TEX_PROJ_MIRROR=0.
           Registered first (10-18, the one texture line): per view our shape in the generator's colours (matched to
           the sheet) is rendered and a dense flow (OpenCV DIS) found from it to the drawing; each texel takes the
           picture's colour where the flow carries its pixel, blending to the generator's colour as the moved picture
           and our render disagree (grey difference 30 → 75) — the owl's side picture no longer prints its eye on our
           head's side, and no patchwork of hard cuts.

Frames: to_glb's mesh before bake.py's ROT is (x, z, −y) of the generator's (x, y, z); the views' cameras work on
W = (x, −z, y) as zoom_check.render does.
"""
import json
import os

import numpy as np
import torch
from PIL import Image


def _views(views_dir, mirror=True):
    """Per view with a picture (the drawn ones; the mirrored side too): (name, the original sheet's own pixels of that
    panel — view*_src.png, cut from the sheet as it is, RGBA float 0–1, the mirrored side flipped —, c2w, the frame
    S of the view picture, and where prepare_views placed the cut in it: offset (x, y) and placed size (w, h)).
    The colours are read from the sheet itself, not from the 1024 view picture (resized, its lines thickened, its
    ground shadow taken out — 10-15 user: "the raw image")."""
    vj = json.load(open(os.path.join(views_dir, 'views.json')))
    meta = json.load(open(os.path.join(views_dir, 'transforms.json')))
    info = {v['file']: v for v in vj['views'].values()}
    real = set(vj['real'])
    out = []
    for f in meta['frames']:
        name = f['file_path']
        sp = os.path.join(views_dir, name[:-4] + '_src.png')
        # of the stand-ins only the mirrored side (view03) is a colour source: a rear stand-in is the front flipped
        # (prepare_views, for the hull of a sheet without a rear) and would paint the front's picture on the back
        if name not in info or not os.path.exists(sp) or (name not in real and (not mirror or name != 'view03_azim270.png')):
            continue
        from image_to_3d.repair import zoom_check as ZC
        src8, off, placed = ZC.sheet_source(views_dir, name)       # (the close-up comparison's own placement)
        S = Image.open(os.path.join(views_dir, name)).size[0]
        out.append((name, src8.astype(np.float32) / 255, np.array(f['transform_matrix'], np.float64), S, off, placed))
    return out, float(meta['camera_angle_x'])


def match(tex, used, views_dir):
    """tex uint8 [H, W, 3], used bool [H, W] (texels the bake wrote) → tex with the views' object colour statistics."""
    import cv2
    ref = []
    for _, im, *_ in _views(views_dir, mirror=False)[0]:
        rgb = (im[..., :3] * 255).astype(np.uint8)
        lab = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2LAB).reshape(-1, 3)
        ref.append(lab[(im[..., 3] > 0.8).reshape(-1)])
    ref = np.concatenate(ref).astype(np.float64)
    lab = cv2.cvtColor(np.ascontiguousarray(tex), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float64)
    u = used.reshape(-1)
    out = lab.copy()
    q = np.linspace(0, 1, 1025)
    out[:, 0] = np.interp(lab[:, 0], np.quantile(lab[u, 0], q), np.quantile(ref[:, 0], q))
    for c in (1, 2):
        s_mu, s_sd = lab[u, c].mean(), lab[u, c].std() + 1e-6
        out[:, c] = (lab[:, c] - s_mu) * (ref[:, c].std() / s_sd) + ref[:, c].mean()
    rgb = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8).reshape(tex.shape), cv2.COLOR_LAB2RGB)
    print(f'[texture] match: texture mean RGB {tex[used].mean(0).round(1)} → {rgb[used].mean(0).round(1)}', flush=True)
    return rgb


def calibrate(gen, sheet, bins=24):
    """A colour correction from paired samples (each a texel seen by the views: the generator's colour, the sheet's
    there), RGB 0–1 [N, 3] → a function on torch RGB [M, 3]. In CIE Lab: the lightness by a monotone curve through
    the bins' medians (beyond the paired range shifted as at its end — a dark part no view saw stays dark), the
    chroma a / b shifted by the median difference (never spread wider)."""
    import cv2
    lab = lambda x: cv2.cvtColor(np.ascontiguousarray(x.reshape(-1, 1, 3), np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    g, t = lab(gen), lab(sheet)
    edges = np.unique(np.quantile(g[:, 0], np.linspace(0, 1, bins + 1)))
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (g[:, 0] >= lo) & (g[:, 0] <= hi)
        if m.sum() >= 20:
            xs.append(float(np.median(g[m, 0])))
            ys.append(float(np.median(t[m, 0])))
    if len(xs) < 2:
        return lambda c: c
    xs, ys = np.array(xs), np.maximum.accumulate(np.array(ys))
    da, db = float(np.median(t[:, 1] - g[:, 1])), float(np.median(t[:, 2] - g[:, 2]))
    print(f'[texture] calibrate on {len(g):,} seen texels: lightness {xs[0]:.0f}→{ys[0]:.0f} … {xs[-1]:.0f}→{ys[-1]:.0f}, '
          f'a {da:+.1f}, b {db:+.1f}', flush=True)

    def apply(c):
        x = lab(c.cpu().numpy())
        L = x[:, 0]
        y = np.interp(L, xs, ys)
        y = np.where(L < xs[0], L + (ys[0] - xs[0]), np.where(L > xs[-1], L + (ys[-1] - xs[-1]), y))
        x = np.stack([np.clip(y, 0, 100), x[:, 1] + da, x[:, 2] + db], 1).astype(np.float32)
        rgb = cv2.cvtColor(x.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
        return torch.tensor(np.clip(rgb, 0, 1), device=c.device, dtype=c.dtype)
    return apply


def _uv_raster(uv, faces, H, W):
    """The mesh drawn in its UV layout at the texture's size: per texel its triangle (−1 none) and barycentrics, rows
    as the texture image (row 0 = v 1)."""
    from image_to_3d import raster as dr
    ctx = dr.RasterizeCudaContext()
    u = torch.tensor(uv, dtype=torch.float32, device='cuda')
    clip = torch.stack([u[:, 0] * 2 - 1, u[:, 1] * 2 - 1, torch.zeros_like(u[:, 0]), torch.ones_like(u[:, 0])], 1)[None]
    ft = torch.tensor(faces, dtype=torch.int32, device='cuda')
    rast, _ = dr.rasterize(ctx, clip.contiguous(), ft, (H, W))
    return dr, rast.flip(1), ft


def gen_render(tex, uv, V_gen, F, c2w, fov, S):
    """The shape in the generator's own colours (tex, UV) under a view's camera at S² (rows top-down, as the view
    pictures) → (RGB float [S, S, 3], covered bool [S, S]). The camera as zoom_check.render."""
    from image_to_3d import raster as dr
    ctx = dr.RasterizeCudaContext()
    P = torch.tensor(V_gen, dtype=torch.float32, device='cuda')
    W = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
    Ft = torch.tensor(F, dtype=torch.int32, device='cuda')
    w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
    c = W @ w2c[:3, :3].T + w2c[:3, 3]
    f = 1.0 / np.tan(fov / 2)
    w = -c[:, 2]
    clip = torch.stack([f * c[:, 0], f * c[:, 1], (w - 2.0) / 3.0 * w, w], 1)[None].contiguous()
    rast, _ = dr.rasterize(ctx, clip, Ft, (S, S))
    u, _ = dr.interpolate(torch.tensor(uv, dtype=torch.float32, device='cuda')[None].contiguous(), rast, Ft)
    t = torch.tensor(tex, device='cuda').permute(2, 0, 1)[None].float() / 255
    g = torch.stack([u[0, ..., 0] * 2 - 1, (1 - u[0, ..., 1]) * 2 - 1], -1)[None]
    img = torch.nn.functional.grid_sample(t, g, mode='bilinear', align_corners=False)[0].permute(1, 2, 0)
    cov = rast[0, ..., 3] > 0
    img = torch.where(cov[..., None], img, torch.full_like(img, 40 / 255))
    out = img.flip(0).cpu().numpy(), cov.flip(0).cpu().numpy()
    del ctx
    return out


def register(picture, render, cov):
    """Where each of our shape's pixels (render, the generator's colours) finds its feature in the drawn picture:
    (flow [S, S, 2] render → picture in px, trusted bool [S, S]). Dense optical flow (OpenCV DIS, no learned weights)
    on equalised greys, both backgrounds the same; trusted where the flow back from the picture returns within
    TEX_REG_FB px and the move is under TEX_REG_MAX of the picture (10-18: the projection put the picture's pixels
    exactly where they lie — the owl's side picture drew its eye, in profile, where our head has its side; projected
    through the flow the eye lands where the generator, consistent in 3D, put it)."""
    import cv2
    S = render.shape[0]
    a = picture[..., 3] > 0.5
    pg = np.where(a, cv2.cvtColor((picture[..., :3] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), 40).astype(np.uint8)
    rg = np.where(cov, cv2.cvtColor((render * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), 40).astype(np.uint8)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    pg, rg = cl.apply(pg), cl.apply(rg)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    f_rp = dis.calc(rg, pg, None)
    f_pr = dis.calc(pg, rg, None)
    yy, xx = np.mgrid[:S, :S].astype(np.float32)
    back = cv2.remap(f_pr, xx + f_rp[..., 0], yy + f_rp[..., 1], cv2.INTER_LINEAR)
    err = np.linalg.norm(f_rp + back, axis=-1)
    mag = np.linalg.norm(f_rp, axis=-1)
    big = mag > float(os.environ.get('TEX_REG_MAX', '0.05')) * S
    good = cov & (err <= float(os.environ.get('TEX_REG_FB', '3'))) & ~big
    # (10-18, the user: trusting only `good` left half the texels to the generator — blurred, whatever the threshold)
    # the flow where it wavered (a plain patch, little to lock on) taken from the good flow around it (normalised
    # Gaussian, TEX_REG_SIGMA px); refused only where it truly conflicts — the way back off by more than
    # TEX_REG_REJECT px or a move too large (the side picture's eye on our head's side)
    sg = float(os.environ.get('TEX_REG_SIGMA', '8'))
    wgt = cv2.GaussianBlur(good.astype(np.float32), (0, 0), sg)
    fs = np.stack([cv2.GaussianBlur(f_rp[..., k] * good, (0, 0), sg) for k in range(2)], -1) / np.maximum(wgt, 1e-6)[..., None]
    flow = np.where(good[..., None], f_rp, fs).astype(np.float32)
    # (10-18, the user: borrowing the flow brought the side eye back — a wavering flow and a real conflict look alike
    # to the way back) the judge is what the flow leaves: the picture moved by it against our render, the grey
    # difference averaged over TEX_REG_WIN px. A plain patch drawn plain stays near; the side picture's eye over our
    # head's smooth side does not — refused (the generator's colour there)
    pw = cv2.remap(pg, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR)
    res = cv2.GaussianBlur(np.abs(pw.astype(np.float32) - rg.astype(np.float32)), (0, 0), float(os.environ.get('TEX_REG_WIN', '4')))
    # not a cut but a blend (10-18, the user: a hard refusal left a patchwork of picture and generator colours): the
    # picture fully up to TEX_REG_RES, fading to the generator's by TEX_REG_RES_HI (wide — the picture's colours kept
    # as much as the conflict allows)
    lo_, hi_ = float(os.environ.get('TEX_REG_RES', '30')), float(os.environ.get('TEX_REG_RES_HI', '75'))
    soft = np.clip((hi_ - res) / max(hi_ - lo_, 1e-6), 0, 1).astype(np.float32)
    ok = cov & ~big & (wgt > 0.05)
    return flow, ok, np.where(ok, soft, 0).astype(np.float32)


def palette(views_dir):
    """The sheet's own colours: its drawn objects' pixels (the views' cut-outs, alpha > 0.8) in CIE Lab, k-means into
    TEX_PAL_K (12), centres closer than TEX_PAL_MERGE (ΔE 8) merged by their pixel counts, those under TEX_PAL_MIN
    (0.3 %) of the pixels dropped → (Lab [n, 3], RGB 0–1 [n, 3], share [n])."""
    import cv2
    px = []
    for _, im, *_ in _views(views_dir, mirror=False)[0]:
        a = im[..., 3] > 0.8
        px.append(im[..., :3][a])
    px = np.concatenate(px).astype(np.float32)
    rng = np.random.default_rng(0)
    px = px[rng.choice(len(px), min(len(px), 400000), replace=False)]
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    k = int(os.environ.get('TEX_PAL_K', '12'))
    _, lb, cen = cv2.kmeans(lab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2), 3,
                            cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lb.reshape(-1), minlength=k).astype(np.float64)
    cen = cen.astype(np.float64)
    merge = float(os.environ.get('TEX_PAL_MERGE', '8'))
    while True:
        d = np.linalg.norm(cen[:, None] - cen[None], axis=-1) + np.eye(len(cen)) * 1e9
        i, j = np.unravel_index(np.argmin(d), d.shape)
        if d[i, j] >= merge:
            break
        cen[i] = (cen[i] * cnt[i] + cen[j] * cnt[j]) / (cnt[i] + cnt[j])
        cnt[i] += cnt[j]
        cen, cnt = np.delete(cen, j, 0), np.delete(cnt, j)
    # (T1b, 10-29) one paint lit and shaded is two clusters of one chroma at two lightnesses (the shuttle's white body:
    # #dbdceb and #b4b5bd): centres within TEX_PAL_AB (6) in a/b and TEX_PAL_L (16) in L are one colour, the more
    # frequent one's
    mab, mL = float(os.environ.get('TEX_PAL_AB', '6')), float(os.environ.get('TEX_PAL_L', '16'))
    while len(cen) > 1:
        dab = np.linalg.norm(cen[:, None, 1:] - cen[None, :, 1:], axis=-1)
        dl = np.abs(cen[:, None, 0] - cen[None, :, 0])
        ok = (dab < mab) & (dl < mL) & ~np.eye(len(cen), dtype=bool)
        if not ok.any():
            break
        i, j = np.unravel_index(np.argmin(np.where(ok, dab + dl, 1e9)), ok.shape)
        hi_, lo_ = (i, j) if cnt[i] >= cnt[j] else (j, i)
        cnt[hi_] += cnt[lo_]
        cen, cnt = np.delete(cen, lo_, 0), np.delete(cnt, lo_)
    keep = cnt / cnt.sum() >= float(os.environ.get('TEX_PAL_MIN', '0.003'))
    cen, cnt = cen[keep], cnt[keep]
    rgb = cv2.cvtColor(cen.astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)
    share = cnt / cnt.sum()
    print(f'[texture] palette: {len(cen)} colours from the sheet — ' + ', '.join(
        f'#{"".join(f"{int(round(c * 255)):02x}" for c in np.clip(x, 0, 1))} {s_:.1%}' for x, s_ in zip(rgb, share)), flush=True)
    return cen.astype(np.float32), np.clip(rgb, 0, 1).astype(np.float32), share


def _box(x, r):
    """Box sum of [C, H, W] over (2r+1)² by summed-area tables."""
    c = torch.nn.functional.pad(x, (r + 1, r, r + 1, r)).cumsum(1).cumsum(2)
    return c[:, 2 * r + 1:, 2 * r + 1:] - c[:, :-2 * r - 1, 2 * r + 1:] - c[:, 2 * r + 1:, :-2 * r - 1] + c[:, :-2 * r - 1, :-2 * r - 1]


def _guided(I, P, M, r, eps):
    """He et al.'s guided filter of each P[c] by the grey guide I, normalised by the mask-weights M (each texel's say;
    0 off the charts — the gutters lend nothing)."""
    n = _box(M[None], r)[0].clamp(min=1e-6)
    mean = lambda x: _box(x * M, r) / n
    mI = mean(I[None])[0]
    vI = mean((I * I)[None])[0] - mI * mI
    mP = mean(P)
    cIP = mean(I[None] * P) - mI[None] * mP
    a = cIP / (vI[None] + eps)
    b = mP - a * mI[None]
    return mean(a) * I[None] + mean(b)


def panels_of(V, F, deg):
    """The surface split at its folds: faces joined across edges folding less than deg (the vertices merged by
    position — a UV seam is no fold) → panel id per face."""
    import trimesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    q = np.round(V / max(float(np.ptp(V, 0).max()), 1e-12) * 2 ** 22).astype(np.int64)
    _, top = np.unique(q, axis=0, return_inverse=True)
    m = trimesh.Trimesh(np.zeros((top.max() + 1, 3)), top.reshape(-1)[F], process=False)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20)
    adj = m.face_adjacency
    ok = (fn[adj[:, 0]] * fn[adj[:, 1]]).sum(1) >= np.cos(np.radians(deg))
    a = adj[ok]
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(len(F), len(F))), directed=False)
    return lab


def repaint(img, cov, conf, pal, tid=None, panel=None):
    """The texture painted again in the palette's colours (10-28 user): each texel takes ONE sheet colour, chosen by
    cost-volume filtering (Hosni et al. 2011 — a fast stand-in for a labelling MRF): per palette colour, its squared Lab
    distance to the texel's colour (the views' where they see it, the calibrated generator's elsewhere; capped at
    ΔE 40), each texel's say weighted by how much of its colour is the views' (0.3 + 0.7 · conf), filtered by a
    guided filter on the texel colours' lightness — a texel's choice follows its neighbours within one colour region,
    never across a drawn edge — and the cheapest colour taken. No colour the sheet does not have; the gutters lend
    nothing.  img [H, W, 3] 0–1 (cuda), cov [H, W] bool, conf [H, W] → [H, W, 3]."""
    import cv2
    pal_lab, pal_rgb, _ = pal
    H, W = cov.shape
    lab = torch.tensor(cv2.cvtColor(np.ascontiguousarray(img.cpu().numpy(), np.float32), cv2.COLOR_RGB2LAB), device='cuda')
    r = max(1, int(round(float(os.environ.get('TEX_REPAINT_R', '4')) * H / 4096)))
    eps = float(os.environ.get('TEX_REPAINT_EPS', '1e-3'))
    M = cov.float() * (0.3 + 0.7 * conf)
    I = lab[..., 0] / 100
    best, arg = torch.full((H, W), 1e9, device='cuda'), torch.zeros((H, W), dtype=torch.long, device='cuda')
    for i, c in enumerate(pal_lab):
        cost = ((lab - torch.tensor(c, device='cuda')) ** 2).sum(-1).clamp(max=40.0 ** 2) / 40.0 ** 2
        f = _guided(I, cost[None], M, r, eps)[0]
        upd = f < best
        best, arg = torch.where(upd, f, best), torch.where(upd, torch.full_like(arg, i), arg)
    if tid is not None and panel is not None and os.environ.get('TEX_PANEL', '1') == '1':
        # (T1b, 10-29) the texels no view sees surely (conf < 0.5) take the colour most of their panel's surely seen
        # texels have, when the panel has at least TEX_PANEL_MIN (200) of them — the generator's blotches inside one
        # painted panel are its paint; the seen texels keep their own (the drawn details stay)
        pid = torch.full((H, W), -1, dtype=torch.long, device='cuda')
        pid[cov] = torch.tensor(panel, device='cuda').long()[tid[cov]]
        seen = cov & (conf >= 0.5)
        k = len(pal_lab)
        np_ = int(panel.max()) + 1
        votes = torch.zeros(np_ * k, device='cuda').index_add_(0, pid[seen] * k + arg[seen], torch.ones(int(seen.sum()), device='cuda')).reshape(np_, k)
        maj = votes.argmax(1)
        enough = votes.sum(1) >= float(os.environ.get('TEX_PANEL_MIN', '200'))
        unseen = cov & ~seen & (pid >= 0)
        take = unseen & enough[pid.clamp(min=0)]
        arg = torch.where(take, maj[pid.clamp(min=0)], arg)
        print(f'[texture] panels: {np_:,} by folds over {os.environ.get("TEX_PANEL_DEG", "10")}°, {float(take.sum() / cov.sum()):.1%} of '
              f'the texels took their panel\'s colour', flush=True)
    out = torch.tensor(pal_rgb, device='cuda')[arg]
    share = torch.bincount(arg[cov], minlength=len(pal_lab)).float() / cov.sum()
    print(f'[texture] repaint: radius {r} texels — share per colour ' + ' '.join(f'{float(s_):.1%}' for s_ in share), flush=True)
    return torch.where(cov[..., None], out, img)


def project(tex, uv, verts_glb, faces, normals_glb, views_dir, base_used, master=None):
    """tex uint8 [H, W, 3] (the generator's bake), the to_glb mesh (pre-ROT) → (tex with the views' colours where they
    see the surface, share of the used texels coloured from the views).
    master (11-02 user): dict(point [k, 3] the covered texels' points on the dense master and normal [k, 3] its face's,
    both to_glb's frame, as torch; V, F the master in the generator's frame) — each texel projected from its master
    point, seen or hidden by the master's depth: a cut LOD's own surface (10k faces from 700k) stands off the master and
    read the pictures off it."""
    from image_to_3d.repair import zoom_check as ZC
    H, W = tex.shape[:2]
    dr, rast, ft = _uv_raster(uv, faces, H, W)
    G = torch.tensor(verts_glb, dtype=torch.float32, device='cuda')
    P = torch.stack([G[:, 0], -G[:, 2], G[:, 1]], 1)                     # generator frame
    Wv = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)                    # the cameras' frame (zoom_check.render)
    Ng = torch.tensor(normals_glb, dtype=torch.float32, device='cuda')
    Np = torch.stack([Ng[:, 0], -Ng[:, 2], Ng[:, 1]], 1)
    Nw = torch.nn.functional.normalize(torch.stack([Np[:, 0], -Np[:, 2], Np[:, 1]], 1), dim=1)
    cov = rast[0, ..., 3] > 0
    pos, _ = dr.interpolate(Wv[None].contiguous(), rast.contiguous(), ft)
    nrm, _ = dr.interpolate(Nw[None].contiguous(), rast.contiguous(), ft)
    pos, nrm = pos[0][cov], torch.nn.functional.normalize(nrm[0][cov], dim=1)
    V_gen, F = P.cpu().numpy().astype(np.float64), np.asarray(faces)
    V_dep, F_dep = V_gen, F                                               # (the mesh the views' depth is drawn from)
    if master is not None:
        q, qn = master['point'].float(), master['normal'].float()
        pos = torch.stack([q[:, 0], -q[:, 1], -q[:, 2]], 1)                # (to_glb's (x, z, −y) → the cameras' frame)
        nrm = torch.nn.functional.normalize(torch.stack([qn[:, 0], -qn[:, 1], -qn[:, 2]], 1), dim=1)
        V_dep, F_dep = np.asarray(master['V'], np.float64), np.asarray(master['F'])
    extent = float((V_gen.max(0) - V_gen.min(0)).max())
    tol = float(os.environ.get('TEX_PROJ_TOL', '0.004')) * extent
    # (10-15 user: a tail plate took stripes from the views that see it nearly edge-on — the struts drawn in front of it)
    # a view counts only where it faces the surface within TEX_PROJ_MINCOS (|cos|, default 0.5 = 60°), and only the
    # views within TEX_PROJ_REL (default 0.85) of the texel's best one are blended
    mincos = float(os.environ.get('TEX_PROJ_MINCOS', '0.5'))
    rel = float(os.environ.get('TEX_PROJ_REL', '0.85'))
    W_, C_, SW_ = [], [], []
    views, fov = _views(views_dir, mirror=os.environ.get('TEX_PROJ_MIRROR', '1') == '1')
    f = 1.0 / np.tan(fov / 2)
    tex_m = match(tex, cov.cpu().numpy(), views_dir)                      # the generator's colours as the sheet's
    for name, src, c2w, S, off, placed in views:
        _, dep, _ = ZC.render(V_dep, F_dep, c2w, fov, S)                    # this view's depth buffer (rows top-down)
        dep = torch.tensor(dep, device='cuda')
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
        c = pos @ w2c[:3, :3].T + w2c[:3, 3]
        w = -c[:, 2]
        x, y = f * c[:, 0] / w, f * c[:, 1] / w
        col, row = (x + 1) / 2 * S, (1 - y) / 2 * S
        ci, ri = col.long().clamp(0, S - 1), row.long().clamp(0, S - 1)
        inside = (x.abs() < 1) & (y.abs() < 1) & (w > 0)
        seen = inside & ((w - dep[ri, ci]).abs() <= tol)
        cam = torch.tensor(c2w[:3, 3], dtype=torch.float32, device='cuda')
        cosv = (nrm * torch.nn.functional.normalize(cam[None] - pos, dim=1)).sum(1).abs()
        # the picture's feature for this texel: where the flow from our shape (in the generator's colours) to the
        # drawing takes its pixel; untrusted flow — this view gives the texel nothing
        from PIL import Image
        rend, rcov = gen_render(tex_m, uv, V_gen, F, c2w, fov, S)
        pic = np.asarray(Image.open(os.path.join(views_dir, name)).convert('RGBA'), np.float32) / 255
        flow, trust, soft = register(pic, rend, rcov)
        fl = torch.tensor(flow, device='cuda')
        seen = seen & torch.tensor(trust, device='cuda')[ri, ci]
        SW_.append(torch.tensor(soft, device='cuda')[ri, ci])
        col, row = col + fl[ri, ci, 0], row + fl[ri, ci, 1]
        print(f'[texture] register {name}: flow on {trust.sum() / max(rcov.sum(), 1):.1%} of our pixels, picture weight '
              f'mean {soft[trust].mean() if trust.any() else 0:.2f}, median move '
              f'{np.median(np.linalg.norm(flow[trust], axis=-1)) if trust.any() else 0:.1f} px', flush=True)
        # the view picture's position → the sheet's own pixel (prepare_views pasted the cut, resized to `placed`, at `off`)
        hs, ws = src.shape[:2]
        sx = (col - off[0]) * (ws / placed[0])
        sy = (row - off[1]) * (hs / placed[1])
        img = torch.tensor(src, device='cuda').permute(2, 0, 1)[None]
        g = torch.stack([sx / ws * 2 - 1, sy / hs * 2 - 1], 1)[None, None]        # bilinear on the sheet's pixels
        smp = torch.nn.functional.grid_sample(img, g, mode='bilinear', align_corners=False, padding_mode='zeros')[0, :, 0].T
        ok = seen & (smp[:, 3] > 0.5) & (cosv > mincos)
        W_.append(torch.where(ok, cosv, torch.zeros_like(cosv)))
        C_.append(smp[:, :3])
        print(f'[texture] project {name}: {int(ok.sum()):,} of {len(pos):,} texels seen', flush=True)
    Wm = torch.stack(W_)                                                  # [views, texels]
    best = Wm.max(0).values
    Wm = torch.where(Wm >= rel * best[None], Wm ** 4, torch.zeros_like(Wm)) * (best[None] > 0)
    wsum = Wm.sum(0)
    # (registration) each view's picture weighted by how well its moved picture agrees with our shape; the texel's
    # own picture share = that weight over its views — the rest the generator's colour, blended, not cut
    Sw = torch.stack(SW_)
    conf = (Wm * Sw).sum(0) / wsum.clamp(min=1e-9)
    Wm = Wm * Sw.clamp(min=1e-3)
    wsum = Wm.sum(0)
    acc = (Wm[..., None] * torch.stack(C_)).sum(0)
    del W_, C_, Wm
    out = torch.tensor(tex, device='cuda').float() / 255
    got = (wsum > 0) & (conf > 0)
    flat = out.reshape(-1, 3)
    idx = torch.nonzero(cov.reshape(-1))[:, 0]
    proj = (acc[got] / wsum[got, None]).clamp(0, 1)
    c_ = conf[got, None]
    # the generator's colours brought to the sheet's on the texels both see, then applied to every texel (10-20: the
    # match after the projection moved the whole texture's distribution onto the views' visible pixels — a shuttle's
    # black underside, seen by no view, came out light and its white body green-grey and blotchy)
    sure = conf[got] >= 0.5
    if int(sure.sum()) >= 2000:
        flat[idx] = calibrate(flat[idx[got]][sure].cpu().numpy(), proj[sure].cpu().numpy())(flat[idx])
    flat[idx[got]] = c_ * proj + (1 - c_) * flat[idx[got]]
    share = float(conf.sum() / max(len(conf), 1))
    print(f'[texture] project: {share:.1%} of the used texels\' colour from the views (weighted), the rest the generator\'s', flush=True)
    if os.environ.get('TEX_REPAINT', '0') == '1':
        # (10-28 user) not the pictures pasted on but the surface painted again in the sheet's own colours
        cmap = torch.zeros(H * W, device='cuda')
        cmap[idx[got]] = conf[got]
        tid = rast[0, ..., 3].long() - 1                                  # (rows as the texture: _uv_raster flipped them)
        panel = panels_of(np.asarray(verts_glb, np.float64), np.asarray(faces), float(os.environ.get('TEX_PANEL_DEG', '10')))
        out = repaint(out, cov, cmap.reshape(H, W), palette(views_dir), tid=tid.clamp(min=0), panel=panel)
    res = (out * 255).round().byte().cpu().numpy()
    # (10-27, the car's dark triangles and chart outlines) the texels no triangle covers — the gutters between the
    # charts and the triangles too small in UV to hold a texel centre — still held the generator's colours to_glb's
    # inpaint put there before this recolouring (a black car's: dark), and a face samples them; each now takes the
    # colour of the nearest covered texel (23 % of the car's gutter texels were > 40 levels darker than their chart)
    from scipy import ndimage
    covn = cov.cpu().numpy()
    if (~covn).any() and covn.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~covn, return_indices=True)
        res[~covn] = res[iy[~covn], ix[~covn]]
    return res, share
