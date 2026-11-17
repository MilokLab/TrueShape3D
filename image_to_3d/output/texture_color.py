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


def project(tex, uv, verts_glb, faces, normals_glb, views_dir, gen_grid, master=None):
    """tex uint8 [H, W, 3] (the generator's bake), the to_glb mesh (pre-ROT), gen_grid the colour volume's cells over
    the object → (tex: the generator's colours brought to the sheet's, the drawings' fine detail added where the views
    see the surface; share of the used texels given detail).
    (11-18 user) The generator's colours stay whole — since 11-18 the texture flow's own colours on the finished shape
    (generate_mv.texture_on_mesh, 1024) — and the drawings add their detail alone: each sheet picture high-passed at
    TEX_DETAIL_CELLS (2) cells of that volume as they stand in the picture (alpha-normalised: the background lends
    nothing), read where the colour would be read, weighted as the views were and by the registration's say. The
    pictures' colours are no longer blended in: the registration took a patch and refused the next, and each patch's
    colour differed from the generator's — the texture's blotches on every object (11-18 test: the generator alone
    was the cleanest; the views' share 10–53 %, most of the rest refused by the rules, not unseen).
    master (11-02 user): dict(point [k, 3] the covered texels' points on the dense master and normal [k, 3] its face's,
    both to_glb's frame, as torch; V, F the master in the generator's frame) — each texel projected from its master
    point, seen or hidden by the master's depth: a cut LOD's own surface (10k faces from 700k) stands off the master and
    read the pictures off it."""
    import cv2
    from PIL import Image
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
    cells = float(os.environ.get('TEX_DETAIL_CELLS', '2'))
    W_, C_, SW_, HP_ = [], [], [], []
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
        # where the picture's detail lies for this texel: the flow from our shape (in the generator's colours) to the
        # drawing, where it is trusted; elsewhere the picture read unmoved (a plain panel the flow cannot lock on has
        # no detail to misplace); the registration's say (how well the moved picture agrees with our render) there
        rend, rcov = gen_render(tex_m, uv, V_gen, F, c2w, fov, S)
        pic = np.asarray(Image.open(os.path.join(views_dir, name)).convert('RGBA'), np.float32) / 255
        flow, trust, soft = register(pic, rend, rcov)
        fl = torch.tensor(flow, device='cuda')
        tr_ = torch.tensor(trust, device='cuda')[ri, ci].float()
        col, row = col + fl[ri, ci, 0] * tr_, row + fl[ri, ci, 1] * tr_
        SW_.append(torch.where(tr_ > 0, torch.tensor(soft, device='cuda')[ri, ci], torch.ones_like(tr_)))
        # the view picture's position → the sheet's own pixel (prepare_views pasted the cut, resized to `placed`, at `off`)
        hs, ws = src.shape[:2]
        sx = (col - off[0]) * (ws / placed[0])
        sy = (row - off[1]) * (hs / placed[1])
        img = torch.tensor(src, device='cuda').permute(2, 0, 1)[None]
        g = torch.stack([sx / ws * 2 - 1, sy / hs * 2 - 1], 1)[None, None]        # bilinear on the sheet's pixels
        smp = torch.nn.functional.grid_sample(img, g, mode='bilinear', align_corners=False, padding_mode='zeros')[0, :, 0].T
        ok = seen & (smp[:, 3] > 0.5) & (cosv > mincos)
        # the detail: the sheet picture less its blur at `cells` volume cells (in sheet pixels at this view's median depth)
        wm_ = float(w[ok].median()) if ok.any() else float(w.median())
        sig = cells / gen_grid * f * S / (2 * wm_) * (ws / placed[0])
        a_ = src[..., 3:4]
        lo_ = cv2.GaussianBlur(src[..., :3] * a_, (0, 0), sig) / np.maximum(cv2.GaussianBlur(a_[..., 0], (0, 0), sig), 1e-4)[..., None]
        hp = torch.tensor(np.where(a_ > 0.5, src[..., :3] - lo_, 0).astype(np.float32), device='cuda').permute(2, 0, 1)[None]
        HP_.append(torch.nn.functional.grid_sample(hp, g, mode='bilinear', align_corners=False, padding_mode='zeros')[0, :, 0].T)
        W_.append(torch.where(ok, cosv, torch.zeros_like(cosv)))
        C_.append(smp[:, :3])
        print(f'[texture] {name}: flow on {trust.sum() / max(rcov.sum(), 1):.1%} of our pixels, {int(ok.sum()):,} of {len(pos):,} '
              f'texels seen, detail above σ {sig:.2f} sheet px ({cells:g} of {gen_grid} cells)', flush=True)
    Wm = torch.stack(W_)                                                  # [views, texels]
    best = Wm.max(0).values
    Wm = torch.where(Wm >= rel * best[None], Wm ** 4, torch.zeros_like(Wm)) * (best[None] > 0)
    wsum = Wm.sum(0)
    Sw = torch.stack(SW_)
    conf = (Wm * Sw).sum(0) / wsum.clamp(min=1e-9)                        # the registration's say, per texel
    Wm = Wm * Sw.clamp(min=1e-3)
    wsum = Wm.sum(0)
    proj_all = (Wm[..., None] * torch.stack(C_)).sum(0) / wsum.clamp(min=1e-9)[:, None]
    dh = (Wm[..., None] * torch.stack(HP_)).sum(0) / wsum.clamp(min=1e-9)[:, None]
    del W_, C_, HP_, Wm
    out = torch.tensor(tex, device='cuda').float() / 255
    got = wsum > 0
    flat = out.reshape(-1, 3)
    idx = torch.nonzero(cov.reshape(-1))[:, 0]
    # the generator's colours brought to the sheet's on the texels both see, then applied to every texel (10-20: the
    # match after the projection moved the whole texture's distribution onto the views' visible pixels — a shuttle's
    # black underside, seen by no view, came out light and its white body green-grey and blotchy)
    sure = got & (conf >= 0.5)
    if int(sure.sum()) >= 2000:
        flat[idx] = calibrate(flat[idx[sure]].cpu().numpy(), proj_all[sure].clamp(0, 1).cpu().numpy())(flat[idx])
    flat[idx[got]] = (flat[idx[got]] + float(os.environ.get('TEX_DETAIL_GAIN', '1')) * conf[got, None] * dh[got]).clamp(0, 1)
    share = float(got.float().mean())
    print(f'[texture] the drawings\' detail added on {share:.1%} of the used texels (the colours the generator\'s)', flush=True)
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
