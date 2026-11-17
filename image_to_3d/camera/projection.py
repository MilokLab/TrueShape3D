"""The drawn views' own projection, judged by the first shape, and the views redrawn for the rig when it is clearly
another (11-01 user: the pictures come at any field of view while every stage reads them through Pixal3D's rig — 20°,
3.1192 away; that fit is taken to matter most, and a misfit read again at every stage grows).

Runs after the first shape (make_asset step 'project', between 'generate' and 'integrate'); everything after it —
stage 4's votes, the second pass, the parts, the texture — reads the redrawn views.

  1 judge    the first shape's surface points (200 k), each read on every picture whose camera sees it, per field
             of view (1 … 40°; the camera moved along its axis so the origin's scale stays; the shape's outline
             fitted to the picture's by a shift and a scale first, as the texture does): the readings' spread (RGB,
             per point over the views, the median over points). The same point looks alike in every picture when
             they are read with their own projection.
  2 decide   (after step 3: kept only when the redrawn views' outlines fit the first shape's at the rig better, on
             the mean over the views — else undone) redrawn only when the best is a narrow one (≤ PROJ_MAX_DEG, 8°) and 20° spreads PROJ_MARGIN (1 %) more,
             with PROJ_MIN_POINTS (5000) points seen twice. Checked (dev/projection_probe, 11-01): on the exact shape
             renders at 2°/20°/35° came out 10/30/30; with the shape off by 2 % 8/40/25, by 5 % 25/20/30 — a
             perspective rendering never came out narrow, an orthographic one does only while the shape is close; so a
             narrow verdict is acted on, anything else leaves the views as they are. The wrecking ball's three runs
             (11-01): 1°, 1°, 1° (20° spreads 13 %, 2 %, 5 % more).
  3 redraw   per view, the first shape's depth along the drawing's own rays (z: in front of the origin's plane; a
             pixel off the shape takes the nearest one's); a point at z drawn at u from the centre is seen by the rig at
             u · d0/(d0 − z) · (1 − z/d_src) (d_src: the drawing's camera distance at its field of view, ∞ for an
             orthographic one); each pixel moved by that factor, the nearer over the farther, gaps under 3 px closed
             — the view picture and its sheet cut (view*_src.png, the texture's); the depth witnesses estimated
             again on them by make_asset (moving their maps alike fit worse).
             (Redrawing by the views' own visual hull lowered the outline fit — the hull's front is coarse —, by the
             true depth raised it: a crane's front 0.83 → 0.93, dev/reproject.)

usage: python -m image_to_3d.camera.projection <views dir> <raw.pt> <witness dir | -> <job dir>
→ <job>/projection.json; when redrawn also <job>/views_proj/ and (a witness dir given) <job>/witness_proj/ with the
witnesses' maps moved (the inputs left untouched). The pipeline passes '-' and estimates the witnesses again on the
redrawn views (make_asset project(): their maps moved fit the first shape less — 11-01, VGGT 0.862 → 0.810, estimated
again 0.855)
PROJ=0 judges only.
"""
import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

DEGS = (1, 3, 5, 8, 10, 15, 20, 25, 30, 40)
MAX_DEG = float(os.environ.get('PROJ_MAX_DEG', '8'))
MARGIN = float(os.environ.get('PROJ_MARGIN', '0.01'))
MIN_POINTS = int(os.environ.get('PROJ_MIN_POINTS', '5000'))
FACES = 300_000                         # the first shape reduced to this for the rays
JUDGE_S = 512


def shape_world(raw_pt, faces=FACES):
    """The first shape (raw.pt, the generator's frame) in the cameras' world (x, −z, y), reduced → (W, F) numpy."""
    import cumesh
    r = torch.load(raw_pt, weights_only=False, map_location='cpu')
    G = r['vertices'].float()
    Wt = torch.stack([G[:, 0], -G[:, 2], G[:, 1]], 1).contiguous().cuda()
    Ft = r['faces'].int().contiguous().cuda()
    if len(Ft) > faces:
        c = cumesh.CuMesh()
        c.init(Wt, Ft)
        c.simplify(faces)
        Wt, Ft = c.read()
    return Wt.cpu().numpy().astype(np.float64), Ft.cpu().numpy().astype(np.int64)


def outline(bvh, M, fov, S):
    """The shape outlined through camera M (c2w) at fov by rays → bool [S, S]."""
    f = (S / 2) / np.tan(fov / 2)
    v_, u_ = np.meshgrid(np.arange(S) + 0.5, np.arange(S) + 0.5, indexing='ij')
    d = np.stack([(u_ - S / 2) / f, -(v_ - S / 2) / f, -np.ones_like(u_)], -1).reshape(-1, 3) @ M[:3, :3].T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    _, fid, _ = bvh.ray_trace(torch.tensor(np.tile(M[:3, 3], (len(d), 1)), dtype=torch.float32, device='cuda'),
                              torch.tensor(d, dtype=torch.float32, device='cuda'))
    return (fid >= 0).reshape(S, S).cpu().numpy()


def moved(c2w, fov0, fov):
    """The camera moved along its axis so the origin's plane keeps its scale at fov."""
    M = c2w.copy()
    M[:3, 3] *= np.tan(fov0 / 2) / np.tan(fov / 2)
    return M


def silhouette_align(ours, pic, S):
    """A shift (px) and a scale about the centre taking our silhouette onto the picture's (IoU, searched at 256) →
    (IoU, scale, shift x, shift y). (Moved from the texture's former regions module, 11-18.)"""
    import cv2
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


def judge(W, F, imgs, c2w0, fov0, degs=DEGS, n=200_000, seed=0):
    """→ {deg: (spread, points seen twice)} — see the module's step 1."""
    import trimesh
    from image_to_3d.mesh.bvh import BVH
    P, _ = trimesh.sample.sample_surface(trimesh.Trimesh(W, F, process=False), n, seed=seed)
    bvh = BVH(W, F)
    size = float(np.ptp(W, 0).max())
    out = {}
    for deg in degs:
        fov = np.radians(deg)
        cols = []
        for k, img in imgs.items():
            M = moved(c2w0[k], fov0, fov)
            o = M[:3, 3]
            d = P - o
            dist = np.linalg.norm(d, axis=1)
            d /= dist[:, None]
            _, fid, dep = bvh.ray_trace(torch.tensor(np.tile(o, (n, 1)), dtype=torch.float32, device='cuda'),
                                        torch.tensor(d, dtype=torch.float32, device='cuda'))
            vis = (fid.cpu().numpy() >= 0) & (np.abs(dep.cpu().numpy() - dist) < 2e-3 * size)
            S = img.shape[0]
            f = (S / 2) / np.tan(fov / 2)
            c = (P - o) @ M[:3, :3]
            u = S / 2 + f * c[:, 0] / -c[:, 2]
            v = S / 2 - f * c[:, 1] / -c[:, 2]
            # (the shape's outline fitted to the picture's by a shift and a scale, as the texture does: a first shape a
            # little off in size or place moves a view's points as a whole — the projection moves its near parts only)
            _, sc_, tx_, ty_ = silhouette_align(outline(bvh, M, fov, S), img[..., 3] > 0, S)
            u, v = (u - S / 2) * sc_ + S / 2 + tx_, (v - S / 2) * sc_ + S / 2 + ty_
            ui, vi = np.clip(u.astype(int), 0, S - 1), np.clip(v.astype(int), 0, S - 1)
            inside = vis & (u >= 0) & (u < S) & (v >= 0) & (v < S) & (img[vi, ui, 3] > 0)
            col = np.full((n, 3), np.nan)
            col[inside] = img[vi[inside], ui[inside], :3]
            cols.append(col)
        C = np.stack(cols)
        two = (~np.isnan(C[..., 0])).sum(0) >= 2
        sp = np.nanstd(C[:, two], axis=0).mean(1) if two.any() else np.array([np.nan])
        out[deg] = (round(float(np.median(sp)), 3), int(two.sum()))
    return out


def decide(res):
    """→ (the field of view to redraw from or None, why)"""
    ok = {d: r for d, r in res.items() if np.isfinite(r[0]) and r[1] >= MIN_POINTS}
    if not ok or 20 not in ok:
        return None, f'too few points seen twice (< {MIN_POINTS})'
    best = min(ok, key=lambda d: ok[d][0])
    gain = ok[20][0] / max(ok[best][0], 1e-9) - 1
    if best > MAX_DEG:
        return None, f'best {best}° — not a narrow projection (≤ {MAX_DEG:g}°): left as drawn'
    if gain < MARGIN:
        return None, f'best {best}°, but 20° spreads only {100 * gain:.1f} % more (< {100 * MARGIN:g} %)'
    return float(best), f'best {best}°, 20° spreads {100 * gain:.1f} % more'


def splat(vals, valid, uu, vv, z, close=3):
    """vals [H, W, C] forward-moved to (uu, vv) (target pixel coords), the nearer (larger z) over the farther, the gaps
    under `close` px closed from the nearest moved pixel → (vals', valid')"""
    H, W_ = valid.shape
    out = np.zeros_like(vals)
    have = np.zeros((H, W_), bool)
    ui, vi = np.round(uu).astype(int), np.round(vv).astype(int)
    ok = valid & (ui >= 0) & (ui < W_) & (vi >= 0) & (vi < H)
    order = np.argsort(z[ok])                                    # (far first: the near overwrite)
    out[vi[ok][order], ui[ok][order]] = vals[ok][order]
    have[vi[ok], ui[ok]] = True
    filled = ndimage.binary_closing(have, iterations=close) & ~have
    if filled.any():
        _, (iy, ix) = ndimage.distance_transform_edt(~have, return_indices=True)
        out[filled] = out[iy[filled], ix[filled]]
    return out, have | filled


def depth_along(bvh, M, fov0, fov, S):
    """The shape's z (in front of the origin's plane, along the camera's axis) on each of the drawing's S² pixels, its
    rays at fov (≤ 1e-3 rad: parallel); pixels off the shape take the nearest one's → (z [S, S], on-shape [S, S])"""
    R, o0 = M[:3, :3], M[:3, 3]
    d0 = float(np.linalg.norm(o0))
    s0 = (S / 2) / np.tan(fov0 / 2) / d0                         # px per unit on the origin's plane
    v_, u_ = np.meshgrid(np.arange(S) + 0.5, np.arange(S) + 0.5, indexing='ij')
    X, Y = (u_ - S / 2) / s0, -(v_ - S / 2) / s0
    plane = X[..., None] * R[:, 0] + Y[..., None] * R[:, 1]      # the pixel's point on the origin's plane
    if fov <= 1e-3:
        o = plane + 10.0 * d0 * R[:, 2]
        d = np.broadcast_to(-R[:, 2], o.shape)
    else:
        ds = d0 * np.tan(fov0 / 2) / np.tan(fov / 2)
        o = np.broadcast_to(ds * R[:, 2], plane.shape)
        d = plane - o
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    pos, fid, _ = bvh.ray_trace(torch.tensor(np.ascontiguousarray(o.reshape(-1, 3)), dtype=torch.float32, device='cuda'),
                                torch.tensor(np.ascontiguousarray(d.reshape(-1, 3)), dtype=torch.float32, device='cuda'))
    hit = (fid >= 0).reshape(S, S).cpu().numpy()
    z = (pos.cpu().numpy().astype(np.float64) @ R[:, 2]).reshape(S, S)
    if not hit.any():
        return np.zeros((S, S)), hit
    _, (iy, ix) = ndimage.distance_transform_edt(~hit, return_indices=True)
    return z[iy, ix], hit


def factor(z, d0, fov0, fov):
    """The rig's distance from the centre over the drawing's for a point at z (module step 3)."""
    inv_ds = 0.0 if fov <= 1e-3 else np.tan(fov / 2) / (d0 * np.tan(fov0 / 2))
    return d0 / (d0 - z) * (1 - z * inv_ds)


def warp_map(arr, valid, k, z):
    """A map on the picture's frame (any resolution, its centre the picture's) moved by k → (arr', valid')."""
    H, W_ = valid.shape
    kk = np.asarray(Image.fromarray(k.astype(np.float32)).resize((W_, H), Image.BILINEAR), np.float64)
    zz = np.asarray(Image.fromarray(z.astype(np.float32)).resize((W_, H), Image.BILINEAR), np.float64)
    v_, u_ = np.meshgrid(np.arange(H) + 0.5, np.arange(W_) + 0.5, indexing='ij')
    return splat(arr, valid, W_ / 2 + (u_ - W_ / 2) * kk - 0.5, H / 2 + (v_ - H / 2) * kk - 0.5, zz)


def redraw(vdir, out_vdir, wdir, out_wdir, W, F, fov):
    """Module step 3 → per view: the factor's range and the largest move (px) on the object."""
    from image_to_3d.mesh.bvh import BVH
    if os.path.isdir(out_vdir):
        shutil.rmtree(out_vdir)
    shutil.copytree(vdir, out_vdir)
    if out_wdir and os.path.isdir(out_wdir):
        shutil.rmtree(out_wdir)
    if wdir and os.path.isdir(wdir):
        shutil.copytree(wdir, out_wdir)
    else:
        out_wdir = None
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    fov0 = float(meta['camera_angle_x'])
    vj = json.load(open(os.path.join(vdir, 'views.json')))
    info = {v['file']: v for v in vj['views'].values()} if isinstance(vj.get('views'), dict) else {}
    bvh = BVH(W, F)
    rec = {}
    for fr in meta['frames']:
        f = fr['file_path']
        p = os.path.join(out_vdir, f)
        if not os.path.exists(p):
            continue
        M = np.array(fr['transform_matrix'], np.float64)
        d0 = float(np.linalg.norm(M[:3, 3]))
        img = np.asarray(Image.open(p).convert('RGBA'))
        S = img.shape[0]
        z, on = depth_along(bvh, M, fov0, fov, S)
        z = np.clip(z, -0.9 * d0, 0.9 * d0)
        k = factor(z, d0, fov0, fov)
        a = img[..., 3] > 0
        v_, u_ = np.meshgrid(np.arange(S) + 0.5, np.arange(S) + 0.5, indexing='ij')
        new, have = splat(img, a, S / 2 + (u_ - S / 2) * k - 0.5, S / 2 + (v_ - S / 2) * k - 0.5, z)
        new[~have] = 0
        Image.fromarray(new).save(p)
        # the sheet cut through prepare_views' placement: a sheet pixel ↔ the view picture's (col, row)
        sp = os.path.join(out_vdir, f[:-4] + '_src.png')
        if os.path.exists(sp) and f in info and 'offset' in info[f] and 'placed' in info[f]:
            src = np.asarray(Image.open(sp).convert('RGBA'))
            hs, ws = src.shape[:2]
            off, placed = info[f]['offset'], info[f]['placed']
            sy, sx = np.meshgrid(np.arange(hs) + 0.5, np.arange(ws) + 0.5, indexing='ij')
            col, row = off[0] + sx * placed[0] / ws, off[1] + sy * placed[1] / hs
            ci, ri = np.clip(col.astype(int), 0, S - 1), np.clip(row.astype(int), 0, S - 1)
            kk, z2 = k[ri, ci], z[ri, ci]
            ncol, nrow = S / 2 + (col - S / 2) * kk, S / 2 + (row - S / 2) * kk
            sn, sh = splat(src, src[..., 3] > 0, (ncol - off[0]) * ws / placed[0] - 0.5,
                           (nrow - off[1]) * hs / placed[1] - 0.5, z2)
            sn[~sh] = 0
            Image.fromarray(sn).save(sp)
        # the depth witnesses' maps (VGGT's points, the others' depth) on the same picture frame
        wits = []
        for wp in [] if out_wdir is None else [os.path.join(out_wdir, 'single', f[:-4] + '_geo.npz')] + \
                  [os.path.join(out_wdir, d_, f[:-4] + '.npz') for d_ in (sorted(os.listdir(out_wdir)) if os.path.isdir(out_wdir) else [])
                   if d_.startswith('w_')]:
            if not os.path.exists(wp):
                continue
            z_ = dict(np.load(wp, allow_pickle=True))
            for key in ('pts', 'depth'):
                if key not in z_:
                    continue
                A = np.asarray(z_[key])
                lead = A.ndim == 4                                 # (VGGT: [1, H, W, 3])
                A2 = A[0] if lead else A
                A3 = A2 if A2.ndim == 3 else A2[..., None]
                ok = np.isfinite(A3).all(-1)
                B, hv = warp_map(np.nan_to_num(A3, nan=0.0, posinf=0.0, neginf=0.0), ok, k, z)
                B = B.astype(A.dtype)
                B[~hv] = np.nan if np.issubdtype(A.dtype, np.floating) else 0
                B = B if A2.ndim == 3 else B[..., 0]
                z_[key] = B[None] if lead else B
            np.savez(wp, **z_)
            wits.append(os.path.relpath(wp, out_wdir))
        move = np.abs(k - 1) * np.hypot(u_ - S / 2, v_ - S / 2)
        rec[f] = dict(factor=[round(float(k[a].min()), 4), round(float(k[a].max()), 4)] if a.any() else None,
                      max_move_px=round(float(move[a].max()), 1) if a.any() else 0.0,
                      on_shape=round(float((on & a).sum() / max(a.sum(), 1)), 3), witnesses=wits)
    return rec


def run(vdir, raw_pt, wdir, job):
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    fov0 = float(meta['camera_angle_x'])
    real = json.load(open(os.path.join(vdir, 'views.json')))['real']
    c2w0 = {fr['file_path']: np.array(fr['transform_matrix'], np.float64) for fr in meta['frames'] if fr['file_path'] in real}
    imgs = {k: np.asarray(Image.open(os.path.join(vdir, k)).convert('RGBA').resize((JUDGE_S, JUDGE_S), Image.BILINEAR))
            for k in c2w0}
    W, F = shape_world(raw_pt)
    rec = dict(rig_deg=round(float(np.degrees(fov0)), 2), views=len(imgs))
    if len(imgs) < 2:
        rec.update(redrawn=False, why='one drawn view — nothing to judge by')
    else:
        res = judge(W, F, imgs, c2w0, fov0)
        rec['spread'] = {str(d): r[0] for d, r in res.items()}
        rec['points'] = {str(d): r[1] for d, r in res.items()}
        deg, why = decide(res)
        rec.update(verdict_deg=deg, why=why)
        if deg is not None and os.environ.get('PROJ', '1') != '0':
            wd = None if wdir in ('-', '') else wdir
            rec['redraw'] = redraw(vdir, os.path.join(job, 'views_proj'), wd, os.path.join(job, 'witness_proj') if wd else None,
                                   W, F, np.radians(deg) if deg > 1 else 0.0)
            rec['redrawn'] = True
            # the redrawn views' outline against the first shape's at the rig — before and after (the fit it is for)
            from image_to_3d.mesh.bvh import BVH
            bvh = BVH(W, F)
            fit = {}
            for k in c2w0:
                ours = outline(bvh, c2w0[k], fov0, JUDGE_S)
                for tag, d_ in (('before', vdir), ('after', os.path.join(job, 'views_proj'))):
                    a = np.asarray(Image.open(os.path.join(d_, k)).convert('RGBA').resize((JUDGE_S, JUDGE_S), Image.NEAREST))[..., 3] > 0
                    fit.setdefault(k, {})[tag] = round(float((a & ours).sum() / max((a | ours).sum(), 1)), 4)
            rec['outline_iou_vs_first_shape'] = fit
            # the redraw's own check: the drawn views should sit closer to one shape seen by the rig. Where they do not
            # (11-01: the wrecking ball drawn twice — two views, its first shape fitted to both at 20° with nothing to
            # contradict it: 0.927 → 0.910, 0.916 → 0.900), the views are left as drawn
            b_ = float(np.mean([v['before'] for v in fit.values()]))
            a_ = float(np.mean([v['after'] for v in fit.values()]))
            if a_ <= b_:
                rec['redrawn'] = False
                rec['why'] += f'; redraw undone — the outlines fit the first shape less ({b_:.4f} → {a_:.4f})'
                shutil.rmtree(os.path.join(job, 'views_proj'), ignore_errors=True)
                shutil.rmtree(os.path.join(job, 'witness_proj'), ignore_errors=True)
            else:
                rec['why'] += f'; outlines fit the first shape better ({b_:.4f} → {a_:.4f})'
        else:
            rec['redrawn'] = False
    json.dump(rec, open(os.path.join(job, 'projection.json'), 'w'), indent=1)
    print(f"[projection] {'redrawn from ' + str(rec.get('verdict_deg')) + '°' if rec.get('redrawn') else 'left as drawn'}"
          f" — {rec.get('why')}", flush=True)
    return rec


if __name__ == '__main__':
    run(*sys.argv[1:5])
