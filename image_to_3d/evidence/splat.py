"""Evidence step: one TripoSplat 3DGS per drawn view, and of it only the patch facing that view's camera, as a depth
map on the view's own picture (10-26, docs/DESIGN_FLOW_1026.md §3). Evidence only — nothing here decides or changes a
shape; integrate.py is where the evidence is weighed.

Per drawn view (views_fit/<view>.png, the pipeline's own framed picture with its alpha — TripoSplat keeps a real alpha):
  1 TripoSplat at the conditions the user judged (262,144 Gaussians, 40 steps, guidance 3, seed 42) → <view>.ply
  2 its input camera in the ply's own frame: the silhouette against the picture TripoSplat saw, every direction (10°,
    then 2°), the image's up from the ply's gravity (−Y); a plan also by its box aspect and only from above, an
    elevation from −15° up and its aspect weakly (an outline is the same seen from above or below, or a plan 50° off)
  3 the face patch: the first hits along that camera (z-buffer of the opaque Gaussians, 3 % of the size deep) whose
    surface slope — the z-buffer's depth gradient, median-smoothed — lies within FACE_DEG (60°) of the camera's axis
  4 the patch drawn on the pipeline's picture (the two pictures' object boxes matched, 2D only): a 512² depth map in
    generator units (TripoSplat's scale from the picture; the shift is integrate.py's), plus where it lies
→ <out>/<view>.ply, <view>_input.png (what TripoSplat saw), <view>_evidence.npz (depth, valid), <view>.json

usage: python -m image_to_3d.evidence.splat <views dir> <out dir>
env:   SPLAT_STEPS (40), SPLAT_GAUSSIANS (262144), FACE_DEG (60)
"""
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage

from image_to_3d import paths

S = 512                     # the evidence maps' size (the pipeline picture's 1024 halved)
PX_PER_UNIT = 930.9 * S / 1024   # generator units → px at the origin's depth (camera/rig.py)
OP_MIN = 0.3
OBS_TOL = 0.03
FACE_DEG = float(os.environ.get('FACE_DEG', '60'))
N_BOX = 128
SUB = 30000


def read_ply(path):
    raw = open(path, 'rb').read()
    end = raw.index(b'end_header\n') + len(b'end_header\n')
    t = {'float': 'f4', 'uchar': 'u1', 'int': 'i4'}
    props = [(w[2], '<' + t[w[1]]) for w in (l.split() for l in raw[:end].decode().splitlines()) if w[0] == 'property']
    return np.frombuffer(raw, dtype=np.dtype(props), offset=end)


def boxed(m):
    ys, xs = np.nonzero(m)
    c = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return np.asarray(Image.fromarray(c.astype(np.uint8) * 255).resize((N_BOX, N_BOX), Image.BILINEAR)) > 127


def sil(uv, n=256):
    lo, hi = uv.min(0), uv.max(0)
    p = ((uv - lo) / np.maximum(hi - lo, 1e-9) * (n - 1)).astype(int)
    m = np.zeros((n, n), bool)
    m[p[:, 1], p[:, 0]] = True
    return ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=1))


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def cam_axes(f, u):
    f = f / np.linalg.norm(f)
    u = u - (u @ f) * f
    u /= np.linalg.norm(u)
    return np.cross(f, u), u, f


def search(P, target, aspect, aspect_w, el_min):
    """The input camera (right, up, forward) in the ply's frame that best explains the picture's outline."""
    g = np.array([0.0, -1.0, 0.0])                      # TripoSplat's ply: up is −Y
    h1 = np.cross(g, np.array([1.0, 0, 0]))
    h1 /= np.linalg.norm(h1)
    h2 = np.cross(g, h1)

    def fwd(az, el):
        a, e = math.radians(az), math.radians(el)
        return math.cos(e) * (math.cos(a) * h1 + math.sin(a) * h2) - math.sin(e) * g

    def cands(az, el):
        f = fwd(az, el)
        if abs(el) < 75:
            yield 0.0, cam_axes(f, g)
        else:
            for roll in range(0, 360, 15):
                ref = math.cos(math.radians(roll)) * h1 + math.sin(math.radians(roll)) * h2
                yield float(roll), cam_axes(f, ref)

    def score(r, u, w=aspect_w):
        uv = np.stack([P @ r, -(P @ u)], 1)
        s = iou(boxed(sil(uv)), target)
        span = uv.max(0) - uv.min(0)
        return s - w * abs(math.log(max(span[0], 1e-9) / max(span[1], 1e-9) / aspect))

    def grid(az0, el0, span, step):
        for el in np.arange(max(el_min, el0 - span), min(90, el0 + span) + 1e-6, step):
            for az in (np.arange(0, 360, step) if span >= 180 else np.arange(az0 - span, az0 + span + 1e-6, step)):
                yield az % 360, el

    rows = [(score(r, u), az, el, ro) for az, el in grid(0, 0, 180, 10) for ro, (r, u, f) in cands(az, el)]
    best = max(rows)
    fine = [(score(r, u), az, el, ro) for az, el in grid(best[1], best[2], 10, 2) for ro, (r, u, f) in cands(az, el)
            if abs(el) < 75 or abs(((ro - best[3]) + 180) % 360 - 180) <= 30]
    b = max(fine)
    r, u, f = next(c for ro, c in cands(b[1], b[2]) if ro == b[3])
    return dict(iou=round(score(r, u, 0.0), 4), score=round(b[0], 4), az=float(b[1]), el=float(b[2]), roll=b[3]), (r, u, f)


def face_patch(Q, opq):
    """Q: camera coords (right, up, forward; nearer smaller). The observed Gaussians, and those on a surface within
    FACE_DEG of the view axis."""
    n = 256
    lo, hi = Q[opq, :2].min(0), Q[opq, :2].max(0)
    cell = (hi - lo) / (n - 1)
    p = np.clip(((Q[:, :2] - lo) / cell).astype(int), 0, n - 1)
    k = p[:, 1] * n + p[:, 0]
    zmin = np.full(n * n, np.inf)
    np.minimum.at(zmin, k[opq], Q[opq, 2])
    obs = Q[:, 2] <= zmin[k] + OBS_TOL * float((Q[opq].max(0) - Q[opq].min(0)).max())
    z = zmin.reshape(n, n)
    empty = np.isinf(z)
    zs = ndimage.median_filter(np.where(empty, z[~empty].max() + 10 * (hi - lo).max(), z), size=5)
    gy, gx = np.gradient(zs, cell[1], cell[0])
    flat = (np.hypot(gx, gy) <= math.tan(math.radians(FACE_DEG))) & ~empty
    return obs, obs & flat.reshape(-1)[k]


def box_of(m):
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max(), ys.max()


def evidence(ply, seen_png, pipe_png, role):
    """The face patch of one view's 3DGS as a depth map on the pipeline's picture of that view."""
    v = read_ply(ply)
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    opq = 1 / (1 + np.exp(-np.asarray(v['opacity'], np.float64))) > OP_MIN
    seen = np.asarray(Image.open(seen_png).convert('RGB')).astype(int).sum(-1) > 40
    seen = ndimage.binary_opening(seen, iterations=1)
    ax0, ay0, ax1, ay1 = box_of(seen)
    idx = np.nonzero(opq)[0]
    sub = xyz[np.random.default_rng(0).choice(idx, min(SUB, len(idx)), replace=False)]
    top = role == 'top'
    info, (r, u, f) = search(sub, boxed(seen), (ax1 - ax0) / (ay1 - ay0), 0.5 if top else 0.15, 20 if top else -15)
    Q = xyz @ np.stack([r, u, f]).T
    obs, face = face_patch(Q, opq)
    k = face & opq
    uv = np.stack([Q[k, 0], -Q[k, 1]], 1)
    # (stray Gaussians far off the object would widen a min–max box: 0.5 % cut each side)
    lo, hi = np.percentile(Q[opq, :2], 0.5, axis=0), np.percentile(Q[opq, :2], 99.5, axis=0)
    # TripoSplat's picture: its object box ↔ the ply's projected box (scale and centre), then box → box onto ours
    s_gs = math.sqrt((ax1 - ax0) / (hi[0] - lo[0]) * (ay1 - ay0) / (hi[1] - lo[1]))
    c_ply = np.array([(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2])
    px_seen = (uv - c_ply) * s_gs + [(ax0 + ax1) / 2, (ay0 + ay1) / 2]
    al = np.asarray(Image.open(pipe_png).convert('RGBA'))[..., 3]
    pm = np.asarray(Image.fromarray(al).resize((S, S), Image.NEAREST)) > 127
    bx0, by0, bx1, by1 = box_of(pm)
    sx, sy = (bx1 - bx0) / (ax1 - ax0), (by1 - by0) / (ay1 - ay0)
    px = np.stack([bx0 + (px_seen[:, 0] - ax0) * sx, by0 + (px_seen[:, 1] - ay0) * sy], 1)
    depth = Q[k, 2] * s_gs * math.sqrt(sx * sy) / PX_PER_UNIT
    z = np.full((S, S), np.inf, np.float32)
    order = np.argsort(-depth)
    x0, y0 = px[order, 0].astype(int), px[order, 1].astype(int)
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            if dx * dx + dy * dy > 4:
                continue
            x, y = x0 + dx, y0 + dy
            ok = (x >= 0) & (x < S) & (y >= 0) & (y < S)
            z[y[ok], x[ok]] = depth[order][ok]
    info.update(gaussians=len(v), observed=int(obs.sum()), face=int(face.sum()), box_aspect_ratio=round(float(sx / sy), 3))
    return z, np.isfinite(z), info


def main():
    vdir, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    real = json.load(open(os.path.join(vdir, 'views.json')))['real']
    steps = int(os.environ.get('SPLAT_STEPS', '40'))
    ng = int(os.environ.get('SPLAT_GAUSSIANS', '262144'))
    todo = [f for f in real if not os.path.exists(os.path.join(out, f[:-4] + '.ply'))]
    if todo:
        import torch
        sys.path.insert(0, paths.TRIPOSPLAT)
        from triposplat import TripoSplatPipeline
        ck = lambda p: os.path.join(paths.TRIPOSPLAT, 'ckpts', p)
        t0 = time.time()
        pipe = TripoSplatPipeline(ckpt_path=ck('diffusion_models/triposplat_fp16.safetensors'),
                                  decoder_path=ck('vae/triposplat_vae_decoder_fp16.safetensors'),
                                  dinov3_path=ck('clip_vision/dino_v3_vit_h.safetensors'),
                                  flux2_vae_encoder_path=ck('vae/flux2-vae.safetensors'),
                                  rmbg_path=ck('background_removal/birefnet.safetensors'), device='cuda')
        print(f'[splat] TripoSplat loaded ({time.time() - t0:.1f} s)', flush=True)
        with torch.no_grad():
            for f in todo:
                t = time.time()
                prepared = pipe.preprocess_image(Image.open(os.path.join(vdir, f)).convert('RGBA'), erode_radius=1)
                prepared.save(os.path.join(out, f[:-4] + '_input.png'))
                gen = torch.Generator(device='cuda').manual_seed(42)
                cond = pipe.encode_image(prepared, generator=gen)
                lat = pipe.sample_latent(cond, steps=steps, guidance_scale=3.0, shift=3.0, generator=gen)
                g = pipe.decode_latent(lat['latent'], num_gaussians=ng)
                g.save_ply(os.path.join(out, f[:-4] + '.ply'))
                del g, lat, cond
                torch.cuda.empty_cache()
                print(f'[splat] {f}: {steps} steps, {ng} Gaussians ({time.time() - t:.1f} s)', flush=True)
        del pipe
        torch.cuda.empty_cache()
    roles = json.load(open(os.path.join(vdir, 'views.json')))['views']
    role_of = {r['file']: k for k, r in roles.items()}
    for f in real:
        role = 'top' if role_of.get(f) == 'top' or 'top' in f else 'elevation'
        z, valid, info = evidence(os.path.join(out, f[:-4] + '.ply'), os.path.join(out, f[:-4] + '_input.png'),
                                  os.path.join(vdir, f), role)
        np.savez_compressed(os.path.join(out, f[:-4] + '_evidence.npz'), depth=z, valid=valid)
        info.update(role=role, conditions=dict(steps=steps, gaussians=ng, face_deg=FACE_DEG))
        json.dump(info, open(os.path.join(out, f[:-4] + '.json'), 'w'), indent=1)
        print(f'[splat] {f}: input camera iou {info["iou"]} (az {info["az"]}, el {info["el"]}), face patch {info["face"]:,} '
              f'of {info["gaussians"]:,}', flush=True)


if __name__ == '__main__':
    main()
