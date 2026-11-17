"""Each texel of a cut mesh's UV layout → its point on the dense master surface (bake.py, normal_bake.py; 11-02 user:
a LOD's texture is the master's, carried over — not read again on the cut surface, which at 10k faces from 700k left
the colour volume's band and gave each large triangle one region's colour).

  texels(...)     per covered texel of the low mesh's layout: its point and normal (interpolated in UV space,
                  texture_color._uv_raster), then correspond()
  correspond(...) per point: the master's face and barycentrics —
                    1  the nearest master point when it lies within `snap` and faces as the low normal does (the low
                       surface on the master: the master itself, or a cut that kept the place)
                    2  else the nearer of the first master faces along the low normal and against it, within `cage`,
                       that face as the low normal does (a ray: on a thin part the cut surface lies inside it and the
                       nearest point can be the far side's)
                    3  else the nearest master point
  The frame is the caller's; the master and the low mesh in the same one.
"""
import os

import numpy as np
import torch


def face_normals(V, F):
    V = V.to('cuda', torch.float32) if torch.is_tensor(V) else torch.as_tensor(np.asarray(V), dtype=torch.float32, device='cuda')
    F = F.to('cuda', torch.int64) if torch.is_tensor(F) else torch.as_tensor(np.asarray(F), dtype=torch.int64, device='cuda')
    T = V[F]
    return torch.nn.functional.normalize(torch.linalg.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), dim=1)


def bary(T, q):
    """Barycentrics of points q [n, 3] in triangles T [n, 3, 3] (clamped into the triangle)."""
    v0, v1, v2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], q - T[:, 0]
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = (d00 * d11 - d01 * d01).clamp_min(1e-30)
    b1, b2 = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    w = torch.stack([1 - b1 - b2, b1, b2], 1).clamp_min(0)
    return w / w.sum(1, keepdim=True).clamp_min(1e-12)


def correspond(p, n, bvh, HV, HF, HFN, cage, snap, chunk=1 << 20):
    """p, n [m, 3] cuda (n unit) → (master face [m] int64, barycentrics [m, 3], how [m] int8: 1 near, 2 ray, 3 nearest,
    distance [m])."""
    m = len(p)
    fid = torch.empty(m, dtype=torch.int64, device='cuda')
    uvw = torch.empty(m, 3, device='cuda')
    how = torch.empty(m, dtype=torch.int8, device='cuda')
    dist = torch.empty(m, device='cuda')
    eps = 0.05 * snap
    for s in range(0, m, chunk):
        ps, ns = p[s:s + chunk].contiguous(), n[s:s + chunk].contiguous()
        d0, f0, w0 = bvh.unsigned_distance(ps, return_uvw=True)
        f0 = f0.long()
        near = (d0 <= snap) & ((HFN[f0] * ns).sum(1) > 0)
        best_t = torch.full((len(ps),), float('inf'), device='cuda')
        best_f = torch.full((len(ps),), -1, dtype=torch.int64, device='cuda')
        best_q = torch.zeros_like(ps)
        for sg in (1.0, -1.0):
            o = ps - sg * eps * ns                       # (from just behind the point: a master face through it is hit)
            q, f, t = bvh.ray_trace(o, sg * ns)
            f = f.long()
            t = t - eps
            ok = (f >= 0) & (t.abs() <= cage)
            fs = f.clamp_min(0)
            ok &= (HFN[fs] * ns).sum(1) > 0
            better = ok & (t.abs() < best_t)
            best_t = torch.where(better, t.abs(), best_t)
            best_f = torch.where(better, f, best_f)
            best_q = torch.where(better[:, None], q, best_q)
        ray = ~near & (best_f >= 0)
        f = torch.where(near, f0, torch.where(ray, best_f, f0))
        w = w0.clone()
        if ray.any():
            w[ray] = bary(HV[HF[best_f[ray]]], best_q[ray])
        fid[s:s + chunk], uvw[s:s + chunk] = f, w
        how[s:s + chunk] = torch.where(near, 1, torch.where(ray, 2, 3)).to(torch.int8)
        dist[s:s + chunk] = torch.where(ray, best_t, d0)
    return fid, uvw, how, dist


def texels(UV, F, V, N, H, W, HV, HF):
    """The low mesh (V, F, UV, N) on the master (HV, HF), same frame → dict(cov [H, W] bool, fid [k] the master face of
    each covered texel (row-major order of cov), uvw [k, 3], point [k, 3] on the master, record)."""
    from image_to_3d.mesh.bvh import BVH
    from image_to_3d.output import texture_color as TC
    dr, rast, ft = TC._uv_raster(np.asarray(UV), np.asarray(F), H, W)
    cov = rast[0, ..., 3] > 0
    att = torch.tensor(np.concatenate([np.asarray(V), np.asarray(N)], 1), dtype=torch.float32, device='cuda')[None].contiguous()
    a, _ = dr.interpolate(att, rast.contiguous(), ft)
    a = a[0][cov]
    p, n = a[:, :3].contiguous(), torch.nn.functional.normalize(a[:, 3:6], dim=1).contiguous()
    HVt = torch.tensor(np.asarray(HV), dtype=torch.float32, device='cuda')
    HFt = torch.tensor(np.asarray(HF), dtype=torch.int64, device='cuda')
    HFN = face_normals(HVt, HFt)
    size = float((HVt.max(0).values - HVt.min(0).values).max())
    bvh = BVH(HVt, HFt.int())
    cage = float(os.environ.get('BAKE_CAGE', '0.02')) * size
    snap = float(os.environ.get('BAKE_SNAP', '0.001')) * size
    fid, uvw, how, dist = correspond(p, n, bvh, HVt, HFt, HFN, cage, snap)
    q = (HVt[HFt[fid]] * uvw[..., None]).sum(1)
    h = torch.bincount(how.long(), minlength=4).float() / max(len(how), 1)
    rec = dict(texels=int(len(fid)), on_master=round(float(h[1]), 3), by_ray=round(float(h[2]), 3),
               nearest=round(float(h[3]), 3), off_p99=round(float(torch.quantile(dist[:1 << 24].float(), 0.99)) / size, 5)
               if len(dist) else 0.0)
    return dict(cov=cov.cpu().numpy(), fid=fid.cpu().numpy(), uvw=uvw, point=q, record=rec)


_NEAREST = {}


def nearest_covered(cov):
    """(iy, ix): each texel's nearest covered texel (scipy's exact distance transform), kept per coverage mask — one
    bake fills its colour, material, normal and occlusion maps over the same charts (11-18 optimisation: five
    transforms of 4096² took 9.7 s; the same mask gives the same indices)."""
    import hashlib
    from scipy import ndimage
    key = (cov.shape, hashlib.blake2b(np.packbits(cov).tobytes(), digest_size=16).digest())
    if key not in _NEAREST:
        _NEAREST.clear()
        _, (iy, ix) = ndimage.distance_transform_edt(~cov, return_indices=True)
        _NEAREST[key] = (iy, ix)
    return _NEAREST[key]


def fill_gutters(img, cov):
    """The texels no face covers take their nearest covered texel's value (bilinear lookups across a seam)."""
    if (~cov).any():
        iy, ix = nearest_covered(cov)
        img[~cov] = img[iy[~cov], ix[~cov]]
    return img
