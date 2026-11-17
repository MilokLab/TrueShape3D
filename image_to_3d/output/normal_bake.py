"""A tangent-space normal map baked from the dense surface onto a finished mesh's UV layout (bake.py; 10-21 user: the
asset had a colour texture alone — Meshy's carries a normal map too; the 4.6M-face surface solidify.py makes is cut to
~0.5M by QEM, and what QEM takes off comes back on screen through this map).

  per texel   the low mesh's point, normal and tangent frame (interpolated in UV space, texture_color._uv_raster),
              its point on the dense surface (high_low.correspond: the nearest, or along the low normal) and its normal (the dense mesh's vertex normals
              by the hit's barycentrics), written in the tangent frame: (t, b, n) → RGB 0.5 + 0.5 · xyz
  tangents    per vertex from the UVs (each face's dP/du, dP/dv, summed, made orthogonal to the normal), the sign in
              w: glTF's bitangent = cross(normal, tangent) · w. They go into the glb as TANGENT, so a viewer uses the
              frame the map was baked in rather than its own MikkTSpace
  guards      a hit whose normal faces away from the low normal (the far side of a thin part) or a texel the layout
              does not cover gets the flat (0, 0, 1); the empty texels then take their nearest covered value (seams)

The y axis of the map is glTF's (+Y up, OpenGL): trimesh's v is the image's up, and b follows dP/dv.
"""
import json
import struct

import numpy as np
import torch
from scipy import ndimage


def tangents(V, F, UV, N):
    """Per-vertex tangents (n, 4): xyz orthogonal to N, w = ±1 for the bitangent's side."""
    V, UV, N = np.asarray(V, np.float64), np.asarray(UV, np.float64), np.asarray(N, np.float64)
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    d1, d2 = UV[F[:, 1]] - UV[F[:, 0]], UV[F[:, 2]] - UV[F[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(det) > 1e-20, 1.0 / np.where(det == 0, 1, det), 0.0)[:, None]
    T = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    B = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    Tv, Bv = np.zeros_like(V), np.zeros_like(V)
    for k in range(3):
        np.add.at(Tv, F[:, k], T)
        np.add.at(Bv, F[:, k], B)
    t = Tv - N * (N * Tv).sum(1, keepdims=True)
    ln = np.linalg.norm(t, axis=1, keepdims=True)
    # (a vertex with no usable UV direction: any direction orthogonal to its normal)
    alt = np.cross(N, np.where(np.abs(N[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    t = np.where(ln > 1e-12, t / np.maximum(ln, 1e-12), alt / np.maximum(np.linalg.norm(alt, axis=1, keepdims=True), 1e-12))
    w = np.where((np.cross(N, t) * Bv).sum(1) < 0, -1.0, 1.0)
    return np.concatenate([t, w[:, None]], 1).astype(np.float32)


def round_normals(HV, HN, r, k=32):
    """(10-28 user: Meshy's edges are rounded, ours knife-sharp) the dense surface's normals blended over r (unit
    cube) — a Gaussian of σ = r/2 over the k nearest vertices within r, a thin plate's far side left out — so a fold
    shades as a fillet of about that radius; the vertices never move."""
    from scipy.spatial import cKDTree
    d, j = cKDTree(HV).query(HV, k=k, distance_upper_bound=r, workers=-1)
    ok = np.isfinite(d)
    j = np.where(ok, j, np.arange(len(HV))[:, None])
    J = torch.tensor(j, device='cuda')
    Wt = torch.tensor(np.where(ok, np.exp(-d ** 2 / (2 * (r / 2) ** 2)), 0.0), dtype=torch.float32, device='cuda')
    out = torch.empty_like(HN)
    for s in range(0, len(HN), 1 << 20):
        jj, ww = J[s:s + (1 << 20)], Wt[s:s + (1 << 20)]
        nn = HN[jj]
        ww = ww * ((nn * HN[s:s + (1 << 20)][:, None, :]).sum(-1) > 0)
        m = (ww[..., None] * nn).sum(1)
        out[s:s + (1 << 20)] = torch.nn.functional.normalize(m, dim=1)
    return out


def bake(V, F, UV, N, HV, HF, H, W, chunk=1 << 21):
    """The normal map (uint8 [H, W, 3], rows as the texture image) of the low mesh (V, F, UV, N) from the dense one
    (HV, HF), both in the same frame; and the share of covered texels that took the flat value."""
    import cumesh
    from image_to_3d.mesh.bvh import BVH
    import trimesh
    from image_to_3d.output import texture_color as TC
    dr, rast, ft = TC._uv_raster(UV, F, H, W)
    cov = rast[0, ..., 3] > 0
    TG = tangents(V, F, UV, N)
    att = torch.tensor(np.concatenate([V, N, TG], 1), dtype=torch.float32, device='cuda')[None].contiguous()
    a, _ = dr.interpolate(att, rast.contiguous(), ft)
    a = a[0][cov]
    p = a[:, :3]
    n = torch.nn.functional.normalize(a[:, 3:6], dim=1)
    t = a[:, 6:9]
    t = torch.nn.functional.normalize(t - n * (n * t).sum(1, keepdim=True), dim=1)
    b = torch.cross(n, t, dim=1) * torch.sign(a[:, 9:10] + 1e-9)
    hm = trimesh.Trimesh(HV, HF, process=False)
    HN = torch.tensor(np.asarray(hm.vertex_normals), dtype=torch.float32, device='cuda')
    rr = float(__import__('os').environ.get('NORMAL_ROUND', '0.0013'))   # (11-02 user: on by default; 0 = off)
    if rr > 0:
        HN = round_normals(np.asarray(HV), HN, rr)
    HFt = torch.tensor(np.asarray(HF), dtype=torch.int64, device='cuda')
    bvh = BVH(torch.tensor(np.asarray(HV), dtype=torch.float32, device='cuda'),
                       torch.tensor(np.asarray(HF), dtype=torch.int32, device='cuda'))
    out = torch.zeros(len(p), 3, device='cuda')
    flat = torch.zeros(len(p), dtype=torch.bool, device='cuda')
    # (11-02 user) the dense point as the colour's: the nearest when the low surface lies on it, else along the low
    # normal (high_low.correspond — on a cut thin part the nearest point can be the far side's, which gave a flat texel)
    from image_to_3d.output import high_low as HL
    HVt = torch.tensor(np.asarray(HV), dtype=torch.float32, device='cuda')
    size = float((HVt.max(0).values - HVt.min(0).values).max())
    fi_all, uvw_all, _, _ = HL.correspond(p.contiguous(), n.contiguous(), bvh, HVt, HFt, HL.face_normals(HVt, HFt),
                                          float(__import__('os').environ.get('BAKE_CAGE', '0.02')) * size,
                                          float(__import__('os').environ.get('BAKE_SNAP', '0.001')) * size)
    for s in range(0, len(p), chunk):
        fi, uvw = fi_all[s:s + chunk], uvw_all[s:s + chunk]
        hn = torch.nn.functional.normalize((HN[HFt[fi]] * uvw[..., None]).sum(1), dim=1)
        ns, ts, bs = n[s:s + chunk], t[s:s + chunk], b[s:s + chunk]
        bad = (hn * ns).sum(1) < 0.2                        # (the far side of a thin part, or no normal)
        loc = torch.stack([(hn * ts).sum(1), (hn * bs).sum(1), (hn * ns).sum(1)], 1)
        loc[bad] = torch.tensor([0.0, 0.0, 1.0], device='cuda')
        out[s:s + chunk], flat[s:s + chunk] = loc, bad
    img = np.zeros((H, W, 3), np.float32)
    img[..., 2] = 1.0
    c = cov.cpu().numpy()
    img[c] = torch.nn.functional.normalize(out, dim=1).cpu().numpy()
    # the empty texels from their nearest covered one: no flat line where a bilinear lookup crosses a seam
    from image_to_3d.output.high_low import nearest_covered
    iy, ix = nearest_covered(c)
    img = img[iy, ix]
    return np.clip(np.round((img * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8), float(flat.float().mean())


def tangent_attribute(path):
    """trimesh writes a vertex attribute as `_TANGENT` (application-specific names take an underscore); glTF's own
    name is TANGENT — renamed in the glb's JSON chunk in place."""
    b = bytearray(open(path, 'rb').read())
    n = struct.unpack('<I', b[12:16])[0]
    j = json.loads(b[20:20 + n])
    hit = False
    for m in j.get('meshes', []):
        for p in m['primitives']:
            if '_TANGENT' in p['attributes']:
                p['attributes']['TANGENT'] = p['attributes'].pop('_TANGENT')
                hit = True
    if not hit:
        return False
    s = json.dumps(j, separators=(',', ':')).encode()
    s += b' ' * (-len(s) % 4)
    rest = bytes(b[20 + n:])
    total = 12 + 8 + len(s) + len(rest)
    open(path, 'wb').write(bytes(b[:8]) + struct.pack('<I', total) + struct.pack('<I', len(s)) + b'JSON' + s + rest)
    return True
