"""cumesh.cuBVH with the small-triangle fault taken out.

cubvh's ray-triangle test (third_party/cubvh/include/gpu/triangle.cuh) divides by rd·n with n the UNNORMALISED
cross product, through safe_divide(1, rd·n, eps=1e-6): once |rd·n| < 1e-6 the factor is clamped to ±1e6 and the
hit's u, v and t come out wrong. |n| is twice the triangle's area, so on our meshes (edges ~0.001–0.003 in generator
units, |n| ~1e-6) the test fails on most faces: measured 11-01 against a brute-force intersection, 242 of 325 rays
wrong on the closing step's 3.86 M-face mesh (dense.ply), 91 of 126 on just its first 300 k faces, 2 of 255 on the
final 277 k-face mesh, 254 of 255 on that same mesh scaled by 0.1 — and 0 once the mesh is scaled by 10. Hits were
also returned off the face itself (0.16 off its plane). The fault is the triangle size, not the face count.

BVH builds the tree on the vertices scaled by a power of two (exact in float) so a typical |n| is >= ~1e-3, and
scales distances and positions back. The scale is capped by cubvh's fixed search range MAX_DIST = 1000 (both rays and
nearest-point queries stop there; a point farther than that comes back as distance 0 on face 0): it stays below
1000 / max(8, 4·max|V|), so a point within four times the shape's reach from the origin is still found; a ray from
farther starts on the shape's bounding sphere (its depth from the given origin kept).
unsigned_distance was right unscaled (no safe_divide in it) and stays right scaled. signed_distance's 'raystab'
mode decides the sign with the same ray test, so it is fixed too.
"""
import math

import numpy as np
import torch
import cumesh

MAX_DIST = 1000.0       # cubvh/src/bvh.cu
N_TARGET = 1e-3         # wanted typical |e1 x e2| after scaling


def _cuda(x, dtype):
    if not torch.is_tensor(x):
        x = torch.as_tensor(np.asarray(x))
    return x.to(device='cuda', dtype=dtype).contiguous()


class BVH:
    def __init__(self, vertices, triangles):
        V = _cuda(vertices, torch.float32)
        F = _cuda(triangles, torch.int32)
        k = torch.randperm(len(F), device='cuda')[:200_000] if len(F) > 200_000 else slice(None)
        T = V[F[k].long()]
        n = torch.linalg.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]).norm(dim=1)
        n = float(n[n > 0].median()) if bool((n > 0).any()) else 1.0
        reach = max(8.0, 4.0 * float(V.abs().max()))
        hi = 2.0 ** math.floor(math.log2(MAX_DIST / reach))
        want = 2.0 ** math.ceil(0.5 * math.log2(N_TARGET / n)) if n < N_TARGET else 1.0
        self.scale = float(min(max(want, 1.0), max(hi, 1.0)))
        used = V[F.long().unique()]
        self.centre = (used.max(0).values + used.min(0).values) / 2
        self.radius = float((used - self.centre).norm(dim=1).max())
        self.impl = cumesh.cuBVH(V * self.scale if self.scale != 1.0 else V, F)

    def ray_trace(self, rays_o, rays_d):
        """As cuBVH's (positions, face ids, depth along rays_d's own length); a ray starting beyond the shape's sphere
        is started on it (cubvh finds nothing past MAX_DIST — 11-01: a camera 63 away, at 1°, scaled by 16, found none)."""
        s = self.scale
        o = _cuda(rays_o, torch.float32)
        d = _cuda(rays_d, torch.float32)
        dd = (d * d).sum(-1).clamp_min(1e-30)
        t0 = (((self.centre - o) * d).sum(-1) / dd - 1.01 * self.radius / dd.sqrt()).clamp_min(0.0)
        o2 = o + t0[..., None] * d
        pos, fid, dep = self.impl.ray_trace(o2 * s, d)
        return pos / s, fid, dep / s + t0

    def unsigned_distance(self, positions, return_uvw=False):
        s = self.scale
        d, fid, uvw = self.impl.unsigned_distance(_cuda(positions, torch.float32) * s, return_uvw=return_uvw)
        return d / s, fid, uvw

    def signed_distance(self, positions, return_uvw=False, mode='watertight'):
        s = self.scale
        d, fid, uvw = self.impl.signed_distance(_cuda(positions, torch.float32) * s, return_uvw=return_uvw, mode=mode)
        return d / s, fid, uvw
