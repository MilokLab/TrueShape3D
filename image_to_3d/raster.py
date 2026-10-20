"""Triangle rasteriser in plain PyTorch — the calls the pipeline made to nvdiffrast, with its inputs and outputs.

nvdiffrast's licence (NVIDIA Source Code License, 1-Way Commercial, §3.3) allows non-commercial use only (10-15
licence audit, THIRD_PARTY_NOTICES.md); this takes its place everywhere: our modules import it directly, and o_voxel's bake
(to_glb) and Pixal3D's renderers get it as `nvdiffrast.torch` through the import alias image_to_3d/__init__.py
installs. The real package was compared against (pixel by pixel, for evaluation) and uninstalled (10-16).

  rasterize(ctx, pos, tri, resolution) → (rast [B, H, W, 4] = (u, v, z/w, triangle_id + 1; 0 = empty), zeros)
      pos clip-space [B, N, 4] (or [N, 4]), tri [F, 3]; row 0 is clip y = −1 (the bottom), pixel centres at
      (i + 0.5) / size; nearest z/w wins; barycentrics perspective-correct: a point is u·v0 + v·v1 + (1 − u − v)·v2.
      Triangles with a vertex at w ≤ 0 are dropped (no near-plane clipping) and fragments outside −1 ≤ z/w ≤ 1.
  interpolate(attr, rast, tri) → (attr at each pixel [B, H, W, C], zeros)
  texture(tex, uv, filter_mode='linear') → tex sampled at uv (bilinear, u along width, v along height, wrapped)

How: each triangle's pixel box is enumerated (triangles in chunks, so memory stays bounded however large they are),
the pixels inside kept, and the nearest per pixel found with one scatter-min on (depth, triangle) packed in an int64.
"""
import torch

_CHUNK = 1 << 22          # (triangle, pixel) candidates per pass
_EMPTY = torch.iinfo(torch.int64).max


class RasterizeCudaContext:
    def __init__(self, *args, **kwargs):
        pass


RasterizeGLContext = RasterizeCudaContext


def _screen(p, tri, H, W):
    v = p[tri.long()]                                          # [F, 3, 4]
    w = v[..., 3]
    ok = (w > 1e-8).all(1)
    ws = torch.where(w > 1e-8, w, torch.ones_like(w))
    x = (v[..., 0] / ws + 1) * (W / 2)
    y = (v[..., 1] / ws + 1) * (H / 2)
    z = v[..., 2] / ws
    return x, y, z, w, ok


def _bary(x, y, px, py):
    """Screen-space barycentrics of pixel centres (px, py) in triangles (x, y) [M, 3], relative to vertex 0 (small
    differences — float32 stays exact enough for sub-pixel triangles)."""
    d1x, d1y = x[:, 1] - x[:, 0], y[:, 1] - y[:, 0]
    d2x, d2y = x[:, 2] - x[:, 0], y[:, 2] - y[:, 0]
    qx, qy = px - x[:, 0], py - y[:, 0]
    area = d1x * d2y - d2x * d1y
    area = torch.where(area.abs() > 1e-20, area, torch.full_like(area, 1e-20))
    b1 = (qx * d2y - d2x * qy) / area
    b2 = (d1x * qy - qx * d1y) / area
    return 1 - b1 - b2, b1, b2


def _one(p, tri, H, W):
    dev = p.device
    x, y, z, w, ok = _screen(p, tri, H, W)
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    x0 = torch.ceil(x.min(1).values - 0.5).clamp(0, W).long()
    x1 = torch.floor(x.max(1).values - 0.5).clamp(-1, W - 1).long()
    y0 = torch.ceil(y.min(1).values - 0.5).clamp(0, H).long()
    y1 = torch.floor(y.max(1).values - 0.5).clamp(-1, H - 1).long()
    nx, ny = (x1 - x0 + 1).clamp(min=0), (y1 - y0 + 1).clamp(min=0)
    n = torch.where(ok & (area.abs() > 1e-12), nx * ny, torch.zeros_like(nx))
    ids = torch.nonzero(n > 0)[:, 0]
    buf = torch.full((H * W,), _EMPTY, dtype=torch.int64, device=dev)
    if len(ids):
        cnt = n[ids]
        cum = torch.cumsum(cnt, 0)
        start = 0
        while start < len(ids):
            base = int(cum[start - 1]) if start else 0
            end = int(torch.searchsorted(cum, torch.tensor(base + _CHUNK, device=dev), right=True))
            end = max(end, start + 1)
            t = ids[start:end]
            c = cnt[start:end]
            k = torch.repeat_interleave(torch.arange(len(t), device=dev), c)
            off = torch.cumsum(c, 0) - c
            local = torch.arange(len(k), device=dev) - off[k]
            tk = t[k]
            px = x0[tk] + local % nx[tk]
            py = y0[tk] + torch.div(local, nx[tk], rounding_mode='floor')
            b0, b1, b2 = _bary(x[tk], y[tk], px.float() + 0.5, py.float() + 0.5)
            zz = b0 * z[tk, 0] + b1 * z[tk, 1] + b2 * z[tk, 2]
            e = -1e-6
            inside = (b0 >= e) & (b1 >= e) & (b2 >= e) & (zz >= -1) & (zz <= 1)
            pix = (py * W + px)[inside]
            zq = ((zz[inside].double() + 1) * (0.5 * (2 ** 31 - 1))).long().clamp(0, 2 ** 31 - 1)
            buf.scatter_reduce_(0, pix, (zq << 32) | tk[inside], 'amin')
            start = end
    out = torch.zeros(H * W, 4, device=dev)
    hit = torch.nonzero(buf != _EMPTY)[:, 0]
    if len(hit):
        f = buf[hit] & 0xFFFFFFFF
        b0, b1, b2 = _bary(x[f], y[f], (hit % W).float() + 0.5, torch.div(hit, W, rounding_mode='floor').float() + 0.5)
        zz = b0 * z[f, 0] + b1 * z[f, 1] + b2 * z[f, 2]
        c0, c1, c2 = b0 / w[f, 0], b1 / w[f, 1], b2 / w[f, 2]       # perspective-correct
        s = c0 + c1 + c2
        out[hit] = torch.stack([c0 / s, c1 / s, zz, (f + 1).float()], 1)
    return out.reshape(H, W, 4)


def rasterize(ctx, pos, tri, resolution, ranges=None, grad_db=True):
    H, W = int(resolution[0]), int(resolution[1])
    if pos.dim() == 2:
        if ranges is not None:
            raise NotImplementedError('raster.rasterize: range mode')
        pos = pos[None]
    with torch.no_grad():
        rast = torch.stack([_one(pos[b].float(), tri, H, W) for b in range(pos.shape[0])])
    return rast, torch.zeros_like(rast)


def interpolate(attr, rast, tri, rast_db=None, diff_attrs=None):
    B, H, W, _ = rast.shape
    a = attr if attr.dim() == 3 else attr[None].expand(B, -1, -1)
    out = torch.zeros(B, H, W, a.shape[-1], device=rast.device, dtype=a.dtype)
    tl = tri.long()
    for b in range(B):
        r = rast[b].reshape(-1, 4)
        hit = torch.nonzero(r[:, 3] > 0)[:, 0]
        if not len(hit):
            continue
        f = tl[r[hit, 3].long() - 1]
        u, v = r[hit, 0:1].to(a.dtype), r[hit, 1:2].to(a.dtype)
        val = u * a[b, f[:, 0]] + v * a[b, f[:, 1]] + (1 - u - v) * a[b, f[:, 2]]
        out[b].view(-1, a.shape[-1])[hit] = val
    return out, torch.zeros(B, H, W, 0, device=rast.device)


def texture(tex, uv, uv_da=None, mip_level_bias=None, mip=None, filter_mode='auto', boundary_mode='wrap', max_mip_level=None):
    """tex [B, Ht, Wt, C], uv [B, H, W, 2] → [B, H, W, C], bilinear ('nearest' when asked)."""
    g = uv % 1.0 if boundary_mode == 'wrap' else uv
    g = g * 2 - 1
    mode = 'nearest' if filter_mode == 'nearest' else 'bilinear'
    pad = 'border' if boundary_mode in ('clamp', 'wrap') else 'zeros'
    out = torch.nn.functional.grid_sample(tex.permute(0, 3, 1, 2), g, mode=mode, padding_mode=pad, align_corners=False)
    return out.permute(0, 2, 3, 1)


def antialias(color, rast, pos, tri, topology_hash=None, pos_gradient_boost=1.0):
    """No edge antialiasing (the pipeline never asks for it; Pixal3D's renderers would get the plain colour)."""
    return color
