"""Pixal3D's sparse U-Net decoders (shape and texture, the TRELLIS.2 design) computed in pieces — the same formulas,
a lower memory peak (ported 10-15 from the old v2/decoder_chunks.py, TRELLIS.2, b1844e7).

The decoder doubles its resolution at every level and its surface voxels grow ≈4 times; two places of the official
code make one large intermediate at once:
 1 SparseResBlockC2S3d.conv1 — for N parents, (8 children × C out) channels at once, then spread to the children:
   millions × 512 channels before the 1024 level (GBs in fp16). Channels k·C … (k+1)·C are child k's share
   (SparseChannel2Spatial: feats.reshape(N·8, C)), so the weights are cut to one child's share, 8 times, each written
   into that child's rows only: the same result, an eighth of the intermediate.
 2 SparseConvNeXtBlock3d.mlp — LayerNorm and Linear(C → 4C → C), per voxel: computed in row batches.
The official `low_vram` flag is declared and never used in forward (Pixal3D sparse_unet_vae.py).

Floating-point order can differ slightly from the one-shot computation; a subdivision decided by logit > 0 can flip
where the logit is near 0, so a few voxels of the next level may differ (v2 selftest, radius 12) — compare() measures it.

apply()    the two blocks' _forward replaced (the flex_gemm conv backend — weight layout (Co, Kd, Kh, Kw, Ci))
restore()  back to the official ones
compare()  one latent decoded both ways: voxel coordinates, feature difference, memory peaks
"""
import os

import torch
import torch.nn.functional as F
from pixal3d.models.sc_vaes import sparse_unet_vae as suv
from pixal3d.modules.sparse import config as sp_config

ROWS = int(os.environ.get('DECODER_ROWS', str(1 << 18)))     # MLP row batch (262 144 rows × 4C)
_orig = {}


def _conv_rows(conv, x, lo, hi):
    """conv's output channels lo:hi only (a view of the weights put in for the call — no copy)."""
    w, b = conv._parameters['weight'], conv._parameters['bias']
    conv._parameters['weight'] = w[lo:hi]
    conv._parameters['bias'] = None if b is None else b[lo:hi]
    try:
        return conv(x)
    finally:
        conv._parameters['weight'], conv._parameters['bias'] = w, b


def _c2s_index(up, x, sub_bin):
    """(parent index, child index) in the new voxels' order — SparseChannel2Spatial.forward's own rule."""
    cache = x.get_spatial_cache(f'channel2spatial_{up.factor}')
    if cache is not None:
        _, idx, subidx = cache
        return idx, subidx
    sub = sub_bin.feats
    n_leaf = sub.sum(dim=-1)
    subidx = sub.nonzero()[:, -1]
    idx = torch.repeat_interleave(torch.arange(x.coords.shape[0], device=x.device), n_leaf, dim=0, output_size=subidx.shape[0])
    return idx, subidx


def _c2s_forward(self, x, subdiv=None):
    if self.pred_subdiv:
        subdiv = self.to_subdiv(x)
    sub_bin = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None
    a = x.replace(F.silu(self.norm1(x.feats)))
    xu = self.updown(x, sub_bin)                        # the skip input upsampled: the new coordinates and their order
    idx, subidx = _c2s_index(self.updown, x, sub_bin)
    n_child = self.updown.factor ** 3
    co = self.out_channels
    feats = None
    for k in range(n_child):
        rows = (subidx == k).nonzero()[:, 0]
        if rows.numel() == 0:
            continue
        hk = _conv_rows(self.conv1, a, k * co, (k + 1) * co).feats
        if feats is None:
            feats = torch.empty(idx.shape[0], co, dtype=hk.dtype, device=hk.device)
        feats[rows] = hk[idx[rows]]
        del hk
    if feats is None:                                   # no child at all (an empty input)
        feats = torch.empty(0, co, dtype=x.feats.dtype, device=x.device)
    del a
    h = xu.replace(feats)
    h = h.replace(self.norm2(h.feats))
    h = h.replace(F.silu(h.feats))
    h = self.conv2(h)
    h = h + self.skip_connection(xu)
    return (h, subdiv) if self.pred_subdiv else h


def _convnext_forward(self, x):
    h = self.conv(x)
    f = h.feats
    out = None
    for i in range(0, f.shape[0], ROWS):
        o = self.mlp(self.norm(f[i:i + ROWS]))
        if out is None:
            out = torch.empty(f.shape[0], o.shape[1], dtype=o.dtype, device=o.device)
        out[i:i + ROWS] = o
    if out is None:
        out = self.mlp(self.norm(f))
    return h.replace(out) + x


def apply():
    assert sp_config.CONV == 'flex_gemm', f'the weight cut assumes the flex_gemm layout (now {sp_config.CONV})'
    if _orig:
        return
    _orig['c2s'] = suv.SparseResBlockC2S3d._forward
    _orig['cnx'] = suv.SparseConvNeXtBlock3d._forward
    suv.SparseResBlockC2S3d._forward = _c2s_forward
    suv.SparseConvNeXtBlock3d._forward = _convnext_forward


def restore():
    if _orig:
        suv.SparseResBlockC2S3d._forward = _orig.pop('c2s')
        suv.SparseConvNeXtBlock3d._forward = _orig.pop('cnx')


@torch.no_grad()
def compare(pipe, shape_slat, res):
    """One shape latent decoded at res the official way and in pieces (in that order, the official one first: it may
    run out of memory). → dict(voxels, faces, same coordinates, feature difference, memory peaks)."""
    out = {}
    for name, fn in (('official', restore), ('chunks', apply)):
        fn()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            meshes, subs = pipe.decode_shape_slat(shape_slat, res)
            m = meshes[0]
            out[name] = dict(faces=int(m.faces.shape[0]), vertices=m.vertices.detach().float().cpu(),
                             subs=[int(s.coords.shape[0]) for s in subs],
                             peakGB=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                             reservedGB=round(torch.cuda.max_memory_reserved() / 1e9, 2))
            del meshes, subs, m
        except torch.OutOfMemoryError as e:
            out[name] = dict(error='out of memory', peakGB=round(torch.cuda.max_memory_allocated() / 1e9, 2), detail=str(e)[:200])
        except RuntimeError as e:
            out[name] = dict(error=str(e)[:200], peakGB=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        torch.cuda.empty_cache()
    a, b = out.get('official', {}), out.get('chunks', {})
    if 'vertices' in a and 'vertices' in b:
        va, vb = a['vertices'], b['vertices']
        out['sameVertices'] = bool(va.shape == vb.shape and torch.equal(va, vb))
        out['maxVertexDiff'] = float((va - vb).abs().max()) if va.shape == vb.shape else None
    for k in ('official', 'chunks'):
        out.get(k, {}).pop('vertices', None)
    return out
