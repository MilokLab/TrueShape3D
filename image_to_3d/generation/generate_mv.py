"""Pixal3D multi-view generation on an 8 GB GPU / 15 GB RAM (pixel-aligned, views fused in 3D).

usage: python -m image_to_3d.generation.generate_mv <out_prefix> <views_dir>   (views_dir from image_to_3d/views/prepare_views.py)
env:   SEED (42), I3D_PIXAL3D (runtime/src/Pixal3D), P3D_WEIGHTS (runtime/weights/Pixal3D) — image_to_3d/paths.py
       PIPE — the shape's path (make_asset.py --quality):
            cascade (default, quality low): Pixal3D's official cascade — sparse structure 32³ → 512 shape → upsampled
                → HR shape at RES (1024 default; 1536 lowered by 128 while the tokens exceed 49 152)
            direct (quality high): the sparse structure kept at 64³ (the decoder's own grid, not pooled to 32³) and the
                1024 shape sampled on it at once — no 512 stage (TRELLIS.2's '1024' type, left out of Pixal3D's run())
            low: the cascade's 32³ → 512 shape only, no HR shape, no texture (comparisons; not make_asset's path)
       TEX (1 | 0, default 1): 0 = the shape only — saved with its latent so that TEX_FROM textures it later
       TEX_FROM=<raw.pt>: the texture stage only (1024 texture flow at the shape's resolution / 16) on the shape latent
            saved there; the mesh and structure kept, the colour volume added (SAVE_RAW, or the same file);
            with TEX_MESH=<final.ply> (11-18) on that finished shape instead, encoded by TRELLIS.2's shape encoder
            (texture_on_mesh: TEX_RES 1024, TEX_TOKEN_CAP 12000)
       POST (1 | 0, default 1): 0 = no GLB here, only SAVE_RAW (the mesh/ and output/ steps post-process it)

Pixal3D (TencentARC, SIGGRAPH 2026, MIT; github.com/TencentARC/Pixal3D) builds on TRELLIS.2 but conditions every voxel
on the image features at the pixel its camera ray passes through (back-projection), with several views averaged per
voxel — instead of TRELLIS.2's cross-attention to the whole image. Its own inference_mv.py is run here with the
official settings; only what does not fit this machine is changed, the same way as the old v2/generate.py (removed):

  - flow models (four of 5.4–5.6 GB) loaded when their stage moves them to the GPU and dropped after it
    (the official from_pretrained loads all of them into RAM at start: 22 GB against 15)
  - one local DINOv3 (tools/convert_dinov3.py) shared by the four stage extractors instead of four downloads of it;
    transformers 5.x keeps its blocks under .model.layer, the extractor reads .layer (aliased)
  - no background-removal model (RMBG-2.0 has its own licence; the views arrive as RGBA) and no pipeline-level
    image model (the stages use their own extractors)
  - NATTEN 0.17.5 (the prebuilt wheel for torch 2.6 / CUDA 12.4): NAF, the feature upsampler, has a path for it
  - the shape / texture conditioning projected at the stage's voxels only, not over the dense grid it then samples
    (get_proj_cond_shape_sparse: the dense 64³ one ran out of memory on 8 GB)
  - NAF's upsampling run in channel slices that keep its heads (project_single_view_lowmem), each slice sampled
    onto the grid at once: the texture stage's 1024² × 1 024-channel map is 4.3 GB per view in fp32
"""
import gc
import json
import os
import resource
import sys
import time

from image_to_3d import paths

REPO = paths.PIXAL3D
WEIGHTS = paths.P3D_WEIGHTS
DINO = paths.DINO
CWD = os.getcwd()  # (paths on the command line are relative to where it was started)
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault('ATTN_BACKEND', 'flash_attn')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import torch  # noqa: E402

import inference_mv as im  # noqa: E402  (the official script: its constants, view loading and settings)
from pixal3d import models as p3models  # noqa: E402
from pixal3d.modules import image_feature_extractor  # noqa: E402
from pixal3d.pipelines import Pixal3DMVImageTo3DPipeline, rembg  # noqa: E402
import o_voxel  # noqa: E402




def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def native_path(path):
    """The native-dtype copy of a pipeline model's weights (tools/native_weights.py): <weights>/ckpts_native/<name>."""
    return os.path.join(os.environ.get('NATIVE_WEIGHTS', os.path.join(os.path.dirname(os.path.dirname(path)), 'ckpts_native')),
                        os.path.basename(path) + '.safetensors')


def fast_load(path, device):
    """A pipeline model as pixal3d.models.from_pretrained makes it — the same values: load_state_dict there copies the
    file's fp32 tensors into the model's own dtypes (bf16 torso), as copy_ does here — without its two costs (10-15:
    a 5.5 GB flow model took 31–777 s to load at an RSS of 10.6–12.7 GB, swapping): the model is built on the meta
    device (no random initialisation, no memory) and given empty storage on `device`, then each tensor of the file is
    read and copied in one at a time. Tensors __init__ computes outside the state dict (the sparse attention's rope
    frequencies) are computed again; any other one left empty stops the load."""
    from safetensors import safe_open
    from pixal3d.modules.sparse.attention.rope import SparseRotaryPositionEmbedder as Rope
    cfg = json.load(open(f'{path}.json'))
    with torch.device('meta'):
        m = getattr(p3models, cfg['name'])(**cfg['args'])
    m = m.to_empty(device=device)
    for mod in m.modules():
        if isinstance(mod, Rope):
            mod.freqs = Rope(mod.head_dim, mod.dim, mod.rope_freq).freqs
        for k, v in vars(mod).items():
            if isinstance(v, torch.Tensor) and v.is_meta:
                raise RuntimeError(f'fast_load: {type(mod).__name__}.{k} computed in __init__, not in the file')
    sd = m.state_dict()
    # NATIVE_WEIGHTS (dir, default <weights>/ckpts_native): the same file with each tensor already in the dtype the
    # model holds it in (tools/native_weights.py — the same fp32 → bf16 rounding copy_ does, done once): half the read
    src = native_path(path)
    if not os.path.exists(src):
        src = f'{path}.safetensors'
    with open(src, 'rb') as fh:                         # the tensors in the file's own order (one sequential read)
        n_ = int.from_bytes(fh.read(8), 'little')
        head = json.loads(fh.read(n_))
    order = sorted((k for k in head if k != '__metadata__'), key=lambda k: head[k]['data_offsets'][0])
    if set(order) != set(sd):
        raise RuntimeError(f'fast_load: {len(set(sd) - set(order))} tensors missing, {len(set(order) - set(sd))} unexpected')
    with torch.no_grad(), safe_open(src, framework='pt', device='cpu') as f:
        for k in order:
            sd[k].copy_(f.get_tensor(k))
    return m


class LazyModel:
    """A pipeline model that exists in RAM only between .to(cuda) and .cpu() of its own stage (as in v2)."""

    def __init__(self, key, path):
        d = self.__dict__
        d['_key'], d['_path'], d['_m'], d['_pending'] = key, path, None, {}
        d['_cfg'] = json.load(open(f'{path}.json'))['args']

    def _load(self, device='cpu'):
        d = self.__dict__
        if d['_m'] is None:
            ts = time.time()
            m = fast_load(d['_path'], device)
            m.eval()
            for k, v in d['_pending'].items():
                setattr(m, k, v)
            d['_m'] = m
            print(f'[load] {d["_key"]} {time.time() - ts:.1f}s on {device}, RSS peak {rss_gb():.1f} GB', flush=True)
        return d['_m']

    def to(self, device):
        self._load(str(device)).to(device)
        return self

    def cuda(self):
        return self.to('cuda')

    def cpu(self):
        self.__dict__['_m'] = None
        gc.collect()
        torch.cuda.empty_cache()
        return self

    def eval(self):
        return self

    def __getitem__(self, i):
        assert i == 0
        return self

    def __getattr__(self, k):
        d = self.__dict__
        if d['_m'] is None and k in d['_cfg']:
            return d['_cfg'][k]
        return getattr(self._load(), k)

    def __setattr__(self, k, v):
        self.__dict__['_pending'][k] = v
        if self.__dict__['_m'] is not None:
            setattr(self.__dict__['_m'], k, v)

    def __call__(self, *a, **k):
        return self._load()(*a, **k)


class _Nothing:
    """Stands in for the pipeline-level image model and the background remover (never used on RGBA views)."""

    def __init__(self, *a, **k):
        pass

    def to(self, *a, **k):
        return self

    cuda = cpu = to


def patch():
    # flow models / decoders: lazy
    orig = p3models.from_pretrained

    def lazy(path, **kw):
        # the config beside the weights in the original ckpts; the weights from there or their native copy (10-19: the
        # original 5.5 GB fp32 flow files deleted — only the native ones are read)
        if os.path.exists(f'{path}.json') and (os.path.exists(f'{path}.safetensors') or os.path.exists(native_path(path))):
            return LazyModel(os.path.basename(path), path)
        return orig(path, **kw)

    LazyModel._orig = orig  # (a LazyModel loads through the original)
    p3models.from_pretrained = lazy  # the module base.from_pretrained reads
    # no pipeline-level DINOv3 / RMBG
    setattr(image_feature_extractor, 'DinoV3FeatureExtractor', _Nothing)
    setattr(rembg, 'BiRefNet', _Nothing)
    # one local DINOv3 for all stage extractors, with the .layer the extractor reads
    import transformers
    cls = transformers.DINOv3ViTModel
    cache = {}
    orig_fp = cls.from_pretrained.__func__

    def shared(klass, name, *a, **k):
        if 'model' not in cache:
            m = orig_fp(klass, DINO, *a, **k)
            if not hasattr(m, 'layer'):
                m.layer = m.model.layer
            cache['model'] = m
            print(f'[dino] local DINOv3 {DINO} (shared by the stage extractors)', flush=True)
        return cache['model']

    cls.from_pretrained = classmethod(shared)


def get_proj_cond_shape_sparse(self, image_cond_model, image, coords, camera_angle_x=None, distance=None, mesh_scale=1.0,
                               grid_resolution_override=None, zoom=None):
    """
    The shape / texture stages' conditioning, projected at the stage's voxels only. The official one projects every
    point of the dense R³ grid (64³ = 262 144 points × 2 048 channels = 2 GiB per view in fp32, an accumulator of as
    much, NAF's intermediates on top: over 8 GB) and then keeps the voxels in `coords`. Here the projection grid holds
    just those points (same points, same order as the lookup) — the same features, a fraction of the memory.
    """
    from pixal3d.modules.sparse import SparseTensor
    views = self._views_of(image)
    device = self.device
    if self.low_vram:
        image_cond_model.to(device)
    base_grid = image_cond_model.proj_grid
    R = grid_resolution_override or image_cond_model.grid_resolution
    grid = base_grid if R == base_grid.grid_resolution else base_grid.__class__(grid_resolution=R, image_resolution=base_grid.image_resolution).to(device)
    full = grid.grid_points
    lin = coords[:, 1].long() * R * R + coords[:, 2].long() * R + coords[:, 3].long()   # (x, y, z) of the 'ij' meshgrid
    grid.grid_points = full[lin.to(full.device)]
    if zoom is not None:
        # (adaptive resolution, 10-20) the grid spans a box of the object, not all of it: box centre c (unit cube, the
        # coords' x, y, z) and size s — ProjGrid's points are 2·(unit-cube position) turned (x, y, z) → (x, −z, y)
        (cx, cy, cz), s = zoom
        grid.grid_points = grid.grid_points * s + torch.tensor([2 * cx, -2 * cz, 2 * cy], device=full.device,
                                                               dtype=full.dtype)
    image_cond_model.proj_grid = grid
    try:
        z_global, z_proj = self._run_extractor(image_cond_model, views, camera_angle_x, distance, mesh_scale)
    finally:
        grid.grid_points = full
        image_cond_model.proj_grid = base_grid
    assert z_global.shape[0] == 1, 'one object at a time'
    feats = z_proj[0]
    if self.low_vram:
        image_cond_model.cpu()
    return {
        'cond': {'global': z_global, 'proj': SparseTensor(feats=feats, coords=coords)},
        'neg_cond': {'global': torch.zeros_like(z_global), 'proj': SparseTensor(feats=torch.zeros_like(feats), coords=coords)},
    }


def naf_image_encode(enc, x, output_size, rows=1 << 16):
    """NAF's ImageEncoder.forward (valeoai/NAF src/model/naf.py), the same operations with fewer full-size copies alive
    at once (10-15: the texture stage's 1024² encoding went from 1.5 to 6.1 GB, the run's peak): the two branches written
    into one tensor in turn instead of cat; the adaptive pooling skipped when it maps a size onto itself (each output
    cell is then one input cell — a copy); RoPE, per position, applied to position batches written straight into the
    output layout. GroupNorm, which needs the whole map, is left as it is. NAF_ENC=0: the official forward."""
    import torch.nn.functional as Fn
    if os.environ.get('NAF_ENC', '1') != '1':
        return enc(x, output_size=output_size)
    o = output_size
    if x.shape[-2] > 4 * o[0] or x.shape[-1] > 4 * o[1]:
        x = Fn.interpolate(x, size=(min(x.shape[-2], 4 * o[0], 4 * o[1]), min(x.shape[-1], 4 * o[1], 4 * o[0])),
                           mode='bilinear', align_corners=False)
    if enc.use_encoder:
        a = enc.encoder(x)
        y = torch.empty(a.shape[0], enc.out_channels, *a.shape[-2:], dtype=a.dtype, device=a.device)
        y[:, :a.shape[1]] = a
        ca = a.shape[1]
        del a
        b = enc.sem_encoder(x)
        if b.dtype != y.dtype:                              # (cat promotes; keep its result type)
            y = y.to(torch.promote_types(y.dtype, b.dtype))
        y[:, ca:] = b
        del b
    else:
        y = x
    if tuple(y.shape[-2:]) != tuple(o):
        y = Fn.adaptive_avg_pool2d(y, output_size=o)
    r = enc.rope
    B, C, H, W = y.shape
    if (H, W) != r._cached_hw:
        r._cached_coords = r.create_coordinate(H=H, W=W)
        r._cached_hw = (H, W)
    coords = r._cached_coords
    n = r.num_heads
    yv = y.reshape(B, n, C // n, H * W)                     # 'b (n d) h w' read as [b, n, d, hw]
    out = None
    for i in range(0, H * W, rows):
        z = r.rotate(yv[..., i:i + rows].transpose(-1, -2), coords[i:i + rows])      # [b, n, rows, d]
        if out is None:
            out = torch.empty(B, n, C // n, H * W, dtype=z.dtype, device=z.device)
        out[..., i:i + rows] = z.transpose(-1, -2)
        del z
    del y, yv
    return out.reshape(B, C, H, W)


def project_single_view_lowmem(self, z_patchtokens_spatial, image_for_naf, camera_angle_x_v, distance_v, mesh_scale_v, calc_mat_v):
    """
    One view's features on the projection grid, as the official _project_single_view, without ever holding NAF's
    whole upsampled map: the texture stage upsamples to 1024² × 1 024 channels (4.3 GB per view in fp32; NAF's own
    resize of the values to that size alone fills an 8 GB card).

    NAF (valeoai/NAF) upsamples the values by neighbourhood attention whose weights come from the image only (queries
    and keys: its image encoder), per head — the value channels are split into 4 heads and never mixed. So the values
    go through one head at a time (its own query / key channels), in slices of its value channels, each slice sampled
    onto the grid at once and put back in its channels: the same result, a slice of the memory. The image encoder,
    queries and keys are computed once.
    """
    z_lr = self.proj_grid(z_patchtokens_spatial, camera_angle_x_v, distance_v, mesh_scale_v, calc_mat_v)
    if not self.use_naf_upsample:
        return z_lr
    self._load_naf()
    naf = self.naf_model
    feats = z_patchtokens_spatial.permute(0, 3, 1, 2)                      # [b, C, h, w]
    b, C = feats.shape[:2]
    up = naf.upsampler
    heads = up.num_heads
    d = C // heads
    step = 64                                                              # value channels per call
    z_hr = torch.empty(b, z_lr.shape[1], C, dtype=z_lr.dtype, device=z_lr.device)
    with torch.autocast('cuda', dtype=torch.float16):
        x = naf_image_encode(naf.image_encoder, image_for_naf, self.naf_target_size)
        q = naf.query_encoder(x)
        k = naf.key_encoder(x, feats)
        del x
        dq = q.shape[1] // heads
        # one head at a time (its own query / key channels, the scale unchanged: fixed at construction), so the
        # neighbourhood weights (H·W·81 per head) are a quarter of all heads'
        up.num_heads = 1
        try:
            for h in range(heads):
                qh, kh = q[:, h * dq:(h + 1) * dq], k[:, h * dq:(h + 1) * dq]
                for j in range(0, d, step):
                    c0, c1 = h * d + j, h * d + min(j + step, d)
                    hr = up(qh, kh, feats[:, c0:c1])                           # [b, c1 − c0, H, W]
                    z_hr[:, :, c0:c1] = self.proj_grid(hr.float(), camera_angle_x_v, distance_v, mesh_scale_v, calc_mat_v, BHWC=False).to(z_hr.dtype)
                    del hr
        finally:
            up.num_heads = heads
    return torch.cat([z_lr, z_hr], dim=-1)


class Fusion:
    """
    FUSE=hull | coords:<raw.pt or structure .npz>: the views' features fused per voxel by who sees it, instead of
    Pixal3D's plain mean over views (DinoV3ProjMultiViewFeatureExtractor: every view's feature at the pixel a voxel
    projects to is summed and divided by V, with no occlusion test — the rear camera hands its tail-fin feature to a
    nose voxel it cannot see, and every added view thins out the views that do see it).

    Per stage, per view: the voxels are projected the extractor's own way; a proxy of the object is z-buffered in that
    view; a voxel behind the proxy surface (deeper than the nearest proxy depth at its pixel + a tolerance) is occluded
    and weighted FUSE_OCC (default 0.05); a visible one or one over empty proxy (the view says nothing is there — its
    carving kept) weighs 1. FUSE_ANCHOR multiplies the first two views (front, side). The weights are normalised over
    the views per voxel and each view's projection is scaled by V·w̃ before the extractor's own sum / V, so the fused
    feature is a convex combination like the mean (a voxel no view sees: all equal, the mean).
      hull            the visual hull of the views' alpha masks on a 64³ grid, built in the extractor's own frame
      coords:<file>   a shape made before (a 2-view run's raw.pt, or structure.npz coords64), at 64³
    z_global (the views' CLS / register tokens) stays the mean.
    """

    def __init__(self, spec, views_dir, files):
        import numpy as np
        from PIL import Image
        self.spec = spec
        self.occ_w = float(os.environ.get('FUSE_OCC', '0.05'))
        # The ballot (10-25 FUSE_VIS, the rule itself since 10-26; FUSE_VIS=0 the hull's occlusion alone): "not seen" is not "absent". A voxel a view sees
        # unhidden but just outside its outline (within VIS_BAND px of 1024 — the camera's and the drawing's error) while
        # another view sees it unhidden INSIDE its outline is 'unknown' for that view, not absence: that view's weight
        # there is VIS_UNK. Farther outside, a view that alone says absent where another has the place inside is a
        # conflict, also VIS_UNK (lone_ok: only where its axes are bounded by another view too); two views or more saying
        # absent stay absence. Hidden voxels: FUSE_OCC as before
        self.vis = os.environ.get('FUSE_VIS', '1') == '1'
        self.vis_band = float(os.environ.get('VIS_BAND', '24'))
        self.vis_unk = float(os.environ.get('VIS_UNK', '0.2'))
        self.anchor = float(os.environ.get('FUSE_ANCHOR', '1'))
        self.masks = torch.stack([torch.tensor(np.asarray(Image.open(os.path.join(views_dir, f)).convert('RGBA'))[..., 3] > 127)
                                  for f in files]).cuda()
        self.proxy = None              # [M, 3] in the extractor's grid frame (before the mesh-scale division)
        self.log = []
        self.views_dir, self.files = views_dir, list(files)
        # (10-14 cleanup) removed: the agreement-with-the-others weightings — FUSE_PLANE (1:3 plane scores, per view
        # and per place, with the pixel check: under the new stage 0 they turned down the one view that alone draws a
        # part right), FUSE_AXIS (per-axis trust, not adopted 10-11), FUSE_SMOOTH (feature smoothing, dropped 10-12).
        # FUSE_PARTS=<npz>[,<npz>…] (10-06; since 10-26 the integration's fuse.npz for the second pass and the texture):
        # cells on the 64³ grid in groups, and per group and view a weight — each voxel's weight from a view multiplied by
        # it (^FUSE_PART_G, at least FUSE_PART_MIN); several files multiply. (Its first use, stage 4's part weights from
        # stage4_prep.py, went with that path 10-27.)
        self.parts = []
        for fp in [x for x in os.environ.get('FUSE_PARTS', '').split(',') if x]:
            pz = np.load(os.path.normpath(os.path.join(CWD, fp)))
            pf = [str(x) for x in pz['files']]
            seen = np.ones((int(pz['seen'].shape[0]), len(files)), np.float32)
            for k, f in enumerate(files):
                if f in pf:
                    seen[:, k] = pz['seen'][:, pf.index(f)]
            g_ = float(os.environ.get('FUSE_PART_G', '1'))
            fmin = float(os.environ.get('FUSE_PART_MIN', '0.05'))
            self.parts.append(dict(pts=self.from_index(torch.tensor(pz['cells64']).float(), 64).cuda(),
                                   part=torch.tensor(pz['part']).long().cuda(),
                                   f=torch.tensor(np.maximum(seen, 0) ** g_).clamp(min=fmin).cuda()))
            print(f'[fuse] parts ({os.path.basename(fp)}): {len(pz["part"])} cells at 64³, {seen.shape[0]} parts, per-view share seen '
                  f'(gamma {g_}, floor {fmin})', flush=True)
        if spec.startswith('coords:'):
            p = os.path.normpath(os.path.join(CWD, spec[7:]))
            if p.endswith('.pt'):
                r = torch.load(p, weights_only=False)
                c = torch.unique(r['coords'].long() * 64 // int(r['grid']), dim=0)
            else:
                c = torch.tensor(np.load(p)['coords64']).long()
            self.proxy = self.from_index(c.float(), 64).cuda()

    def lone_ok(self, v, V):
        """Whether view v's lone "absent" may be read as a conflict: every world axis its outline bounds (those across its
        line of sight) is bounded by another of the first V views too. From the views' cameras (transforms.json)."""
        if not hasattr(self, '_fwd'):
            import json as _j
            import numpy as np
            fr = {f['file_path']: f for f in _j.load(open(os.path.join(self.views_dir, 'transforms.json')))['frames']}
            self._fwd = [-np.array(fr[f]['transform_matrix'])[:3, 2] if f in fr else None for f in self.files]
        import numpy as np
        if self._fwd[v] is None:
            return False
        bounds = lambda k: {a for a in range(3) if self._fwd[k] is not None and abs(self._fwd[k][a]) < 0.5}
        others = set().union(*[bounds(k) for k in range(V) if k != v]) if V > 1 else set()
        return bounds(v) <= others

    def ballot_picture(self, path, P2, ins, unks, res, R):
        import numpy as np
        from PIL import Image, ImageDraw
        T = 320
        H, W = self.masks.shape[1:]
        canvas = Image.new('RGB', (T * len(P2), T + 24), 'white')
        d = ImageDraw.Draw(canvas)
        for v, (p2, ok, hid) in enumerate(P2):
            img = np.where(self.masks[v].cpu().numpy()[..., None], 200, 255).astype(np.uint8).repeat(3, -1)
            r_ = max(1, int(W / R / 3))            # a cell's footprint, roughly
            for m, c in ((ok & hid, (60, 110, 230)), (ins[v], (60, 170, 80)), (unks[v], (235, 190, 30))):
                q = p2[m]
                x = (q[:, 0] * W / res).long().clamp(0, W - 1).cpu().numpy()
                y = (q[:, 1] * H / res).long().clamp(0, H - 1).cpu().numpy()
                for dx in range(-r_, r_ + 1):
                    for dy in range(-r_, r_ + 1):
                        img[np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)] = c
            canvas.paste(Image.fromarray(img).resize((T, T)), (T * v, 24))
            d.text((T * v + 4, 4), f'{self.files[v]} — grid {R}: green seen, blue hidden, yellow unknown', fill='black')
        canvas.save(path)

    @staticmethod
    def from_index(c, R):
        """Index (x, y, z) at R³ → the point ProjGrid puts there: linspace(−1, 1, R), axes turned (x, −z, y)."""
        u = -1 + 2 * c / (R - 1)
        return torch.stack([u[:, 0], -u[:, 2], u[:, 1]], 1)

    def project(self, pts, calc, cam, res):
        from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import project_points_to_image_batch
        p2, d, ok = project_points_to_image_batch(pts, calc[None], cam.reshape(1), res)
        return p2[0], d[0], ok[0]

    def inside(self, v, p2, ok, res):
        H, W = self.masks.shape[1:]
        x = (p2[:, 0] * W / res).long().clamp(0, W - 1)
        y = (p2[:, 1] * H / res).long().clamp(0, H - 1)
        return ok & self.masks[v, y, x]

    def build_hull(self, calc, cam, scale, res):
        import torch.nn.functional as Fn
        g = torch.arange(64, device='cuda').float()
        c = torch.stack(torch.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
        pts = self.from_index(c, 64)
        keep = torch.ones(len(pts), dtype=torch.bool, device='cuda')
        m0 = self.masks
        # the masks widened by 3 px of 512 (camera fit error), only for carving
        self.masks = Fn.max_pool2d(m0[:, None].float(), 7, 1, 3)[:, 0] > 0
        for v in range(len(calc)):
            p2, _, ok = self.project(pts / scale / 2, calc[v], cam[v], res)
            keep &= self.inside(v, p2, ok, res)
        self.masks = m0
        self.proxy = pts[keep]
        print(f'[fuse] visual hull: {int(keep.sum())} of 64³ voxels', flush=True)

    def weights(self, ext, camera_angle_x, distance, mesh_scale, transform_matrix):
        from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import compute_relative_calc_mat
        calc = compute_relative_calc_mat(transform_matrix, distance, ext.proj_grid.front_view_transform_matrix)[0].float()
        cam = camera_angle_x[0].float()
        scale = float(mesh_scale.reshape(-1)[0])
        res = ext.proj_grid.image_resolution
        R = ext.proj_grid.grid_resolution
        V = len(calc)
        if self.proxy is None:
            self.build_hull(calc, cam, scale, res)
        if not getattr(self, 'checked', False):
            self.checked = True
            for v in range(V):
                p2, _, ok = self.project(self.proxy / scale / 2, calc[v], cam[v], res)
                print(f'[fuse] proxy inside view {v} outline: {float(self.inside(v, p2, ok, res).float().mean()):.1%}', flush=True)
        pts = ext.proj_grid.grid_points.float() / scale / 2
        # depth tolerance: two proxy voxels or one stage voxel, whichever is larger (a coarse stage voxel's centre can
        # sit well behind the surface it carries)
        tol = max(2 * 2 / 63, 2 / max(R - 1, 1)) / scale / 2
        nb = 128
        # FUSE_PROXY=self (11-07, a test, off by default): once a stage's grid is the structure itself (sparse, not the
        # dense first grid), its own occupied voxels hide one another instead of the visual hull. The hull cannot carve
        # a hollow (a pickup's bed, a deck between superstructures): the one view that sees such a floor was judged
        # hidden behind the hull's filled block (FUSE_OCC) and the floor's feature came from views that cannot see it
        proxy = self.proxy
        if os.environ.get('FUSE_PROXY') == 'self' and len(pts) < R ** 3:
            proxy = ext.proj_grid.grid_points.float()
            print(f'[fuse] stage grid {R}³: occlusion by the stage\'s own {len(proxy)} voxels (FUSE_PROXY=self)', flush=True)
        Wt = torch.ones(V, len(pts), device='cuda')
        occl, P2 = [], []
        for v in range(V):
            q2, qd, qok = self.project(proxy / scale / 2, calc[v], cam[v], res)
            qb = (q2[qok] * nb / res).long().clamp(0, nb - 1)
            qd = qd[qok]
            zb = torch.full((nb * nb,), float('inf'), device='cuda')
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    bx, by = (qb[:, 0] + dx).clamp(0, nb - 1), (qb[:, 1] + dy).clamp(0, nb - 1)
                    zb.scatter_reduce_(0, by * nb + bx, qd, 'amin')
            p2, d, ok = self.project(pts, calc[v], cam[v], res)
            b = (p2 * nb / res).long().clamp(0, nb - 1)
            hidden = ok & (d > zb[b[:, 1] * nb + b[:, 0]] + tol)
            Wt[v] = torch.where(hidden, torch.full_like(d, self.occ_w), torch.ones_like(d))
            P2.append((p2, ok, hidden))
            if v < 2:
                Wt[v] *= self.anchor
            occl.append(round(float(hidden.float().mean()), 3))
        if self.vis:
            import numpy as np
            if not hasattr(self, 'dist'):
                from scipy import ndimage as ndi
                self.dist = torch.tensor(np.stack([ndi.distance_transform_edt(~m.cpu().numpy()) for m in self.masks]),
                                         dtype=torch.float32, device='cuda')
            H_, W_ = self.masks.shape[1:]
            ins, dout, inall = [], [], []
            for v in range(V):
                p2, ok, hid = P2[v]
                x = (p2[:, 0] * W_ / res).long().clamp(0, W_ - 1)
                y = (p2[:, 1] * H_ / res).long().clamp(0, H_ - 1)
                seen = ok & ~hid                                        # unhidden in this view
                ins.append(seen & self.masks[v, y, x])
                inall.append(ok & self.masks[v, y, x])                  # inside its outline, hidden or not
                dout.append(torch.where(seen, self.dist[v, y, x] * 1024 / W_, torch.full_like(p2[:, 0], 1e9)))
            ins, inall = torch.stack(ins), torch.stack(inall)
            # (10-26, the ballot) a lone "absent": one view alone has the place outside its outline (seen, past the band)
            # while another view has it inside — a conflict, not an absence, when the axes that view's outline bounds
            # are bounded by another view too (lone_ok). A view that alone bounds an axis (a sheet with no plan: the
            # side alone bounds the length) keeps its word — else one view's extrusion would stand unchecked
            outside = torch.stack([(dout[v] > self.vis_band) & (dout[v] < 1e8) for v in range(V)])
            n_out = outside.sum(0)
            unk_share = []
            unks = []
            for v in range(V):
                elsewhere = (ins.sum(0) - ins[v].float()) > 0
                unk = elsewhere & (dout[v] > 0) & (dout[v] <= self.vis_band)
                if self.lone_ok(v, V):
                    others_in = (inall.sum(0) - inall[v].float()) > 0
                    unk = unk | (outside[v] & (n_out == 1) & others_in)
                Wt[v] = torch.where(unk, Wt[v] * self.vis_unk, Wt[v])
                unk_share.append(round(float(unk.float().mean()), 4))
                unks.append(unk)
            # BALLOT_PNG=<file> (10-26, the ballot's picture): per view, where its word is "seen" (inside its outline,
            # green), "hidden" (behind the hull, blue) and "not seen — unknown" (yellow), once, at the first grid
            if os.environ.get('BALLOT_PNG') and R >= getattr(self, 'drew_R', 0):
                self.drew_R = R                    # (every grid in turn: the finest one is what stays)
                self.ballot_picture(os.environ['BALLOT_PNG'], P2, ins, unks, res, R)
            self.log.append(dict(grid=R, vis_unknown_share_per_view=unk_share, vis_band=self.vis_band, vis_unk=self.vis_unk))
            print(f'[fuse] stage grid {R}³: visibility — unknown (just outside one outline, inside another) per view {unk_share}', flush=True)
        for part_ in self.parts:
            # each stage voxel → the part of the nearest part cell within 1.5 cells of 64³ (none: weights untouched)
            P = part_['pts']
            gp = ext.proj_grid.grid_points.float()
            pid = torch.full((len(gp),), -1, dtype=torch.long, device='cuda')
            for a in range(0, len(gp), 2048):
                d_, j_ = torch.cdist(gp[a:a + 2048], P).min(1)
                pid[a:a + 2048] = torch.where(d_ < 1.5 * 2 / 63, part_['part'][j_], torch.full_like(j_, -1))
            has = pid >= 0
            fac = torch.ones(V, len(gp), device='cuda')
            fac[:, has] = part_['f'][pid[has]].T[:V]
            Wt = Wt * fac
            self.log.append(dict(grid=R, part_voxels=int(has.sum())))
            print(f'[fuse] stage grid {R}³: part weights on {int(has.sum())} of {len(gp)} voxels', flush=True)
        Wt = Wt / Wt.sum(0, keepdim=True)
        # FUSE_DUMP=<prefix> (11-08, development, off by default): each stage's voxels, per-view "hidden" and the final
        # per-view weights to <prefix>_<R>.npz — to read which views carry a region (a pickup's bed floor)
        if os.environ.get('FUSE_DUMP'):
            import numpy as np
            np.savez_compressed(f"{os.environ['FUSE_DUMP']}_{R}.npz",
                                pts=ext.proj_grid.grid_points.float().cpu().numpy(),
                                hidden=torch.stack([h for _, _, h in P2]).cpu().numpy(),
                                weights=Wt.cpu().numpy())
        self.log.append(dict(grid=R, image=res, voxels=len(pts), occluded_share_per_view=occl))
        print(f'[fuse] stage grid {R}³ image {res}: {len(pts)} voxels, occluded share per view {occl}', flush=True)
        return Wt * V


def install_fusion(fusion):
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjMultiViewFeatureExtractor as X
    forward0, project0 = X.forward, X._project_single_view

    def forward(self, image, camera_angle_x=None, distance=None, mesh_scale=None, transform_matrix=None):
        self._fuse_w = fusion.weights(self, camera_angle_x, distance, mesh_scale, transform_matrix)
        self._fuse_i = 0
        try:
            return forward0(self, image, camera_angle_x=camera_angle_x, distance=distance, mesh_scale=mesh_scale,
                            transform_matrix=transform_matrix)
        finally:
            self._fuse_w = None

    def project(self, *a, **k):
        w = getattr(self, '_fuse_w', None)
        z = project0(self, *a, **k)
        if w is not None:
            z.mul_(w[self._fuse_i].to(z.dtype)[None, :, None])
            self._fuse_i += 1
        return z

    X.forward, X._project_single_view = forward, project


def install_feature_capture(path):
    """SAVE_FEAT=<npz>: the views' fused DINOv3 features on the shape stage's 32³ structure cells (the conditioning
    the shape is generated from), saved with the cells' indices — the parts are read from them (image_to_3d/parts/part_split.py).
    The first shape conditioning on the structure is taken: 32³ in the cascade (quality low: the 512 stage), 64³ in
    the direct run (quality high: the 1024 stage), whose cells are averaged into their 32³ parents."""
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjMultiViewFeatureExtractor as X
    import numpy as np
    forward0 = X.forward
    done = []

    def forward(self, *a, **k):
        out = forward0(self, *a, **k)
        R = int(self.proj_grid.grid_resolution)
        if R in (32, 64) and not done:
            done.append(1)
            P = self.proj_grid.grid_points.float().cpu().numpy()
            # ProjGrid's point (u0, −u2, u1), u = −1 + 2c/(R−1) → the cell index c
            idx = np.rint(np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1).__add__(1) * (R - 1) / 2).astype(np.int64)
            z = out[1][0].float().cpu().numpy()
            if R == 64:
                idx, inv = np.unique(idx // 2, axis=0, return_inverse=True)
                inv = inv.reshape(-1)
                acc = np.zeros((len(idx), z.shape[1]), np.float64)
                np.add.at(acc, inv, z)
                z = acc / np.bincount(inv)[:, None]
            idx, z = idx.astype(np.int16), z.astype(np.float16)
            np.savez_compressed(path, feats=z, cells=idx)
            print(f'[feat] fused features saved: {z.shape[0]} cells × {z.shape[1]} → {path}', flush=True)
        return out

    X.forward = forward


def record(pipe, stages, name):
    orig = getattr(pipe, name)

    def run(*a, **k):
        torch.cuda.reset_peak_memory_stats()
        ts = time.time()
        print(f'[stage] {name} …', flush=True)
        try:
            r = orig(*a, **k)
        except BaseException:
            # the peak up to the failure (an out-of-memory stops the run here): PyTorch's own and the device's free now
            free, total = torch.cuda.mem_get_info()
            print(f'[stage] {name} FAILED after {time.time() - ts:.1f}s, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB '
                  f'allocated / {torch.cuda.max_memory_reserved() / 1e9:.2f} GB reserved by PyTorch, device free now '
                  f'{free / 1e9:.2f} of {total / 1e9:.2f} GB, RSS peak {rss_gb():.2f} GB', flush=True)
            raise
        torch.cuda.synchronize()
        s = dict(stage=name, seconds=round(time.time() - ts, 1), peakVRAMGB=round(torch.cuda.max_memory_allocated() / 1e9, 2), peakRSSGB=round(rss_gb(), 2))
        stages.append(s)
        print(f'[stage] {name} {s["seconds"]}s, peak VRAM {s["peakVRAMGB"]} GB, RSS peak {s["peakRSSGB"]} GB', flush=True)
        return r

    setattr(pipe, name, run)


def _cam(views):
    return dict(camera_angle_x=views['camera_angle_x'], distance=views['camera_distance'], mesh_scale=views['mesh_scale'])


def _hr_sample(pipe, cond, coords, res, tag, shape_params):
    """The 1024 shape flow sampled on the given voxels (Pixal3D's HR shape stage), de-normalised."""
    from pixal3d.modules.sparse import SparseTensor
    fm = pipe.models['shape_slat_flow_model_1024']
    noise = SparseTensor(feats=torch.randn(coords.shape[0], fm.in_channels).to(pipe.device), coords=coords)
    ts = time.time()
    torch.cuda.reset_peak_memory_stats()
    if pipe.low_vram:
        fm.to(pipe.device)
    slat = pipe.shape_slat_sampler.sample(fm, noise, **cond, **{**pipe.shape_slat_sampler_params, **shape_params},
                                          verbose=True, tqdm_desc=f'Sampling shape SLat ({tag}, {res})').samples
    if pipe.low_vram:
        fm.cpu()
    torch.cuda.synchronize()
    print(f'[stage] sample_shape_{tag} {time.time() - ts:.1f}s, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, '
          f'RSS peak {rss_gb():.2f} GB', flush=True)
    std = torch.tensor(pipe.shape_slat_normalization['std'])[None].to(slat.device)
    mean = torch.tensor(pipe.shape_slat_normalization['mean'])[None].to(slat.device)
    del noise
    return slat * std + mean


def shape_cascade(pipe, views, seed, ss_params, shape_params, hr_resolution, max_num_tokens=49152):
    """Pixal3D's {1024,1536}_cascade shape, as its run() does it (quality low): sparse structure 32³ → 512 shape →
    upsampled 4 times → the HR shape (1024; 1536 lowered by 128 while the tokens exceed max_num_tokens) on those
    voxels. → (shape latent, its resolution, the 32³ structure)."""
    cam = _cam(views)
    torch.manual_seed(seed)
    # (11-17) the structure given (SS_COORDS — the default path's first shape and its regeneration): its stage's
    # conditioning is not read (given_structure ignores it) — not computed either (3–7 s a run; it draws no random
    # numbers — the noise is keyed by voxel — and the fusion's proxy is built at the shape stage instead, the same)
    cond = None if os.environ.get('SS_COORDS') else pipe.get_proj_cond_ss([views], **cam)
    coords = pipe.sample_sparse_structure(cond, 32, 1, ss_params)
    KEEP_STATE['coords32'] = coords                    # (install_keep_first)
    del cond
    torch.cuda.empty_cache()
    cond = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_512, [views], coords, **cam)
    lr = pipe.sample_shape_slat(cond, pipe.models['shape_slat_flow_model_512'], coords, shape_params)
    del cond
    torch.cuda.empty_cache()
    dec = pipe.models['shape_slat_decoder']
    if pipe.low_vram:
        dec.to(pipe.device)
        dec.low_vram = True
    hr = dec.upsample(lr, upsample_times=4)
    if pipe.low_vram:
        dec.cpu()
        dec.low_vram = False
    # the token cap (user 10-16: the object's size in tokens limited even at a lower resolution — an owl took 11–14 k
    # tokens and every token-bound step went past 6 GB, the biplane 4 k stayed under): Pixal3D's own loop (the HR
    # resolution lowered by 128 while the tokens exceed the cap) let go below 1024, down to TOKEN_FLOOR (512).
    # TOKEN_CAP default 8000 — the bake / texture peaks grew ~0.24 GB per 1 000 tokens (11.2 k → 6.8 GB, 14.1 k →
    # 7.5 GB), so about 8 k for 6 GB (an estimate from two runs)
    cap = min(int(max_num_tokens), int(os.environ.get('TOKEN_CAP', '8000')))
    floor = int(os.environ.get('TOKEN_FLOOR', '512'))
    # (11-26 user) the second pass at the first pass's HR resolution (KEEP_TRAJ): a structure a few cells smaller
    # passed under the token cap at a finer grid and the whole shape was another (the rocket, 1152 → 1280)
    fixed = KEEP_STATE.get('ref_res')
    res = fixed or hr_resolution
    while True:
        g = res // 16
        q = torch.cat([hr[:, :1], ((hr[:, 1:] + 0.5) / 512 * (g - 1)).round().int()], 1).unique(dim=0)
        if fixed or q.shape[0] < cap or res - 128 < floor:
            break
        res -= 128
    del lr, hr
    torch.cuda.empty_cache()
    print(f'[cascade] structure 32³: {coords.shape[0]} voxels → HR {res}: {q.shape[0]} tokens'
          + (' (the first pass\'s resolution)' if fixed else ''), flush=True)
    KEEP_STATE['grid_hr'], KEEP_STATE['res'] = res // 16, res
    cond = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_1024, [views], q, **cam, grid_resolution_override=res // 16)
    slat = _hr_sample(pipe, cond, q, res, 'cascade', shape_params)
    del cond, q
    torch.cuda.empty_cache()
    return slat, res, coords




def shape_direct(pipe, views, seed, ss_params, shape_params, hr_resolution=1024):
    """Quality high: the sparse structure kept at 64³ (the structure decoder's own grid, not pooled to 32³) and the
    HR shape sampled on it at once — no 512 stage. Above 1024 (10-20 user: the resolution from the token budget, as the
    cascade does it) each structure voxel is split onto the finer latent grid (res / 16: 96 at 1536) and the resolution
    lowered by 128 while the tokens exceed TOKEN_CAP, down to 1024 — where the 64³ structure itself is the token set,
    as before. → (shape latent, its resolution, the 64³ structure)."""
    cam = _cam(views)
    torch.manual_seed(seed)
    cond = None if os.environ.get('SS_COORDS') else pipe.get_proj_cond_ss([views], **cam)   # (11-17, as shape_cascade)
    coords = pipe.sample_sparse_structure(cond, 64, 1, ss_params)
    del cond
    torch.cuda.empty_cache()
    print(f'[direct] sparse structure 64³: {coords.shape[0]} voxels', flush=True)
    cap = int(os.environ.get('TOKEN_CAP', '8000'))
    res, q = max(1024, int(hr_resolution)), coords
    while res > 1024:
        q = split_structure(coords, res // 16)
        if q.shape[0] < cap:
            break
        res -= 128
    if res <= 1024:
        res, q = 1024, coords
    print(f'[direct] HR {res}: {q.shape[0]} tokens', flush=True)
    cond = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_1024, [views], q, **cam, grid_resolution_override=res // 16)
    slat = _hr_sample(pipe, cond, q, res, 'direct', shape_params)
    del cond, q
    torch.cuda.empty_cache()
    return slat, res, coords


def split_structure(coords, g):
    """The 64³ structure's voxels on a finer grid of g cells a side: each voxel → the cells its extent covers (1 or 2 a
    side for g ≤ 128). coords [N, 4] (batch, x, y, z) → [M, 4], unique."""
    i = coords[:, 1:].long()
    lo, hi = (i * g) // 64, ((i + 1) * g) // 64                      # [lo, hi) per axis, hi − lo ≥ 1
    span = int((hi - lo).max())
    out = []
    for dx in range(span):
        for dy in range(span):
            for dz in range(span):
                d = torch.tensor([dx, dy, dz], device=i.device)
                c = lo + d
                ok = (c < hi).all(1)
                out.append(torch.cat([coords[ok, :1].long(), c[ok]], 1))
    return torch.cat(out).unique(dim=0).int()


def texture(pipe, views, shape_slat, res, tex_params, seed):
    """Pixal3D's texture stage on a shape latent (the 1024 texture flow, conditioned at res/16) and the decode with
    its colour / metallic / roughness volume → MeshWithVoxel."""
    torch.manual_seed(seed)
    cond = pipe.get_proj_cond_shape(pipe.image_cond_model_tex_1024, [views], shape_slat.coords, **_cam(views),
                                    grid_resolution_override=res // 16)
    tex = pipe.sample_tex_slat(cond, pipe.models['tex_slat_flow_model_1024'], shape_slat, tex_params)
    del cond
    torch.cuda.empty_cache()
    m = pipe.decode_latent(shape_slat, tex, res)[0]
    return m


def texture_on_mesh(pipe, views, mesh_path, tex_params, seed):
    """(11-18 user) The texture stage on the finished shape itself: the mesh (the generator's frame) encoded by
    TRELLIS.2's shape encoder (MIT, microsoft/TRELLIS.2-4B — the encoder of the shape VAE Pixal3D decodes with; as its
    Trellis2TexturingPipeline.encode_shape_slat) at TEX_RES (1024, the texture flow's own resolution — 11-18: 1280
    drew the car's straight edges and broad panels worse), lowered by 128 while the tokens exceed TEX_TOKEN_CAP
    (12 000: 11.7 k peaked at 5.8 GB, 16.8 k ran out of 8 GB in the decoders), then Pixal3D's texture flow on that
    latent and the decode → (MeshWithVoxel, resolution)."""
    import numpy as np
    import trimesh
    from pixal3d.modules.sparse import SparseTensor
    t = time.time()
    m = trimesh.load(mesh_path, process=False, force='mesh')
    V = torch.from_numpy(np.clip(np.asarray(m.vertices, np.float32), -0.4999, 0.4999))   # (o_voxel's box: the unit cube)
    F = torch.from_numpy(np.asarray(m.faces, np.int64))
    res = int(os.environ.get('TEX_RES', '1024'))
    cap, floor = int(os.environ.get('TEX_TOKEN_CAP', '12000')), 512
    enc = fast_load(os.path.join(WEIGHTS, 'ckpts/shape_enc_next_dc_f16c32_fp16'), 'cpu').to(pipe.device).eval()   # (4.2 → 0.2 s, same weights)
    while True:
        vi, dv, it = o_voxel.convert.mesh_to_flexible_dual_grid(V, F, grid_size=res, aabb=[[-0.5] * 3, [0.5] * 3], face_weight=1.0,
                                                                boundary_weight=0.2, regularization_weight=1e-2)
        verts = SparseTensor(feats=dv * res - vi, coords=torch.cat([torch.zeros_like(vi[:, :1]), vi], -1)).to(pipe.device)
        with torch.no_grad():
            slat = enc(verts, verts.replace(it).to(pipe.device))
        del verts
        n = slat.coords.shape[0]
        if n <= cap or res - 128 < floor:
            break
        print(f'[texture] encoded at {res}: {n} tokens over {cap} — {res - 128}', flush=True)
        res -= 128
    enc.cpu()
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    print(f'[texture] the finished shape ({len(F):,} faces) encoded at {res}: {n} tokens ({time.time() - t:.1f} s)', flush=True)
    torch.manual_seed(seed)
    cond = pipe.get_proj_cond_shape(pipe.image_cond_model_tex_1024, [views], slat.coords, **_cam(views),
                                    grid_resolution_override=res // 16)
    flow = pipe.models['tex_slat_flow_model_1024']
    tex = pipe.sample_tex_slat(cond, flow, slat, tex_params)
    del cond
    flow.cpu()                                                            # (its 2.6 GB off the card before the decoders)
    gc.collect()
    torch.cuda.empty_cache()
    return pipe.decode_latent(slat, tex, res)[0], res


PICK_LOG = {}


def install_seed_pick(pipe, seed):
    """SEED_PICK=<n> (default 5; 10-21 it was set to 1 with the 1:3 turn-down change, put back 10-22 — the settings tab's 시드 후보 수 sets it per job): before the sparse structure, n candidate seeds (seed, seed+1, …) sampled quickly at
    SEED_PICK_STEPS (default 12) steps — the conditioning shared, the flow model kept on the GPU — one chosen, and
    the structure then sampled from the chosen seed at the full steps (the shape and texture stages follow from it).
    From 12 steps on a seed's structure is already its own (a shuttle's at 12 vs 50 steps IoU 0.987–0.995, another
    seed's 0.88; a biplane's 0.95 vs 0.68; at 4 steps 0.48 vs 0.46 — not yet), so a seed judged at 12 is the seed
    at 50. Chosen (2026-10-05, five shuttle seeds at 50 steps judged by eye — the two flawed ones, stray lines under
    the rear, were the most like the majority and held more cells no other seed had): the fewest cells only that
    seed fills, and the least like the majority structure — the two ranks summed. SEED_PICK=1: off."""
    n = int(os.environ.get('SEED_PICK', '5'))
    if n <= 1 or os.environ.get('SS_COORDS'):
        return
    st = int(os.environ.get('SEED_PICK_STEPS', '12'))
    orig = pipe.sample_sparse_structure

    def picked(cond, resolution, num_samples=1, sampler_params={}):
        seeds = [seed + i for i in range(n)]
        t = time.time()
        low = pipe.low_vram
        fm, dec = pipe.models['sparse_structure_flow_model'], pipe.models['sparse_structure_decoder']
        pipe.low_vram = False                          # no move to and from the GPU between the candidates
        fm.to(pipe.device)
        dec.to(pipe.device)
        grids = []
        try:
            for sd in seeds:
                torch.manual_seed(sd)
                c = orig(cond, resolution, 1, {**sampler_params, 'steps': st}).long()
                g = torch.zeros(resolution, resolution, resolution, dtype=torch.bool, device=c.device)
                g[c[:, 1], c[:, 2], c[:, 3]] = True
                grids.append(g)
        finally:
            pipe.low_vram = low
            if low:
                fm.cpu()
                dec.cpu()
        G_ = torch.stack(grids)
        cnt = G_.sum(0)
        maj = cnt * 2 > n
        alone = [int((g & (cnt == 1)).sum()) for g in G_]
        iou = [round(float((g & maj).sum() / (g | maj).sum().clamp(min=1)), 4) for g in G_]
        rank = lambda v: {i: r for r, i in enumerate(sorted(range(n), key=lambda k: v[k]))}
        ra, ri = rank(alone), rank(iou)
        # (10-27: SEED_SCORE=struct — the structure stage's structures kept, weighed twice — taken out: it chose the seed
        # as the pick does, a second judge of the same thing)
        best = min(range(n), key=lambda i: (ra[i] + ri[i], alone[i]))
        pick = seeds[best]
        PICK_LOG.update(seeds=seeds, steps=st, cells=[int(g.sum()) for g in G_], alone=alone, iou_to_majority=iou,
                        majority=int(maj.sum()), chosen=pick, seconds=round(time.time() - t, 1))
        print(f'[seed_pick] {n} seeds at {st} steps: cells {PICK_LOG["cells"]}, alone {alone}, IoU to majority {iou} '
              f'→ seed {pick} ({PICK_LOG["seconds"]} s)', flush=True)
        torch.manual_seed(pick)
        return orig(cond, resolution, num_samples, sampler_params)

    pipe.sample_sparse_structure = picked


def install_ss_init(pipe, fusion):
    """SS_ONLY=<npz> (11-11, make_asset --vote-first, the default path): the sparse structure sampled as always, then
    written there — its 32³ cells and the structure decoder's own 64³ occupancy (before max-pooling: the finest the
    skeleton stage has, the surface the integration fits the evidence to) — and the run stopped before the shape. The
    shape is then generated once on the voted skeleton (SS_COORDS). (Tried 11-11 and not kept: the skeleton sampled
    from a given grid — the views' hull, the hull carved by the depth witnesses, the skeleton cut to the outlines —
    through TRELLIS's structure encoder: none was better than the generator's own skeleton.)"""
    out = os.environ.get('SS_ONLY')
    if not out:
        return
    import numpy as np
    orig = pipe.sample_sparse_structure
    state = {}

    def skeleton_only(cond, resolution, num_samples=1, sampler_params={}):
        dec = pipe.models['sparse_structure_decoder']
        dfw = dec.forward
        dec.forward = lambda *a_, **k_: state.__setitem__('dec64', dfw(*a_, **k_)) or state['dec64']
        try:
            c = orig(cond, resolution, num_samples, sampler_params)
        finally:
            dec.forward = dfw
        np.savez_compressed(os.path.normpath(os.path.join(CWD, out)), coords=c[:, 1:].cpu().numpy().astype(np.int16),
                            resolution=resolution, dec64=torch.argwhere(state['dec64'][0, 0] > 0).cpu().numpy().astype(np.int16))
        print(f'[skeleton] {len(c)} voxels at {resolution}³, {int((state["dec64"][0, 0] > 0).sum())} at 64³ — written, '
              f'stopped before the shape (SS_ONLY)', flush=True)
        raise SystemExit(0)

    pipe.sample_sparse_structure = skeleton_only


def keyed_normal(coords, C, salt):
    """Standard normal noise [N, C] fixed by each voxel's coordinates (and salt), not by the RNG's state: the same voxel
    draws the same noise whatever else is in the structure (splitmix64 + Box–Muller, numpy uint64 wraps by definition)."""
    import numpy as np
    k = coords.detach().cpu().numpy().astype(np.uint64)
    key = ((k[:, 0] * np.uint64(4096) + k[:, 1]) * np.uint64(4096) + k[:, 2]) * np.uint64(4096) + k[:, 3]
    x = key[:, None] * np.uint64(2 * C) + np.arange(2 * C, dtype=np.uint64)[None] + np.uint64(salt * 0xD1B54A32D192ED03 % 2 ** 64)
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    u = ((x >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0 ** 53
    return np.sqrt(-2 * np.log(u[:, :C])) * np.cos(2 * np.pi * u[:, C:])


def install_keyed_noise(pipe, seed):
    """KEYED_NOISE (default 1; 10-27 user report): the shape latents' starting noise keyed by voxel (keyed_normal), per
    flow model. The second pass (stage 4, SS_COORDS) skips the structure sampling, so with the RNG's noise every voxel
    drew new noise and the whole shape was made anew — holes on the ship's and the car's sides, the biplane's loose
    piece made solid, where the integration changed nothing. Keyed, the voxels both passes share start alike."""
    if os.environ.get('KEYED_NOISE', '1') != '1':
        return
    import zlib
    smp = pipe.shape_slat_sampler
    orig = smp.sample

    def sample(model, noise, *args, **kwargs):
        name = next((k for k, m in pipe.models.items() if m is model), 'shape')
        sd = PICK_LOG.get('chosen', seed)                # (the picked seed when the pick ran: the later runs get it as SEED)
        z = keyed_normal(noise.coords, noise.feats.shape[1], sd * 1000003 + zlib.crc32(name.encode()))
        noise = noise.replace(feats=torch.as_tensor(z, dtype=noise.feats.dtype, device=noise.feats.device))
        return orig(model, noise, *args, **kwargs)

    smp.sample = sample


def install_front_abs():
    """CAM_FRONT_ABS=1 (11-26 user, a test; off by default): every view projected through its own camera, the front's
    included. Pixal3D puts the main view (the front) on its fixed front pose F and every other view relative to it
    (compute_relative_calc_mat: F · inv(C_0) · C_i) — a front drawn from above, given its camera, was still read as
    level, and the shape made in that camera's frame. F is the rig's level front (camera_angle_x and distance the
    rig's), so F · inv(F) · C_i = C_i: each view's own camera, the shape in the world frame every other stage reads."""
    if os.environ.get('CAM_FRONT_ABS', '0') != '1':
        return
    from pixal3d.trainers.flow_matching.mixins import image_conditioned_proj as icp

    def own_cameras(transform_matrix, distance, front_view_transform_matrix):
        F = front_view_transform_matrix.to(transform_matrix.device).float().clone()
        F[1, 3] = -distance.reshape(-1)[0].float()
        B, V = transform_matrix.shape[:2]
        with torch.amp.autocast('cuda', enabled=False):
            Fb = F.unsqueeze(0).expand(B * V, 4, 4)
            calc = torch.bmm(Fb, torch.bmm(torch.linalg.inv(Fb), transform_matrix.float().reshape(B * V, 4, 4)))
        return calc.reshape(B, V, 4, 4)

    icp.compute_relative_calc_mat = own_cameras
    print('[cameras] CAM_FRONT_ABS: every view through its own camera, the front not put on the fixed front pose', flush=True)


# (11-26 user) the second pass local: what shape_cascade tells the hook below — the 32³ structure, the HR grid, the
# first pass's HR resolution
KEEP_STATE = {}


def install_keep_first(pipe):
    """(11-26 user, the 30-run test: the second pass made the whole object anew — the crane's deck, the space plane's
    engines changed far from the 1–3 cells the vote changed; the rocket's HR resolution 1152 → 1280, another grid)
      SAVE_TRAJ=<pt>  (the first pass) each shape flow's state after every Euler step, its voxels, the 32³ structure
                      and the HR resolution → <pt>
      KEEP_TRAJ=<pt>  (the second pass) the HR resolution the first pass's; in each shape flow a voxel the first pass
                      had, farther than KEEP_R (2) cells of 32³ from every cell the vote added or removed, is put back
                      on the first pass's state after every step — it ends as the first pass's latent, and the voxels
                      near the change are generated with it around them
    The noise is keyed by voxel (install_keyed_noise), so a kept voxel starts as it did in the first pass."""
    save, keep = os.environ.get('SAVE_TRAJ'), os.environ.get('KEEP_TRAJ')
    if not save and not keep:
        return
    import numpy as np
    smp = pipe.shape_slat_sampler
    orig = smp.sample
    ref = None
    if keep:
        kp = os.path.normpath(os.path.join(CWD, keep))
        if os.path.exists(kp):
            ref = torch.load(kp, map_location='cpu', weights_only=False)
            KEEP_STATE['ref_res'] = int(ref['res'])
        else:
            print(f'[keep] {kp} missing — the second pass made whole', flush=True)
    r_cells = int(os.environ.get('KEEP_R', '2'))
    rec = {'stages': {}}

    def key(c):
        c = c.long()
        return ((c[:, 0] * 4096 + c[:, 1]) * 4096 + c[:, 2]) * 4096 + c[:, 3]

    def zone():
        """32³ cells within KEEP_R of a cell in one of the two structures only"""
        if 'zone' not in KEEP_STATE:
            a = set(map(tuple, ref['coords32'][:, 1:].tolist()))
            b = set(map(tuple, KEEP_STATE['coords32'][:, 1:].cpu().tolist()))
            z = np.zeros((32, 32, 32), bool)
            for c in a ^ b:
                lo = np.clip(np.array(c) - r_cells, 0, 31)
                hi = np.clip(np.array(c) + r_cells, 0, 31) + 1
                z[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
            KEEP_STATE['zone'] = (z, len(a ^ b))
        return KEEP_STATE['zone']

    def sample(model, noise, *args, **kwargs):
        name = next((k for k, m in pipe.models.items() if m is model), 'shape')
        grid = 32 if name.endswith('_512') else KEEP_STATE.get('grid_hr')
        st = ref['stages'].get(name) if ref is not None else None
        r = None
        if st is not None and grid and 'coords32' in KEEP_STATE:
            z, n_edit = zone()
            cur = key(noise.coords.cpu())
            old = key(st['coords'])
            order = torch.argsort(old)
            pos = torch.searchsorted(old[order], cur).clamp(max=len(old) - 1)
            hit = old[order][pos] == cur
            src = order[pos]
            c32 = (noise.coords[:, 1:].cpu().long() * 32) // grid
            far = ~torch.from_numpy(z[c32[:, 0].numpy(), c32[:, 1].numpy(), c32[:, 2].numpy()])
            known = hit & far
            print(f'[keep] {name}: {int(known.sum())} of {len(cur)} voxels kept on the first pass '
                  f'({n_edit} cells changed, {int((hit & ~far).sum())} of the first pass\'s within {r_cells} cells of them, '
                  f'{int((~hit).sum())} new)', flush=True)
            if known.any():
                dev = noise.feats.device
                rows = torch.nonzero(known).squeeze(1).to(dev)
                traj = st['traj'][:, src[known]]                 # [steps, kept, C]
                once0 = smp.sample_once
                step = [0]

                def once(model_, x_t, t, t_prev, cond=None, **kw):
                    out = once0(model_, x_t, t, t_prev, cond, **kw)
                    i = step[0]
                    step[0] += 1
                    if i < traj.shape[0]:
                        f = out.pred_x_prev.feats.clone()
                        f[rows] = traj[i].to(dev, f.dtype)
                        out.pred_x_prev = out.pred_x_prev.replace(f)
                    return out

                smp.sample_once = once
                try:
                    r = orig(model, noise, *args, **kwargs)
                finally:
                    del smp.sample_once
                if step[0] != traj.shape[0]:
                    print(f'[keep] {name}: {step[0]} steps here, {traj.shape[0]} in the first pass', flush=True)
        if r is None:
            r = orig(model, noise, *args, **kwargs)
        if save and KEEP_STATE.get('coords32') is not None:
            if torch.equal(r.samples.coords, noise.coords):
                rec['stages'][name] = dict(coords=noise.coords.cpu().int(),
                                           traj=torch.stack([x.feats.float().cpu() for x in r.pred_x_t]))
                rec['res'] = KEEP_STATE.get('res')
                rec['coords32'] = KEEP_STATE['coords32'].cpu().int()
                torch.save(rec, os.path.normpath(os.path.join(CWD, save)))
            else:
                print(f'[keep] {name}: the samples\' voxels not the noise\'s — not saved', flush=True)
        return r

    smp.sample = sample


def run_low(pipe, views, seed, ss_params, shape_params):
    """The cascade's first half only: sparse structure 32³ → 512 shape on it, decoded at 512, no texture. Whether the
    views were put together right shows here already (where parts are and whether they are there); the 1024 stage and
    the texture refine that. Faster, for comparing mechanisms."""
    cam = dict(camera_angle_x=views['camera_angle_x'], distance=views['camera_distance'], mesh_scale=views['mesh_scale'])
    torch.manual_seed(seed)
    cond = pipe.get_proj_cond_ss([views], **cam)
    coords = pipe.sample_sparse_structure(cond, 32, 1, ss_params)
    del cond
    torch.cuda.empty_cache()
    cond = pipe.get_proj_cond_shape(pipe.image_cond_model_shape_512, [views], coords, **cam)
    slat = pipe.sample_shape_slat(cond, pipe.models['shape_slat_flow_model_512'], coords, shape_params)
    del cond
    gc.collect()
    torch.cuda.empty_cache()
    meshes, _ = pipe.decode_shape_slat(slat, 512)
    return meshes[0], coords


@torch.no_grad()
def main():
    from image_to_3d import tick
    tick('generate_mv start-up (interpreter, imports)')
    # (no_grad: Pixal3D's decode_shape_slat has no decorator of its own, unlike its other stages — called from here
    # without one, autograd kept every decoder activation: the 1024 decode "ran out of memory" at 7.7 GB where it
    # needs 2.1–2.3 GB, 10-15 measurement)
    out, views_dir = (os.path.normpath(os.path.join(CWD, a)) for a in sys.argv[1:3])
    res = int(os.environ.get('RES', '1024'))
    seed = int(os.environ.get('SEED', '42'))
    patch()
    t0 = time.time()
    Pixal3DMVImageTo3DPipeline.get_proj_cond_shape = get_proj_cond_shape_sparse
    # SS_COORDS=<npz with coords32 / coords64 (x, y, z indices)>: the sparse structure given from outside (v4/structure.py:
    # the views' geometry fused before generation) instead of sampled — the shape and texture stages then work on it
    if os.environ.get('SS_COORDS'):
        import numpy as np
        ssz = np.load(os.path.normpath(os.path.join(CWD, os.environ['SS_COORDS'])))

        def given_structure(self, cond, resolution, num_samples=1, sampler_params={}):
            c = torch.tensor(ssz[f'coords{resolution}'], dtype=torch.int32)
            c = torch.cat([torch.zeros(len(c), 1, dtype=torch.int32), c], 1).to(self.device)
            print(f'[structure] sparse structure given: {len(c)} voxels at {resolution}³', flush=True)
            return c
        Pixal3DMVImageTo3DPipeline.sample_sparse_structure = given_structure
    from pixal3d.trainers.flow_matching.mixins.image_conditioned_proj import DinoV3ProjMultiViewFeatureExtractor
    DinoV3ProjMultiViewFeatureExtractor._project_single_view = project_single_view_lowmem
    pipe = Pixal3DMVImageTo3DPipeline.from_pretrained(WEIGHTS, 'pipeline_mv.json')
    for k in ('ss', 'shape_512', 'shape_1024', 'tex_1024'):
        setattr(pipe, f'image_cond_model_{k}', im.build_image_cond_model(im.IMAGE_COND_CONFIGS[k]))
        m = getattr(pipe, f'image_cond_model_{k}')
        if getattr(m, 'use_naf_upsample', False):
            m._load_naf()
    pipe._device = torch.device('cuda')
    pipe.low_vram = True
    # DEC_CHUNK (0 | 1, default 0): the shape and texture decoders computed in pieces (decoder_chunks.py) — the same
    # formulas, a slightly lower peak, but floating-point order flips a few subdivisions (10-15: 2 393 376 vs 2 393 398
    # faces); not needed once the decode runs without autograd (2.1–2.3 GB)
    if os.environ.get('DEC_CHUNK', '0') == '1':
        from image_to_3d.generation import decoder_chunks
        decoder_chunks.apply()
    install_seed_pick(pipe, seed)
    install_front_abs()                                 # (CAM_FRONT_ABS, a test — off unless set)
    install_keep_first(pipe)                            # (before the keyed noise: it gets the voxel-keyed noise)
    install_keyed_noise(pipe, seed)
    stages = []
    for name in dir(pipe):
        if name.startswith(('sample_', 'decode_', 'get_proj_cond')) and callable(getattr(pipe, name)):
            record(pipe, stages, name)
    # NUM_VIEWS: the first N frames only (the main view first); Pixal3D trains with 2 views by default
    nv = os.environ.get('NUM_VIEWS')
    views = im.load_views(views_dir, int(nv) if nv else None)
    im.check_main_view(views)
    fusion = None
    if os.environ.get('FUSE'):
        frames = json.load(open(os.path.join(views_dir, 'transforms.json')))['frames'][:int(nv) if nv else None]
        fusion = Fusion(os.environ['FUSE'], views_dir, [f['file_path'] for f in frames])
        install_fusion(fusion)
    install_ss_init(pipe, fusion)
    if os.environ.get('SAVE_FEAT'):
        install_feature_capture(os.path.normpath(os.path.join(CWD, os.environ['SAVE_FEAT'])))
    # DIAG=<dir>: every stage's output written there (image_to_3d/generation/diag.py)
    diag_root = os.environ.get('DIAG')
    rot = None
    if diag_root:
        import numpy as np
        from image_to_3d.generation import diag
        diag_root = os.path.normpath(os.path.join(CWD, diag_root))
        rot = np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
        diag.inputs(diag_root, views_dir, views)
        diag.dino(diag_root, pipe, views)
        cond_rows = []

        def wrap(name, after):
            f = getattr(pipe, name)

            def w(*a, **k):
                r = f(*a, **k)
                after(r, a, k)
                return r
            setattr(pipe, name, w)

        def shapes(x):
            if isinstance(x, dict):
                return {k: shapes(v) for k, v in x.items()}
            if hasattr(x, 'feats'):
                return {'sparse_feats': list(x.feats.shape), 'coords': list(x.coords.shape)}
            return list(x.shape) if hasattr(x, 'shape') else str(type(x))

        for name in ('get_proj_cond_ss', 'get_proj_cond_shape'):
            wrap(name, lambda r, a, k, name=name: (cond_rows.append({'stage': name, 'grid_override': k.get('grid_resolution_override'), 'cond': shapes(r['cond'])}), diag.condition(diag_root, cond_rows)))
        wrap('sample_sparse_structure', lambda r, a, k: diag.sparse(diag_root, r, int(2 ** np.ceil(np.log2(int(r[:, 1:].max()) + 1)))))
        wrap('decode_latent', lambda r, a, k: diag.shape(diag_root, r[0], rot))
        wrap('decode_shape_slat', lambda r, a, k: diag.latent(diag_root, a[0], r[1] if isinstance(r, (tuple, list)) and len(r) > 1 else None))
    torch.manual_seed(seed)
    s = im.IMAGE_COND_CONFIGS  # (unchanged official settings below, as run_inference passes them)
    del s
    # STEPS=<n>: the structure and shape samplers' steps — 12, the official value (user, 10-12: on the redrawn biplane
    # sheet with the plane-score fusion, 12 → 25 → 50 made the nose parts overlap and change shape more and more; the
    # 50 of 2026-10-05 was judged on the old sheet, its top view drawn wrong, with the weights since removed). The
    # texture sampler keeps 12. The structure is sampled from noise to shape by Euler steps spent mostly at high noise
    # (rescale_t 5 / 3): at 12 the last step jumps from t ≈ 0.3 to 0, the model's averaged prediction.
    st = int(os.environ.get('STEPS', '12'))
    # GUIDANCE=<g>: the structure and shape samplers' CFG strength, 7.5 (user, 10-12: 3 at 50 steps thickened the
    # struts that rise between the fuselage and the tail — the guidance holds the pictures against the model's prior)
    gs = float(os.environ.get('GUIDANCE', '7.5'))
    ss_p = {'steps': st, 'guidance_strength': gs, 'guidance_rescale': 0.7, 'rescale_t': 5.0}
    shape_p = {'steps': st, 'guidance_strength': gs, 'guidance_rescale': 0.5, 'rescale_t': 3.0}
    tex_p = {'steps': 12, 'guidance_strength': 1.0, 'guidance_rescale': 0.0, 'rescale_t': 3.0}
    kind = os.environ.get('PIPE', 'cascade')
    if kind == 'low':
        mesh, coords = run_low(pipe, views, seed, ss_p, shape_p)
        V_, F_ = mesh.vertices.detach().float().cpu(), mesh.faces.detach().cpu()
        # (coords: its surface voxels at 64³ — what FUSE=coords:<this file> reads)
        c64 = torch.unique(((V_ + 0.5) * 64).long().clamp(0, 63), dim=0).int()
        rec = dict(seconds=round(time.time() - t0), pipeline='low (32³ structure, 512 shape, no texture)', seed=seed,
                   structureVoxels32=int(coords.shape[0]), faces=int(F_.shape[0]), views=views_dir, stages=stages, seed_pick=PICK_LOG,
                   fusion=dict(spec=fusion.spec, occ=fusion.occ_w, anchor=fusion.anchor, stages=fusion.log) if fusion else 'mean')
        if os.environ.get('SAVE_RAW'):
            torch.save({'vertices': V_, 'faces': F_, 'coords': c64, 'grid': 64, 'structure32': coords[:, 1:].cpu()},
                       os.path.normpath(os.path.join(CWD, os.environ['SAVE_RAW'])))
        json.dump(rec, open(f'{out}_generate.json', 'w'), indent=1)
        print(f'[done] low: structure {coords.shape[0]} voxels at 32³, {F_.shape[0]} faces ({rec["seconds"]} s)', flush=True)
        return
    fus = dict(spec=fusion.spec, occ=fusion.occ_w, anchor=fusion.anchor, stages=fusion.log) if fusion else 'mean'
    save = os.path.normpath(os.path.join(CWD, os.environ['SAVE_RAW'])) if os.environ.get('SAVE_RAW') else None
    # TEX_FROM=<raw.pt>: Pixal3D's texture stage only, on the shape latent a shape-only run (TEX=0) saved there — the
    # stages' mesh and structure kept as they are, the colour / metallic / roughness volume added for bake.py
    if os.environ.get('TEX_FROM'):
        from pixal3d.modules.sparse import SparseTensor
        src = os.path.normpath(os.path.join(CWD, os.environ['TEX_FROM']))
        r = torch.load(src, weights_only=False)
        if os.environ.get('TEX_MESH'):
            # (11-18 user) on the finished shape (TEX_MESH, make_asset's final.ply) — texture_on_mesh
            m, g_ = texture_on_mesh(pipe, views, os.path.normpath(os.path.join(CWD, os.environ['TEX_MESH'])), tex_p, seed)
        else:
            slat = SparseTensor(feats=r['shape_slat_feats'].float().to(pipe.device), coords=r['shape_slat_coords'].int().to(pipe.device))
            g_ = int(r['shape_res'])
            m = texture(pipe, views, slat, g_, tex_p, seed)
        r.update(attrs=m.attrs.detach().cpu(), coords=m.coords.detach().cpu(), grid=g_, layout=pipe.pbr_attr_layout,
                 tex_on_mesh=bool(os.environ.get('TEX_MESH')))
        torch.save(r, save or src)
        json.dump(dict(seconds=round(time.time() - t0), pipeline=f'texture on the {g_} shape of {src}', seed=seed, views=views_dir,
                       stages=stages, fusion=fus), open(f'{out}_generate.json', 'w'), indent=1)
        print(f'[done] texture: {m.attrs.shape[0]} colour voxels at {g_} → {save or src} ({round(time.time() - t0)} s)', flush=True)
        return
    # TEX=0: the shape only (stages 1 and 4 — the texture is made once, on the shape kept, by TEX_FROM)
    tex_on = os.environ.get('TEX', '1') == '1'
    if kind == 'direct':
        shape_slat, grid, c = shape_direct(pipe, views, seed, ss_p, shape_p, res)
        s64 = c[:, 1:].int().cpu()
        s32 = torch.unique(s64 // 2, dim=0)
    else:
        shape_slat, grid, c = shape_cascade(pipe, views, seed, ss_p, shape_p, res)
        s64, s32 = None, c[:, 1:].int().cpu()
    mesh = texture(pipe, views, shape_slat, grid, tex_p, seed) if tex_on else pipe.decode_shape_slat(shape_slat, grid)[0][0]
    gen_s = round(time.time() - t0)
    # SAVE_RAW=<file.pt>: the decoded mesh, the structure the stages read (structure32; structure64 for quality high),
    # the shape latent (for TEX_FROM) and, with the texture, the attribute volume bake.py samples
    if save:
        V_, F_ = mesh.vertices.detach().float().cpu(), mesh.faces.detach().cpu()
        raw = {'vertices': V_, 'faces': F_, 'structure32': s32, 'shape_res': grid,
               'shape_slat_feats': shape_slat.feats.detach().float().cpu(), 'shape_slat_coords': shape_slat.coords.detach().int().cpu()}
        if s64 is not None:
            raw['structure64'] = s64
        if tex_on:
            raw.update(attrs=mesh.attrs.detach().cpu(), coords=mesh.coords.detach().cpu(), grid=grid, layout=pipe.pbr_attr_layout)
        else:
            # (coords: the surface voxels at 64³ — what FUSE=coords:<this file> reads)
            raw.update(coords=torch.unique(((V_ + 0.5) * 64).long().clamp(0, 63), dim=0).int(), grid=64)
        torch.save(raw, save)
    if not tex_on:
        json.dump(dict(seconds=round(time.time() - t0), pipeline=kind, shapeResolution=grid, structureVoxels32=int(len(s32)),
                       structureVoxels64=int(len(s64)) if s64 is not None else None, faces=int(mesh.faces.shape[0]), texture=False,
                       seed=seed, views=views_dir, stages=stages, seed_pick=PICK_LOG, fusion=fus), open(f'{out}_generate.json', 'w'), indent=1)
        print(f'[done] shape {kind} {grid}: {int(mesh.faces.shape[0])} faces, structure 32³ {len(s32)} voxels '
              f'({round(time.time() - t0)} s)', flush=True)
        return
    raw_faces = int(mesh.faces.shape[0])
    if os.environ.get('POST', '1') == '0':
        json.dump(dict(seconds=round(time.time() - t0), generateSeconds=gen_s, pipeline=kind, shapeResolution=grid, texture=True,
                       seed=seed, rawFaces=raw_faces, views=views_dir, stages=stages, seed_pick=PICK_LOG, fusion=fus),
                  open(f'{out}_generate.json', 'w'), indent=1)
        print(f'[done] raw only ({raw_faces} raw faces, {round(time.time() - t0)} s)', flush=True)
        return
    ts = time.time()
    torch.cuda.reset_peak_memory_stats()
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
        attr_layout=pipe.pbr_attr_layout, grid_size=grid, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=1000000, texture_size=4096, remesh=True, remesh_band=1, remesh_project=0, use_tqdm=True)
    import numpy as np
    glb.apply_transform(np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64))
    stages.append(dict(stage='to_glb', seconds=round(time.time() - ts, 1), peakVRAMGB=round(torch.cuda.max_memory_allocated() / 1e9, 2), peakRSSGB=round(rss_gb(), 2)))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    glb.export(f'{out}.glb', extension_webp=True)
    json.dump(dict(seconds=round(time.time() - t0), generateSeconds=gen_s, pipeline=kind, shapeResolution=grid, seed=seed, rawFaces=raw_faces,
                   views=views_dir, model='Pixal3D multi-view (TencentARC, MIT)', stages=stages, seed_pick=PICK_LOG), open(f'{out}_generate.json', 'w'), indent=1)
    if diag_root:
        diag.final(diag_root, f'{out}.glb')
    print(f'[done] {out}.glb ({raw_faces} raw faces, {round(time.time() - t0)} s)', flush=True)


if __name__ == '__main__':
    main()
