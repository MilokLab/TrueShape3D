"""Stage-by-stage outputs of a v3 run, to look at where detail is kept or lost (DIAG=<dir> for image_to_3d/generation/generate_mv.py).

  00_original/      the sheet as given
  01_views/         the sheet with the panels that were cut (boxes and names)
  02_crops/         each panel as cut from the sheet, at its own pixel size (name_raw_WxH.png)
  03_encoder_input/ what the image encoder actually receives: every view at 512² and 1024², alpha-premultiplied
  04_dino/          DINOv3 patch features of each encoder input, first 3 principal components as RGB (512 → 32², 1024 → 64²)
  05_condition/     shapes of the global and projected conditions per stage, grid resolutions, number of views
  06_sparse/        the sparse structure (occupied voxels) seen from the front, the side and the top
  07_shape/         the decoded shape mesh alone (no texture), as generated
  09_postprocess/   the final GLB (cleaned, remeshed, decimated to 1M faces, texture baked)
  10_texture/       the final GLB's texture maps
(08, the raw mesh with its colours before post-processing, is 07 plus 10's colours — not written separately; the render
 script puts grey close-ups of 07 and 09 next to each other.)
"""
import json
import os
import shutil

import numpy as np
import torch
from PIL import Image, ImageDraw


def d(root, sub):
    p = os.path.join(root, sub)
    os.makedirs(p, exist_ok=True)
    return p


def inputs(root, views_dir, views):
    """00–03: the sheet, the panels, the raw crops, the encoder inputs."""
    info = json.load(open(os.path.join(views_dir, 'views.json')))
    sheet = Image.open(info['sheet']).convert('RGB')
    shutil.copy(info['sheet'], os.path.join(d(root, '00_original'), 'sheet' + os.path.splitext(info['sheet'])[1]))
    marked = sheet.copy()
    g = ImageDraw.Draw(marked)
    names = {'front': 'Front → 0°', 'right': 'Right → 90°', 'rear': 'Rear → 180°', 'left': 'Left → 270°'}
    for k, v in info['views'].items():
        x0, y0, x1, y1 = map(int, v['panel'].split(',')[:4])
        if v.get('source', info['sheet']) == info['sheet']:
            g.rectangle((x0, y0, x1, y1), outline=(255, 40, 40), width=3)
            g.text((x0 + 4, y0 + 4), names.get(k, k), fill=(255, 40, 40))
        # (one picture per view: the crop from that view's own picture)
        crop = (sheet if v.get('source', info['sheet']) == info['sheet'] else Image.open(v['source']).convert('RGB')).crop((x0, y0, x1, y1))
        crop.save(os.path.join(d(root, '02_crops'), f'{k}_raw_{crop.width}x{crop.height}.png'))
    marked.save(os.path.join(d(root, '01_views'), 'detected_views.png'))
    names_v = views['view_names']
    for size, t in views['images'].items():
        for i, n in enumerate(names_v):
            a = (t[0, i].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
            Image.fromarray(a).save(os.path.join(d(root, '03_encoder_input'), f'{n}_{size}.png'))


@torch.no_grad()
def dino(root, pipe, views):
    """04: PCA of the patch features the extractors see (the shared DINOv3)."""
    ext = pipe.image_cond_model_shape_1024
    ext.model.to('cuda')
    out = d(root, '04_dino')
    for size, t in views['images'].items():
        imgs = ext.transform(t[0].to('cuda'))
        feats = ext.extract_features(imgs)                       # [V, 1 + reg + P², C]
        reg = getattr(ext.model.config, 'num_register_tokens', 4)
        p = feats[:, 1 + reg:].float()
        side = int(round(p.shape[1] ** 0.5))
        # principal components of the object's patches only (with the background in, the first components just
        # separate object from background); background patches drawn black
        fg = torch.nn.functional.adaptive_avg_pool2d(t[0].to('cuda').sum(1, keepdim=True), side).reshape(-1) > 0.05
        flat = p.reshape(-1, p.shape[-1])
        sel = flat[fg]
        mu = sel.mean(0, keepdim=True)
        _, _, v = torch.pca_lowrank(sel - mu, q=3)
        proj = (flat - mu) @ v[:, :3]
        lo, hi = proj[fg].amin(0), proj[fg].amax(0)
        proj = ((proj - lo) / (hi - lo + 1e-6)).clamp(0, 1) * fg[:, None]
        proj = proj.reshape(p.shape[0], side, side, 3).cpu().numpy()
        for i, n in enumerate(views['view_names']):
            Image.fromarray((proj[i] * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.NEAREST).save(
                os.path.join(out, f'{n}_{size}_feature_{side}x{side}.png'))
    ext.model.to('cpu')
    torch.cuda.empty_cache()


def condition(root, rows):
    json.dump(rows, open(os.path.join(d(root, '05_condition'), 'cond_info.json'), 'w'), indent=1)


def sparse(root, coords, res):
    """06: occupied voxels (orthographic occupancy seen along each axis) and their count."""
    c = coords[:, 1:].cpu().numpy()
    out = d(root, '06_sparse')
    np.save(os.path.join(out, 'coords.npy'), c)
    # the generator's voxel axes: x across (beam), y up, z along (length) — o_voxel's GLB export turns them to
    # (x, z, −y) and generate_mv.py's rotation then to (−x, y, −z)
    for name, (h, v, up) in {'front': (0, 1, True), 'side': (2, 1, True), 'top': (2, 0, False)}.items():
        img = np.zeros((res, res), np.uint8)
        img[c[:, v], c[:, h]] = 255
        Image.fromarray(img[::-1] if up else img).resize((512, 512), Image.Resampling.NEAREST).save(os.path.join(out, f'{name}_{res}.png'))
    json.dump({'voxels': int(len(c)), 'resolution': res}, open(os.path.join(out, 'sparse_info.json'), 'w'))


def shape(root, mesh, rot):
    """07: the decoded shape mesh alone (grey), in the final GLB's axes."""
    import trimesh
    v = mesh.vertices.detach().float().cpu().numpy()
    f = mesh.faces.detach().cpu().numpy()
    v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)           # as o_voxel's GLB export does, then the same rotation
    m = trimesh.Trimesh(v, f, process=False)
    m.apply_transform(rot)
    m.export(os.path.join(d(root, '07_shape'), f'shape_only_{len(f)}faces.glb'))


def final(root, glb_path):
    """09–10: the final GLB and its texture maps."""
    import trimesh
    shutil.copy(glb_path, os.path.join(d(root, '09_postprocess'), 'processed_mesh.glb'))
    out = d(root, '10_texture')
    scene = trimesh.load(glb_path)
    for g in (scene.geometry.values() if hasattr(scene, 'geometry') else [scene]):
        mat = getattr(g.visual, 'material', None)
        for key in ('baseColorTexture', 'metallicRoughnessTexture', 'normalTexture', 'emissiveTexture'):
            t = getattr(mat, key, None)
            if t is not None:
                t.save(os.path.join(out, f'{key}.png'))
        break


def _proj(c, res, h, v, up, colours=None, depth_axis=None, towards=1):
    """Orthographic projection of voxel indices; with colours, the voxel nearest the viewer along depth_axis wins."""
    img = np.zeros((res, res, 3), np.uint8)
    if colours is None:
        img[c[:, v], c[:, h]] = 255
    else:
        order = np.argsort(c[:, depth_axis] * towards)            # far first, near last (near overwrites)
        img[c[order, v], c[order, h]] = colours[order]
    return img[::-1] if up else img


def latent(root, slat, subs):
    """05b / 05c: the structured latent the shape decoder receives (active cells + their features) and the cells the
    decoder keeps at each of its resolutions — where parts that should stay apart become one."""
    out = d(root, '05b_latent')
    c = slat.coords[:, 1:].cpu().numpy()
    f = slat.feats.float().cpu()
    res = int(2 ** np.ceil(np.log2(int(c.max()) + 1)))
    x = f - f.mean(0, keepdim=True)
    _, _, v = torch.pca_lowrank(x, q=3)
    p = x @ v[:, :3]
    p = ((p - p.amin(0)) / (p.amax(0) - p.amin(0) + 1e-6)).numpy()
    col = (p * 255).astype(np.uint8)
    np.save(os.path.join(out, 'coords.npy'), c)
    for name, (h, vv, up, dep, tw) in {'front': (0, 1, True, 2, -1), 'side': (2, 1, True, 0, 1), 'top': (2, 0, False, 1, 1)}.items():
        Image.fromarray(_proj(c, res, h, vv, up)).resize((512, 512), Image.Resampling.NEAREST).save(os.path.join(out, f'{name}_{res}.png'))
        Image.fromarray(_proj(c, res, h, vv, up, col, dep, tw)).resize((512, 512), Image.Resampling.NEAREST).save(os.path.join(out, f'{name}_{res}_features.png'))
    json.dump({'tokens': int(len(c)), 'resolution': res, 'channels': int(f.shape[1])}, open(os.path.join(out, 'latent_info.json'), 'w'))
    out2 = d(root, '05c_decoder_levels')
    levels = []
    for i, s in enumerate(subs or []):
        cc = s.coords[:, 1:].cpu().numpy()
        r = int(2 ** np.ceil(np.log2(int(cc.max()) + 1)))
        levels.append({'level': i, 'resolution': r, 'cells': int(len(cc))})
        for name, (h, vv, up) in {'side': (2, 1, True), 'front': (0, 1, True)}.items():
            Image.fromarray(_proj(cc, r, h, vv, up)).resize((1024, 1024), Image.Resampling.NEAREST).save(os.path.join(out2, f'level{i}_{name}_{r}.png'))
    json.dump(levels, open(os.path.join(out2, 'levels.json'), 'w'), indent=1)
