"""A finished asset (lod*.glb) drawn the way the stage reviews draw shapes: under the views' fitted cameras (front,
side, rear, plan) and from two oblique angles, textured and grey, next to the input views. (runtime/envs/main/bin/python)

usage: python -m image_to_3d.output.review_render <asset.glb> <views_dir> <out.png> [title]
  views_dir   the cameras the asset was made with (its views_fit / views folder: transforms.json + view pictures)

Why: the old summary.py (removed) framed for vessels (a 3/4 bow view close up, a side close-up) — a glider or a shuttle came out cut
off at the frame edge. The glb holds the textured body and the vertex-coloured line tubes (bake.py); both are drawn.
"""
import json
import os
import sys

import numpy as np
from image_to_3d import raster as dr
import torch
import trimesh
from PIL import Image, ImageDraw
from image_to_3d.paths import label_font

from image_to_3d.camera import cameras as C  # noqa: E402

S = 768


def glb_scale(path, sc):
    """The glb's units per generator unit: lod*.glb are in metres since 10-20 (bake.py, MPU), the earlier ones in the
    generator's unit cube — told apart by the job's final.ply beside it (no final.ply: make_asset.json's mpu)."""
    d = os.path.dirname(os.path.abspath(path))
    ply = os.path.join(d, 'final.ply')
    if os.path.exists(ply):
        e = float(trimesh.load(ply, force='mesh', process=False).extents.max())
        return float(sc.extents.max()) / e if e > 0 else 1.0
    try:
        return float(json.load(open(os.path.join(d, 'make_asset.json'))).get('mpu', 1.0))
    except (OSError, ValueError):
        return 1.0


def load(path):
    """Every mesh of the glb in the generator frame (glTF axes are the generator's (−x, y, −z), in metres since 10-20),
    with its colour source: a texture + UVs, or vertex colours."""
    sc = trimesh.load(path)
    k = 1.0 / glb_scale(path, sc)
    out = []
    for name, g in (sc.geometry.items() if isinstance(sc, trimesh.Scene) else [('mesh', sc)]):
        T = sc.graph.get(name)[0] if isinstance(sc, trimesh.Scene) else np.eye(4)
        V = trimesh.transformations.transform_points(np.asarray(g.vertices), T) * np.array([-1.0, 1.0, -1.0]) * k
        item = dict(V=V.astype(np.float32), F=np.asarray(g.faces, np.int32))
        vis = g.visual
        if isinstance(vis, trimesh.visual.TextureVisuals) and getattr(vis.material, 'baseColorTexture', None) is not None:
            item['uv'] = np.asarray(vis.uv, np.float32)
            item['tex'] = np.asarray(vis.material.baseColorTexture.convert('RGB'), np.float32) / 255
        else:
            try:
                item['col'] = np.asarray(vis.to_color().vertex_colors, np.float32)[:, :3] / 255
            except Exception:
                item['col'] = np.full((len(V), 3), 0.7, np.float32)
        out.append(item)
    return out


class Draw:
    def __init__(self, items):
        self.ctx = dr.RasterizeCudaContext()
        self.items = []
        for it in items:
            P = torch.tensor(it['V'], device='cuda')
            W = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
            m = trimesh.Trimesh(it['V'], it['F'], process=False)
            n = torch.tensor(np.asarray(m.vertex_normals), dtype=torch.float32, device='cuda')
            d = dict(W=W, F=torch.tensor(it['F'], device='cuda'), N=torch.stack([n[:, 0], -n[:, 2], n[:, 1]], 1))
            if 'uv' in it:
                d['uv'] = torch.tensor(it['uv'] * np.array([1, -1], np.float32) + np.array([0, 1], np.float32), device='cuda')
                d['tex'] = torch.tensor(it['tex'], device='cuda')[None].contiguous()
            else:
                d['col'] = torch.tensor(it['col'], device='cuda')
            self.items.append(d)

    def image(self, c2w, fov, grey=False):
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
        f = 1.0 / np.tan(fov / 2)
        view = torch.tensor(-c2w[:3, 2], dtype=torch.float32, device='cuda')
        light = torch.nn.functional.normalize(torch.tensor([0.3, 0.6, 0.8], device='cuda'), dim=0)
        # all meshes in one depth test: concatenated
        Ws, Fs, off = [], [], 0
        for d in self.items:
            Ws.append(d['W'])
            Fs.append(d['F'] + off)
            off += len(d['W'])
        W, F = torch.cat(Ws), torch.cat(Fs).int().contiguous()
        c = W @ w2c[:3, :3].T + w2c[:3, 3]
        w = -c[:, 2]
        clip = torch.stack([f * c[:, 0], f * c[:, 1], (w - 2.0) / 3.0 * w, w], 1)[None].contiguous()
        rast, _ = dr.rasterize(self.ctx, clip, F, (S, S))
        rgb = torch.zeros(S, S, 3, device='cuda')
        tri = rast[0, ..., 3].long() - 1
        base = 0
        for d in self.items:
            nf = len(d['F'])
            sel = (tri >= base) & (tri < base + nf)
            if sel.any():
                r = rast.clone()
                r[0, ..., 3] = torch.where(sel, (tri - base + 1).float(), torch.zeros_like(r[0, ..., 3]))
                nrm, _ = dr.interpolate(d['N'][None].contiguous(), r, d['F'])
                nrm = torch.nn.functional.normalize(nrm[0], dim=-1)
                sh = 0.55 + 0.35 * (nrm @ light).abs() + 0.1 * (nrm @ -view).abs()
                if grey:
                    col = torch.full_like(nrm, 0.78)
                elif 'uv' in d:
                    uv, _ = dr.interpolate(d['uv'][None].contiguous(), r, d['F'])
                    col = dr.texture(d['tex'], uv.contiguous(), filter_mode='linear')[0]
                else:
                    col, _ = dr.interpolate(d['col'][None].contiguous(), r, d['F'])
                    col = col[0]
                rgb = torch.where(sel[..., None], (col * (sh[..., None] if grey else 0.35 + 0.65 * sh[..., None])).clamp(0, 1), rgb)
            base += nf
        a = (rast[0, ..., 3] > 0)[..., None].float()
        bg = torch.tensor([40 / 255, 40 / 255, 44 / 255], device='cuda')
        img = rgb * a + bg * (1 - a)
        return Image.fromarray((img.flip(0).cpu().numpy() * 255).astype(np.uint8))


def main():
    glb, vdir, out = sys.argv[1:4]
    title = sys.argv[4] if len(sys.argv) > 4 else os.path.basename(os.path.dirname(os.path.abspath(glb)))
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    real = json.load(open(os.path.join(vdir, 'views.json'))).get('real') if os.path.exists(os.path.join(vdir, 'views.json')) else None
    frames = [fr for fr in meta['frames'] if real is None or fr['file_path'] in real]
    fov = float(meta.get('camera_angle_x', frames[0].get('camera_angle_x', 0.349)))
    cams = [np.array(fr['transform_matrix']) for fr in frames]
    names = {'view00_azim000.png': '정면', 'view01_azim090.png': '측면', 'view02_azim180.png': '후면',
             'view03_azim270.png': '반대 측면', 'view04_top.png': '평면도'}
    labels = [names.get(fr['file_path'], fr['file_path']) for fr in frames]
    front = np.array(meta['frames'][0]['transform_matrix'])
    cams += [C.camera(front, 35.0, 20.0, 0.0), C.camera(front, 145.0, 25.0, 0.0)]
    labels += ['비스듬히(앞)', '비스듬히(뒤)']
    D = Draw(load(glb))
    T = 300
    inputs = []
    for fr in frames:
        a = Image.open(os.path.join(vdir, fr['file_path'])).convert('RGBA')
        bg = Image.new('RGBA', a.size, (40, 40, 44, 255))
        bg.alpha_composite(a)
        inputs.append(bg.convert('RGB').resize((T, T)))
    rows = [('입력', inputs), ('텍스처', [D.image(c, fov).resize((T, T)) for c in cams]),
            ('회색', [D.image(c, fov, grey=True).resize((T, T)) for c in cams])]
    font = label_font(18)
    sheet = Image.new('RGB', (110 + len(cams) * (T + 6), 40 + len(rows) * (T + 30)), (22, 22, 24))
    dr_ = ImageDraw.Draw(sheet)
    dr_.text((8, 8), title, font=font, fill='white')
    y = 40
    for lab, ims in rows:
        dr_.text((8, y + T // 2), lab, font=font, fill='yellow')
        for k, im in enumerate(ims):
            sheet.paste(im, (110 + k * (T + 6), y + 24))
            if lab == '입력' or k >= len(inputs) or lab == '텍스처':
                dr_.text((110 + k * (T + 6), y + 2), labels[k], font=font, fill='white')
        y += T + 30
    sheet.save(out)
    print(f'[review] {out}')


if __name__ == '__main__':
    main()
