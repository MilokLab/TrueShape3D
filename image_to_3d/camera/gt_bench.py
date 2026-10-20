"""Ground-truth test sheets (runtime/envs/main/bin/python): a known 3D object rendered into turnaround sheets the way the
generator expects them, with everything the pipeline estimates written down as the answer.

usage: gt_bench.py <object.glb> <out_dir> [name] [--axes game | meshy | meshy_x]
  axes  game (default): a lod0.glb (the generator's (−x, y, −z)); meshy: a Meshy copy facing +Z, up +Y (its front
        panel's copy); meshy_x: a Meshy copy whose front faces +X (a side panel's copy) — turned to face +Z

Why: the glider sheets come from an image generator — no true 3D exists for them, so "is the structure right?" could
only be guessed from pictures and outlines. Here the object is known: every stage (cameras, a vision model's points,
the fused structure, the generated shape) can be measured against it.

Out (out_dir):
  sheet_2v.png        front over side (nose left), green key background — like the chroma 2-view sheets
  sheet_2v_oblique.png  the same with the side drawn from yaw +15°, pitch +8° (a sheet whose side view is not square)
  sheet_4v.png        front, side / rear, plan (2 × 2), green background
  gt.json             per sheet: the panels' true cameras (the rig's, or the oblique offset in cameras.camera's terms)
  gt_points.npy       200 000 points on the true surface, generator frame (x across, y up, z along; nose toward the
                      front camera), normalised the way prepare_views frames an object (centred, longest extent 1)
  gt_occ64.npz        its surface voxels at 64³ over the unit cube (the generator's structure grid)
"""
import json
import os
import sys

import numpy as np
import torch
import trimesh
from PIL import Image

from image_to_3d import raster as dr

from image_to_3d.camera import cameras as C  # noqa: E402

S = 1024
GREEN = (2, 248, 5)


def load_object(path, axes='game'):
    """The glb's meshes back in the generator frame (x across, y up, z toward the front camera), colours per vertex."""
    sc = trimesh.load(path, process=False)
    geoms = list(sc.geometry.values()) if isinstance(sc, trimesh.Scene) else [sc]
    Vs, Fs, Cs, off = [], [], [], 0
    for g in geoms:
        if not isinstance(g, trimesh.Trimesh):
            continue
        try:
            col = np.asarray(g.visual.to_color().vertex_colors)[:, :3] / 255.0
        except Exception:
            col = np.full((len(g.vertices), 3), 0.8)
        V = np.asarray(g.vertices, np.float64)
        if axes == 'game':
            V = V * np.array([-1.0, 1.0, -1.0])
        elif axes == 'meshy_x':
            V = np.stack([-V[:, 2], V[:, 1], V[:, 0]], 1)          # +X (its front) → +Z
        Vs.append(V)
        Fs.append(np.asarray(g.faces) + off)
        Cs.append(col)
        off += len(V)
    V, F, Cc = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs)
    lo, hi = V.min(0), V.max(0)
    V = (V - (lo + hi) / 2) / (hi - lo).max() * 0.92        # longest extent 0.92 of the unit cube (as generated)
    return V, F, Cc


class Render:
    def __init__(self, V, F, Cc):
        self.ctx = dr.RasterizeCudaContext()
        P = torch.tensor(V, dtype=torch.float32, device='cuda')
        self.W = torch.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
        self.F = torch.tensor(F, dtype=torch.int32, device='cuda')
        self.C = torch.tensor(Cc, dtype=torch.float32, device='cuda')
        m = trimesh.Trimesh(V, F, process=False)
        n = torch.tensor(np.asarray(m.vertex_normals), dtype=torch.float32, device='cuda')
        self.N = torch.stack([n[:, 0], -n[:, 2], n[:, 1]], 1)

    def image(self, c2w, fov):
        w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device='cuda')
        c = self.W @ w2c[:3, :3].T + w2c[:3, 3]
        f = 1.0 / np.tan(fov / 2)
        w = -c[:, 2]
        clip = torch.stack([f * c[:, 0], f * c[:, 1], (w - 2.0) / 3.0 * w, w], 1)[None].contiguous()
        rast, _ = dr.rasterize(self.ctx, clip, self.F, (S, S))
        col, _ = dr.interpolate(self.C[None].contiguous(), rast, self.F)
        nrm, _ = dr.interpolate(self.N[None].contiguous(), rast, self.F)
        nrm = torch.nn.functional.normalize(nrm, dim=-1)
        view = torch.tensor(-c2w[:3, 2], dtype=torch.float32, device='cuda')
        light = torch.nn.functional.normalize(torch.tensor([0.3, 0.6, 0.8], device='cuda') - 0.0 * view, dim=0)
        sh = 0.55 + 0.35 * (nrm @ light).abs() + 0.1 * (nrm @ -view).abs()
        rgb = (col * sh[..., None]).clamp(0, 1)
        a = (rast[..., 3:4] > 0).float()
        img = torch.cat([rgb, a], -1)[0].flip(0)
        return (img.cpu().numpy() * 255).astype(np.uint8)


def crop(rgba):
    ys, xs = np.nonzero(rgba[..., 3] > 0)
    return Image.fromarray(rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1], 'RGBA')


def sheet(panels, layout, size=(1774, 887)):
    """Panels (RGBA crops) placed on a green sheet: layout 'rows' (one per row) or 'grid' (2 × 2)."""
    Wd, Hd = size
    s = Image.new('RGB', size, GREEN)
    if layout == 'rows':
        cells = [(0, k * Hd // len(panels), Wd, (k + 1) * Hd // len(panels)) for k in range(len(panels))]
    else:
        cells = [((k % 2) * Wd // 2, (k // 2) * Hd // 2, (k % 2 + 1) * Wd // 2, (k // 2 + 1) * Hd // 2) for k in range(len(panels))]
    boxes = []
    for p, (x0, y0, x1, y1) in zip(panels, cells):
        sc = min((x1 - x0) * 0.92 / p.width, (y1 - y0) * 0.86 / p.height)
        q = p.resize((max(1, round(p.width * sc)), max(1, round(p.height * sc))), Image.Resampling.LANCZOS)
        ox, oy = x0 + (x1 - x0 - q.width) // 2, y0 + (y1 - y0 - q.height) // 2
        s.paste(q, (ox, oy), q)
        boxes.append([ox, oy, ox + q.width, oy + q.height])
    return s, boxes


def main():
    src, out = sys.argv[1], sys.argv[2]
    axes = sys.argv[sys.argv.index('--axes') + 1] if '--axes' in sys.argv else 'game'
    os.makedirs(out, exist_ok=True)
    V, F, Cc = load_object(src, axes)
    R = Render(V, F, Cc)
    rig = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rig_4views.json')))
    fov = float(rig['camera_angle_x'])
    cams = {f['file_path']: np.array(f['transform_matrix']) for f in rig['frames']}
    d = float(np.linalg.norm(cams['view00_azim000.png'][:3, 3]))
    cams['view04_top.png'] = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, d], [0, 0, 0, 1]], float)
    front = crop(R.image(cams['view00_azim000.png'], fov))
    side = crop(R.image(cams['view01_azim090.png'], fov))
    rear = crop(R.image(cams['view02_azim180.png'], fov))
    top = crop(R.image(cams['view04_top.png'], fov))
    obl = (15.0, 8.0, 0.0)
    side_ob = crop(R.image(C.camera(cams['view01_azim090.png'], *obl), fov))
    gt = {}
    for name, panels, layout, extra in [('sheet_2v', [front, side], 'rows', {}),
                                        ('sheet_2v_oblique', [front, side_ob], 'rows', {'side_offset_yaw_pitch_roll': obl}),
                                        ('sheet_4v', [front, side, rear, top], 'grid', {})]:
        s, boxes = sheet(panels, layout)
        s.save(os.path.join(out, name + '.png'))
        gt[name] = dict(boxes=boxes, panels=['front', 'side', 'rear', 'top'][:len(panels)], fov=fov, **extra)
    m = trimesh.Trimesh(V, F, process=False)
    pts, _ = trimesh.sample.sample_surface(m, 200000)
    pts = pts.astype(np.float32)
    np.save(os.path.join(out, 'gt_points.npy'), pts)
    idx = np.clip(((pts + 0.5) * 64).astype(int), 0, 63)
    occ = np.zeros((64, 64, 64), bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    np.savez_compressed(os.path.join(out, 'gt_occ64.npz'), occ=occ)
    json.dump(dict(object=os.path.abspath(src), name=sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else os.path.basename(out), axes=axes,
                   sheets=gt, gt_points='gt_points.npy', gt_occ64='gt_occ64.npz', voxels64=int(occ.sum())),
              open(os.path.join(out, 'gt.json'), 'w'), indent=1)
    print(f'[gt] {out}: sheets 2v / 2v oblique / 4v, {len(F):,} faces, 64³ surface voxels {occ.sum():,}', flush=True)


if __name__ == '__main__':
    main()
