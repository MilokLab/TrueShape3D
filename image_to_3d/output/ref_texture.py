"""A texture from reference pictures on an imported shape (11-23 user: a glb with no colours of its own — one made by
this pipeline and then edited in Blender, or one from elsewhere — came out a plain grey; the reference pictures,
a four-view sheet as for a generation, now give it its colours).

The reference views are prepared as for a generation (panels → prepare_views: the rig's cameras). The imported shape
(final.ply, the generator frame: centred, its longest side 1) has a direction of its own, so it is first matched to
the pictures: of the 24 turns that map axes on axes, the one whose silhouettes overlap the pictures' best (mean IoU
over the views) — a shape this pipeline made and edited in place is matched as it is. The texture flow then runs on
the shape turned that way (the generator poses its cameras about the front view, so the shape goes to the pictures,
not the cameras to the shape); the colour volume it makes is turned back, cell for cell (a turn of axes onto axes),
so the asset keeps the imported direction. For the bake's detail from the pictures (texture_color.project) the
cameras are turned to the shape instead.

usage (make_asset runs it):
  python -m image_to_3d.output.ref_texture fit   <final.ply> <views dir> <out json>
  python -m image_to_3d.output.ref_texture mesh  <final.ply> <fit json> <out ply>          (the shape turned)
  python -m image_to_3d.output.ref_texture raw   <raw.pt>                                    (an empty raw.pt if none)
  python -m image_to_3d.output.ref_texture back  <raw.pt> <fit json>                         (the volume turned back)
  python -m image_to_3d.output.ref_texture views <views dir> <fit json> <out views dir>      (the cameras turned)
"""
import itertools
import json
import os
import shutil
import sys

import numpy as np

S = 256
FILES = ('view00_azim000.png', 'view01_azim090.png', 'view02_azim180.png', 'view03_azim270.png', 'view04_top.png')


def turns():
    """the 24 proper rotations that map axes on axes"""
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            for i in range(3):
                R[i, p[i]] = s[i]
            if np.linalg.det(R) > 0:
                out.append(R)
    return out


def gen_world():
    """W: generator frame → world (rig.gen_to_world: (x, −z, y))"""
    return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def fit(ply, vdir, out):
    import trimesh
    from PIL import Image
    from image_to_3d.repair import zoom_check as ZC
    m = trimesh.load(ply, force='mesh', process=False)
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces)
    meta = json.load(open(os.path.join(vdir, 'transforms.json')))
    fr = {f['file_path']: np.array(f['transform_matrix']) for f in meta['frames']}
    fov = float(meta['camera_angle_x'])
    real = [f for f in json.load(open(os.path.join(vdir, 'views.json')))['real'] if f in fr]
    masks = {f: np.asarray(Image.open(os.path.join(vdir, f)).convert('RGBA').resize((S, S)))[..., 3] > 127 for f in real}
    rows = []
    for R in turns():
        Vr = V @ R.T
        ious = {}
        for f in real:
            tri, _, _ = ZC.render(Vr, F, fr[f], fov, S)
            a, b = tri >= 0, masks[f]
            ious[f] = float((a & b).sum() / max((a | b).sum(), 1))
        rows.append((float(np.mean(list(ious.values()))), R, ious))
    rows.sort(key=lambda r: -r[0])
    best, second = rows[0], rows[1]
    rec = dict(R=best[1].astype(int).tolist(), iou=round(best[0], 4), per_view={k: round(v, 4) for k, v in best[2].items()},
               second_iou=round(second[0], 4), as_imported=bool(np.allclose(best[1], np.eye(3))),
               warning=('the shape matches the pictures poorly (mean IoU under 0.5) — the colours may sit off'
                        if best[0] < 0.5 else None))
    json.dump(rec, open(out, 'w'), indent=1)
    print(f'[ref_texture] the shape turned {rec["R"]} to the pictures: mean IoU {rec["iou"]} (next {rec["second_iou"]})'
          + (f' — {rec["warning"]}' if rec['warning'] else ''), flush=True)


def turned_mesh(ply, fj, out):
    import trimesh
    R = np.array(json.load(open(fj))['R'], float)
    m = trimesh.load(ply, force='mesh', process=False)
    m.vertices = np.asarray(m.vertices, np.float64) @ R.T
    m.export(out)


def empty_raw(raw):
    import torch
    if not os.path.exists(raw):
        torch.save({}, raw)


def volume_back(raw, fj):
    """the colour volume made on the turned shape, turned back onto the imported one (voxel index = (position + 0.5)·g)"""
    import torch
    R = np.array(json.load(open(fj))['R'], float)
    r = torch.load(raw, weights_only=False)
    g = int(r['grid'])
    c = r['coords'].cpu().numpy().astype(np.float64)
    q = c + 0.5 - g / 2                               # centred, in cells
    back = np.rint(q @ R + g / 2 - 0.5)               # R⁻¹ = Rᵀ: (Rᵀ q) as rows is q @ R
    r['coords'] = torch.from_numpy(back.astype(np.int64)).to(r['coords'].dtype)
    r['ref_turn'] = R.astype(int).tolist()
    torch.save(r, raw)


def turned_views(vdir, fj, out):
    """the reference views with their cameras turned to the imported shape (for the bake's detail)"""
    R = np.array(json.load(open(fj))['R'], float)
    W = gen_world()
    Rw = W @ R @ W.T                                  # the turn in the world frame
    if os.path.isdir(out):
        shutil.rmtree(out)
    shutil.copytree(vdir, out)
    p = os.path.join(out, 'transforms.json')
    meta = json.load(open(p))
    T = np.eye(4)
    T[:3, :3] = Rw.T
    for f in meta['frames']:
        f['transform_matrix'] = (T @ np.array(f['transform_matrix'])).tolist()
    json.dump(meta, open(p, 'w'), indent=1)


def main():
    cmd = sys.argv[1]
    if cmd == 'fit':
        fit(*sys.argv[2:5])
    elif cmd == 'mesh':
        turned_mesh(*sys.argv[2:5])
    elif cmd == 'raw':
        empty_raw(sys.argv[2])
    elif cmd == 'back':
        volume_back(*sys.argv[2:4])
    elif cmd == 'views':
        turned_views(*sys.argv[2:5])
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
