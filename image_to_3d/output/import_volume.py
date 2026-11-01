"""An imported glb's own colours as the attribute volume bake.py reads (11-01 user: a glb from elsewhere — another
generator's, or one cleaned in Blender — made into an asset by this pipeline: its shape closed and reduced, its LODs,
its texture baked again on the new surface). CPU only (runtime/envs/main/bin/python).

usage: python -m image_to_3d.output.import_volume <source.glb> <raw.pt> [grid, default 512]

Points sampled over the glb's surface (its scene transforms applied; by area), each its base colour (the base colour
texture through its UV, times the factor; else vertex or face colours; else the factor), metallic and roughness (the
metallic-roughness texture's B and G times their factors; glTF's defaults 1 and 1 when absent); the points taken into
the generator's frame as webui.import_glb takes the mesh — centred on the box, (−x, y, −z), the longest side 1 — and
averaged per voxel of a grid³ over the unit cube. → raw.pt {attrs [n, 6] (base colour 0–1, metallic, roughness,
alpha), coords [n, 3], grid, layout} — the keys bake.py reads (o_voxel's pbr layout).
"""
import io
import sys

import numpy as np

LAYOUT = {'base_color': slice(0, 3), 'metallic': slice(3, 4), 'roughness': slice(4, 5), 'alpha': slice(5, 6)}


def meshes_of(data):
    """The glb's triangle meshes with their scene transforms applied, their visuals kept."""
    import trimesh
    sc = trimesh.load(io.BytesIO(data), file_type='glb', force='scene')
    out = []
    for name in sc.graph.nodes_geometry:
        T, g_name = sc.graph[name]
        g = sc.geometry[g_name]
        if isinstance(g, trimesh.Trimesh) and len(g.faces):
            g = g.copy()
            g.apply_transform(T)
            out.append(g)
    return out


def frame_of(data):
    """(metres per unit = the longest side, the box centre) — webui.import_glb's frame."""
    V = np.concatenate([np.asarray(g.vertices, np.float64) for g in meshes_of(data)])
    c = (V.min(0) + V.max(0)) / 2
    return float(np.ptp(V - c, 0).max()), c


def _texture(img, uv):
    """An image's RGBA (0–1) at UVs (glTF: v down from the top), nearest texel, wrapped."""
    a = np.asarray(img.convert('RGBA'), np.float32) / 255
    h, w = a.shape[:2]
    x = np.mod(np.floor(uv[:, 0] * w), w).astype(int)
    y = np.mod(np.floor((1 - uv[:, 1]) * h), h).astype(int)
    return a[y, x]


def attributes(g, fi, bary):
    """Per sampled point (its face fi, barycentric bary): RGB 0–1, metallic, roughness."""
    n = len(fi)
    vis = g.visual
    rgb = np.full((n, 3), 0.8, np.float32)
    met, rough = np.zeros(n, np.float32), np.full(n, 1.0, np.float32)
    mat = getattr(vis, 'material', None)
    if getattr(vis, 'kind', None) == 'texture' and mat is not None:
        uv = getattr(vis, 'uv', None)
        uvp = (np.asarray(uv)[g.faces[fi]] * bary[..., None]).sum(1) if uv is not None and len(uv) == len(g.vertices) else None
        fac = np.asarray(getattr(mat, 'baseColorFactor', None) if getattr(mat, 'baseColorFactor', None) is not None
                         else [255, 255, 255, 255], np.float32)
        fac = fac / 255 if fac.max() > 1 else fac
        img = getattr(mat, 'baseColorTexture', None)
        rgb = np.tile(fac[:3], (n, 1))
        if img is not None and uvp is not None:
            rgb = _texture(img, uvp)[:, :3] * fac[:3]
        elif img is None and hasattr(mat, 'main_color'):
            rgb = np.tile(np.asarray(mat.main_color[:3], np.float32) / 255, (n, 1))
        mf = getattr(mat, 'metallicFactor', None)
        rf = getattr(mat, 'roughnessFactor', None)
        met[:] = 1.0 if mf is None else mf
        rough[:] = 1.0 if rf is None else rf
        mr = getattr(mat, 'metallicRoughnessTexture', None)
        if mr is not None and uvp is not None:
            t = _texture(mr, uvp)
            rough, met = t[:, 1] * rough, t[:, 2] * met
    elif getattr(vis, 'kind', None) in ('vertex', 'face'):
        if vis.kind == 'face':
            rgb = np.asarray(vis.face_colors, np.float32)[fi, :3] / 255
        else:
            rgb = (np.asarray(vis.vertex_colors, np.float32)[g.faces[fi], :3] / 255 * bary[..., None]).sum(1)
        met[:], rough[:] = 0.0, 0.7
    return rgb, met, rough


def volume(data, grid=512, samples=4_000_000, seed=0):
    """The glb → the attribute volume (the dict raw.pt keeps; torch tensors)."""
    import torch
    import trimesh
    ms = meshes_of(data)
    mpu, c = frame_of(data)
    area = np.array([g.area for g in ms])
    P, A = [], []
    for g, a in zip(ms, area):
        k = max(1000, int(samples * a / max(area.sum(), 1e-12)))
        pts, fi = trimesh.sample.sample_surface(g, k, seed=seed)
        bary = trimesh.triangles.points_to_barycentric(g.triangles[fi], pts)
        rgb, met, rough = attributes(g, fi, np.clip(bary, 0, 1))
        p = (pts - c) / mpu
        P.append(np.stack([-p[:, 0], p[:, 1], -p[:, 2]], 1))     # (the generator's frame: webui.import_glb)
        A.append(np.concatenate([rgb, met[:, None], rough[:, None], np.ones((len(pts), 1), np.float32)], 1))
    P, A = np.concatenate(P), np.concatenate(A).astype(np.float32)
    idx = np.clip(np.floor((P + 0.5) * grid).astype(np.int64), 0, grid - 1)
    key = (idx[:, 0] * grid + idx[:, 1]) * grid + idx[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    s = np.zeros((len(uk), A.shape[1]), np.float64)
    np.add.at(s, inv, A)
    cnt = np.bincount(inv, minlength=len(uk))
    coords = np.stack([uk // (grid * grid), (uk // grid) % grid, uk % grid], 1).astype(np.int32)
    return dict(attrs=torch.tensor((s / cnt[:, None]).astype(np.float32)), coords=torch.tensor(coords), grid=int(grid),
                layout=dict(LAYOUT), imported=dict(mpu=mpu, centre=c.tolist(), samples=int(len(P))))


def main():
    import torch
    src, out = sys.argv[1], sys.argv[2]
    grid = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    r = volume(open(src, 'rb').read(), grid)
    torch.save(r, out)
    print(f'[import_volume] {r["imported"]["samples"]:,} points → {len(r["coords"]):,} voxels of {grid}³ → {out}', flush=True)


if __name__ == '__main__':
    main()
