"""Texture a finished mesh from the generator's own attribute volume (run with runtime/envs/main/bin/python).

usage: python -m image_to_3d.output.bake <raw.pt> <mesh.ply> <out.glb> [texture size, default 2048] [rails.ply]

The colour / metallic / roughness volume the generator decoded (raw.pt) is sampled on the mesh Blender corrected:
o_voxel's to_glb without remesh and without further simplification — UV layout, bake, inpaint only. The texture is
therefore made last, on the final shape, and nothing done in Blender breaks it. Output in the game's axes.

Generic (10-15 user: the bake is for any object): the material is to_glb's own — the base colour and the generator's
metallic / roughness predictions as their textures (one glTF material); no class rules (the vessel-era windows recess
and glass / paint classes by colour are gone). With VIEWS_DIR the base colour comes from the drawn views: TEX_MODE=project
(the default again since 11-02, texture_color.py: registered + blended — each texel from its point on the dense master;
on the wrecking ball, a stone and two cranes, with the shape, cameras and LOD correspondence fixed, only it kept the
sheet's look: parts (texture_parts.py, one colour per region of the 3D shape) painted the ball one flat grey, regions
(texture_regions.py) in camouflage patches), parts or regions. AO_MAP=1 (default since 11-01): ambient
occlusion in the metallic-roughness texture's R channel, also the occlusion texture. rails.ply (blender_fix.py's tubes, --rails) is added as polished steel, the thin-line tubes as they are.
"""
import io
import os
import sys
import time

import numpy as np
import torch
import trimesh
import o_voxel
from flex_gemm.ops.grid_sample import grid_sample_3d
from PIL import Image

ROT = np.array([[-1, 0, 0, 0], [0, 0, -1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def sample(attrs, coords, g, pos):
    """The attribute volume at positions (unit cube, o_voxel's frame), trilinear — as to_glb samples it."""
    return grid_sample_3d(attrs, torch.cat([torch.zeros_like(coords[:, :1]), coords], -1),
                          shape=torch.Size([1, attrs.shape[1], g, g, g]),
                          grid=((pos + 0.5) * g).reshape(1, -1, 3), mode='trilinear').reshape(-1, attrs.shape[1])


def dilate(coords, attrs, g, rounds=2):
    """The sparse attribute volume grown by `rounds` voxels into the empty ones around it (each new voxel = the mean of
    its occupied face neighbours; occupied voxels keep their values). The volume is only a thin band around the
    generated surface; a surface rebuilt a little off it (solidify.py's offset of 0.75 voxel) samples empty voxels —
    black, striped along the grid — unless the band is widened."""
    for _ in range(rounds):
        key = lambda c: (c[:, 0].long() * g + c[:, 1].long()) * g + c[:, 2].long()
        have = key(coords)
        shifts = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], device=coords.device, dtype=coords.dtype)
        cand = (coords[None] + shifts[:, None]).reshape(-1, 3)
        vals = attrs[None].expand(6, -1, -1).reshape(-1, attrs.shape[1])
        ok = ((cand >= 0) & (cand < g)).all(1)
        cand, vals = cand[ok], vals[ok]
        ck = key(cand)
        new = ~torch.isin(ck, have)
        cand, vals, ck = cand[new], vals[new], ck[new]
        uk, inv = torch.unique(ck, return_inverse=True)
        s = torch.zeros(len(uk), attrs.shape[1], device=attrs.device).index_add_(0, inv, vals.float())
        n = torch.zeros(len(uk), device=attrs.device).index_add_(0, inv, torch.ones(len(inv), device=attrs.device))
        first = torch.zeros(len(uk), dtype=torch.long, device=attrs.device).scatter_(0, inv, torch.arange(len(inv), device=attrs.device))
        coords = torch.cat([coords, cand[first]])
        attrs = torch.cat([attrs, (s / n[:, None]).to(attrs.dtype)])
    return coords, attrs


def follow(coords, attrs, g, shape_path):
    """The colour volume carried along stage 6's moves (stage6_shape.py's `source`: each vertex's place before them):
    a moved vertex's voxel takes the colour at its source, ahead of what the volume held there. Without it a moved part
    (10-18: a pair pulled ~10 voxels) reads the empty voxels around its new place — black. The lines step's seated.npz
    (lines.py seat_floating) holds the same two fields."""
    if shape_path.endswith('.npz'):
        z = np.load(shape_path)
        s = {'vertices': torch.from_numpy(z['vertices']), 'source': torch.from_numpy(z['source'])}
    else:
        s = torch.load(shape_path, weights_only=False)
    if 'source' not in s:
        return coords, attrs, 0
    Vs, Ss = s['vertices'].float(), s['source'].float()
    mv = (Vs - Ss).norm(dim=1) > 0.5 / g
    if not mv.any():
        return coords, attrs, 0
    src, dst = Ss[mv].cuda(), Vs[mv].cuda()
    ones = torch.ones(len(coords), 1, device='cuda', dtype=attrs.dtype)
    seen = sample(ones, coords, g, src)[:, 0] > 1e-3                 # a source the volume holds (a new plate's does not)
    av = sample(attrs, coords, g, src[seen])
    ci = torch.clamp(torch.floor((dst[seen] + 0.5) * g), 0, g - 1).to(coords.dtype)
    allc, alla = torch.cat([ci, coords]), torch.cat([av.to(attrs.dtype), attrs])
    key = (allc[:, 0].long() * g + allc[:, 1].long()) * g + allc[:, 2].long()
    uk, inv = torch.unique(key, return_inverse=True)
    first = torch.full((len(uk),), len(key), dtype=torch.long, device=key.device).scatter_reduce_(
        0, inv, torch.arange(len(key), device=key.device), 'amin')     # the moved colour first
    return allc[first], alla[first], int(len(ci))


def seat_normal_source(HV, HF, path):
    """The normal map's dense surface with the lines step's moved pieces (seated.npz) moved alike: a piece of it (never
    the body) most of whose vertices lie on a moved piece's old place goes by that piece's translation. Left behind, the
    moved part would read its normals off whatever lies nearest its new place (11-04: a mirror beside the cab)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    z = np.load(path)
    src, t = z['source'].astype(np.float64), (z['vertices'] - z['source']).astype(np.float64)
    e = np.concatenate([HF[:, [0, 1]], HF[:, [1, 2]]])
    k, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(HV), len(HV))), directed=False)
    body = int(np.argmax(np.bincount(lab)))
    d, j = cKDTree(src).query(HV, distance_upper_bound=4.0 / 1024)
    near = np.isfinite(d) & (lab != body)
    HV, moved = HV.copy(), 0
    for c in np.unique(lab[near]):
        cv = lab == c
        if near[cv].mean() >= 0.5:
            HV[cv] += np.median(t[j[cv & near]], axis=0)
            moved += 1
    return HV, moved


def no_black(coords, attrs, g, V, F):
    """The last guard: the mesh's surface sampled about twice per voxel face; where it reads only empty voxels (a
    change no stage tracked), the nearest held voxel's colour is put there — never the zeros to_glb would read (black)."""
    from scipy.spatial import cKDTree
    m = trimesh.Trimesh(V, F, process=False)
    n = int(min(6e6, max(2e5, 2 * m.area * g * g)))
    pts = torch.tensor(trimesh.sample.sample_surface(m, n, seed=0)[0], dtype=torch.float32, device='cuda')
    ones = torch.ones(len(coords), 1, device='cuda', dtype=attrs.dtype)
    empty = sample(ones, coords, g, pts)[:, 0] <= 1e-3
    share = float(empty.float().mean())
    if not empty.any():
        return coords, attrs, share
    ci = torch.unique(torch.clamp(torch.floor((pts[empty] + 0.5) * g), 0, g - 1).to(coords.dtype), dim=0)
    _, nn = cKDTree(coords.cpu().numpy()).query(ci.cpu().numpy(), workers=-1)
    return torch.cat([coords, ci]), torch.cat([attrs, attrs[torch.tensor(nn, device=attrs.device)]]), share


def ambient_occlusion(V, F, N, rays=32, radius=0.015, chunk=1 << 21):
    """Per vertex: the share of `rays` cosine-weighted directions about its normal the shape lets out within `radius`
    (of the shape's size: 0.015 — at 0.08, 2.4 m on a 30 m gantry, its mean came out 0.42, the box girders' insides
    shut; at 0.015 0.7–0.9) — 1 open, 0 shut (11-01 user, with the cast shadows taken out of the base colour the engine's
    ambient occlusion is what darkens the gaps and insides)."""
    import cumesh
    from image_to_3d.mesh.bvh import BVH
    V = np.asarray(V, np.float64)
    N = np.asarray(N, np.float64)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    size = float(np.ptp(V, 0).max())
    bvh = BVH(torch.tensor(V, dtype=torch.float32, device='cuda'), torch.tensor(np.asarray(F), dtype=torch.int32, device='cuda'))
    k = np.arange(rays) + 0.5                                   # (cosine-weighted Fibonacci directions about +z)
    r_, th = np.sqrt(k / rays), np.pi * (1 + 5 ** 0.5) * k
    D = np.stack([r_ * np.cos(th), r_ * np.sin(th), np.sqrt(1 - r_ ** 2)], 1)
    a = np.where(np.abs(N[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    T = np.cross(N, a)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    B = np.cross(N, T)
    open_ = np.zeros(len(V))
    for s0 in range(0, len(V), max(1, chunk // rays)):
        sl = slice(s0, s0 + max(1, chunk // rays))
        d = (D[None, :, 0:1] * T[sl, None] + D[None, :, 1:2] * B[sl, None] + D[None, :, 2:3] * N[sl, None]).reshape(-1, 3)
        o = np.repeat(V[sl] + 1e-4 * size * N[sl], rays, 0)
        _, fid, dep = bvh.ray_trace(torch.tensor(o, dtype=torch.float32, device='cuda'), torch.tensor(d, dtype=torch.float32, device='cuda'))
        hit = (fid >= 0) & (dep < radius * size)
        open_[sl] = 1 - hit.float().reshape(-1, rays).mean(1).cpu().numpy()
    return open_


def main():
    raw_path, mesh_path, out = sys.argv[1:4]
    size = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
    rails_path = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != 'none' else None
    t = time.time()
    r = torch.load(raw_path, weights_only=False)
    m = trimesh.load(mesh_path, force='mesh', process=False)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces)
    v = torch.tensor(V, dtype=torch.float32)
    # blender_fix.py made the shape symmetric from +X (the side the side view saw); the colours follow it: the +X
    # voxels mirrored onto −X replace the generator's own −X ones (its unseen side lies elsewhere than the copied
    # surface, which would read empty voxels there — black patches)
    attrs, coords = r['attrs'], r['coords'].clone()
    g = int(r['grid'])
    shape_path = os.environ.get('SHAPE')
    if shape_path and os.path.exists(shape_path):
        coords, attrs, nm = follow(coords.cuda(), attrs.cuda(), g, shape_path)
        coords, attrs = coords.cpu(), attrs.cpu()
        print(f'[bake] colour carried along stage 6\'s moves: {nm:,} vertices', flush=True)
    seated_path = os.environ.get('SEATED')
    if seated_path and os.path.exists(seated_path):
        coords, attrs, nm = follow(coords.cuda(), attrs.cuda(), g, seated_path)
        coords, attrs = coords.cpu(), attrs.cpu()
        print(f'[bake] colour carried along the floating pieces moved: {nm:,} vertices', flush=True)
    cx = float(v[:, 0].min() + v[:, 0].max()) / 2                  # the mirror plane, unit-cube x
    xi = coords[:, -3].float()
    plane = (cx + 0.5) * g - 0.5                                   # in voxel indices
    keep = xi >= plane if __import__('os').environ.get('MIRROR', '1') == '1' else torch.zeros_like(xi, dtype=torch.bool)
    mir = coords[keep].clone()
    mir[:, -3] = torch.round(2 * plane - xi[keep]).int()
    if keep.any():
        coords = torch.cat([coords[keep], mir])
        attrs = torch.cat([attrs[keep], attrs[keep]])          # (MIRROR=0: the volume as generated)
    ok = (coords[:, -3] >= 0) & (coords[:, -3] < g)
    coords, attrs = coords[ok].cuda(), attrs[ok].cuda()
    n0 = len(coords)
    coords, attrs = dilate(coords, attrs, g, int(__import__('os').environ.get('DILATE', 2)))
    print(f'[bake] colour volume {n0:,} → {len(coords):,} voxels (widened for a surface off the generated one)', flush=True)
    # HIGH (11-02 user): the dense master this mesh was cut from (make_asset's final.ply, the generator frame) — the
    # texels read their colour where they fall on it (high_low.py), not on this mesh's own surface
    high = os.environ.get('HIGH')
    HV = HF = None
    if high and os.path.exists(high):
        hm_ = trimesh.load(high, force='mesh', process=False)
        HV, HF = np.asarray(hm_.vertices, np.float64), np.asarray(hm_.faces)
        del hm_
    if os.environ.get('NO_BLACK', '1') == '1':
        coords, attrs, share = no_black(coords, attrs, g, *((HV, HF) if HV is not None else (V, F)))
        print(f'[bake] surface reading only empty voxels: {share:.3f} → filled from the nearest held colour', flush=True)
    f = torch.tensor(F, dtype=torch.int32)
    glb = o_voxel.postprocess.to_glb(
        vertices=v.cuda(), faces=f.cuda(), attr_volume=attrs, coords=coords,
        attr_layout=r['layout'], grid_size=g, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=len(v) * 4, texture_size=size, remesh=False, use_tqdm=False)
    # the shading normals split at the folds over SHADE_SHARP (30°; 0 = trimesh's own, every face around a vertex
    # averaged) and weighted toward the large faces (shade_normals.py, 10-28 user) — before the colours and the normal
    # map, which read them: the corners whose normal stood over 20° off their face 14 % → 3.6 % on the shuttle
    if float(os.environ.get('SHADE_SHARP', '30')) > 0:
        from image_to_3d.output import shade_normals as SN
        glb, st = SN.shade(glb, float(os.environ.get('SHADE_SHARP', '30')), float(os.environ.get('SHADE_POW', '1')))
        print(f'[bake] shading normals: {st}', flush=True)
    corr = None
    if HV is not None:
        from image_to_3d.output import high_low as HL
        tc = time.time()
        Hh, Ww = np.asarray(glb.visual.material.baseColorTexture).shape[:2]
        HVg = np.stack([HV[:, 0], HV[:, 2], -HV[:, 1]], 1)            # (to_glb's frame: (x, z, −y))
        corr = HL.texels(glb.visual.uv, glb.faces, glb.vertices, glb.vertex_normals, Hh, Ww, HVg, HF)
        # the generator's volume read at the master points (to_glb read it on this mesh's own surface)
        q = corr['point']
        a_ = sample(attrs, coords, g, torch.stack([q[:, 0], -q[:, 2], q[:, 1]], 1).contiguous()).float().cpu().numpy()
        lay, cov_ = r['layout'], corr['cov']
        mat_ = glb.visual.material
        bc = np.asarray(mat_.baseColorTexture.convert('RGBA')).copy()
        mr_ = np.asarray(mat_.metallicRoughnessTexture.convert('RGB')).copy()
        u8 = lambda x: np.clip(x * 255, 0, 255).astype(np.uint8)
        bc[cov_, :3] = u8(a_[:, lay['base_color']])
        if 'alpha' in lay:
            bc[cov_, 3] = u8(a_[:, lay['alpha']])[:, 0]
        mr_[cov_, 1], mr_[cov_, 2] = u8(a_[:, lay['roughness']])[:, 0], u8(a_[:, lay['metallic']])[:, 0]
        mat_.baseColorTexture = Image.fromarray(HL.fill_gutters(bc, cov_))
        mat_.metallicRoughnessTexture = Image.fromarray(HL.fill_gutters(mr_, cov_))
        print(f'[bake] texels on the master ({len(HF):,} faces): {corr["record"]} ({time.time() - tc:.0f} s)', flush=True)
    # with VIEWS_DIR: the base colour from the drawn views' pixels, registered and blended with the generator's
    # (texture_color.py project), then the colour distribution matched (match) — the one texture line (user 10-18);
    # without it the generator's colour volume alone
    rough_map = None
    if os.environ.get('VIEWS_DIR'):
        from image_to_3d.output import texture_color as TC
        rgba = np.asarray(glb.visual.material.baseColorTexture.convert('RGBA'))
        texI = np.ascontiguousarray(rgba[..., :3])
        uvs, Hh, Ww = np.asarray(glb.visual.uv), texI.shape[0], texI.shape[1]
        mode = os.environ.get('TEX_MODE', 'project')    # (11-02 user: the projection the default again — see below)
        if mode == 'parts':
            # (11-01, the default) painted per region of the 3D shape — stage 6's parts, their observed colours
            # (texture_parts.py)
            from image_to_3d.output import texture_parts as TP
            master = None
            if corr is not None:
                # the regions on the master's faces (once per master — PAINT_CACHE keeps them for the next LOD), each
                # texel its master face's
                cen = torch.tensor(HV[HF].mean(1), dtype=torch.float32, device='cuda')
                grgb = sample(attrs, coords, g, cen).float().cpu().numpy()[:, r['layout']['base_color']]
                tex_env = sorted((k, v) for k, v in os.environ.items() if k.startswith('TEX_') and k != 'TEX_RECORD')
                st_ = lambda f: (os.path.getsize(f), os.stat(f).st_mtime_ns) if f and os.path.exists(f) else None
                key = repr((os.path.abspath(high), st_(high), os.path.abspath(os.environ['VIEWS_DIR']), st_(shape_path),
                            st_(raw_path), tex_env, os.environ.get('MIRROR', '1')))
                master = dict(V=HV, F=HF, gen_rgb=np.clip(grgb, 0, 1), cov=corr['cov'], fid=corr['fid'],
                              cache=os.environ.get('PAINT_CACHE'), key=key)
            texI, rough_map, _ = TP.paint(texI, uvs, np.asarray(glb.vertices), np.asarray(glb.faces),
                                          np.asarray(glb.vertex_normals), os.environ['VIEWS_DIR'], shape_path, master=master)
        elif mode == 'regions':
            # (10-29) painted again from the views' material regions (texture_regions.py)
            from image_to_3d.output import texture_regions as TR
            texI, rough_map, _ = TR.paint(texI, uvs, np.asarray(glb.vertices), np.asarray(glb.faces),
                                          np.asarray(glb.vertex_normals), os.environ['VIEWS_DIR'])
        else:
            mst = None
            if corr is not None:
                # (11-02) each texel from its point on the master, its face's normal; hidden or seen by the master
                from image_to_3d.output import high_low as HL
                HVg_t = torch.tensor(np.stack([HV[:, 0], HV[:, 2], -HV[:, 1]], 1), dtype=torch.float32, device='cuda')
                fid_t = torch.tensor(corr['fid'], dtype=torch.int64, device='cuda')
                mst = dict(point=corr['point'], normal=HL.face_normals(HVg_t, torch.tensor(HF, device='cuda'))[fid_t],
                           V=HV, F=HF)
            texI, share = TC.project(texI, uvs, np.asarray(glb.vertices), np.asarray(glb.faces), np.asarray(glb.vertex_normals),
                                     os.environ['VIEWS_DIR'], None, master=mst)
        # (10-20: no colour match after the projection — texture_color.project calibrates the generator's colours on the
        # texels the views see; the old whole-texture match taken out 10-27)
        glb.visual.material.baseColorTexture = Image.fromarray(np.concatenate([texI, rgba[..., 3:]], -1))
    # the normal map from the dense surface (NORMAL_HIGH: make_asset's dense_nr.ply, the generator frame; to_glb's
    # frame is (x, z, −y) of it) onto this mesh's UVs at the colour texture's size — normal_bake.py; NORMAL_MAP=0: none
    high, nmap_flat = os.environ.get('NORMAL_HIGH'), None
    if high and os.path.exists(high) and os.environ.get('NORMAL_MAP', '1') == '1':
        from image_to_3d.output import normal_bake as NB
        hm = trimesh.load(high, force='mesh', process=False)
        HP = np.asarray(hm.vertices)
        if seated_path and os.path.exists(seated_path):
            HP, n_seat = seat_normal_source(HP, np.asarray(hm.faces), seated_path)
            print(f'[bake] normal source: {n_seat} pieces moved with the floating pieces', flush=True)
        tn = time.time()
        Hh, Ww = np.asarray(glb.visual.material.baseColorTexture).shape[:2]
        nmap, nmap_flat = NB.bake(np.asarray(glb.vertices), np.asarray(glb.faces), np.asarray(glb.visual.uv),
                                  np.asarray(glb.vertex_normals), np.stack([HP[:, 0], HP[:, 2], -HP[:, 1]], 1),
                                  np.asarray(hm.faces), Hh, Ww)
        glb.visual.material.normalTexture = Image.fromarray(nmap)
        print(f'[bake] normal map {Ww}² from {len(hm.faces):,} faces: flat on {nmap_flat:.3f} of the texels '
              f'({time.time() - tn:.0f} s)', flush=True)
        del hm
    glb.apply_transform(ROT)
    mat = glb.visual.material
    mat.name, mat.doubleSided = 'surface', True
    # MAT_ROUGHNESS=<0–1> (the page's 광택 재질, 10-21): one roughness / metallic for the whole surface in place of the
    # generator's — on a glossy black car it predicted roughness 0.91 everywhere, a matte look
    if os.environ.get('MAT_MAP', '1') == '1':   # (on by default: user 10-26)
        # MAT_MAP=1 (10-25, docs/PLAN_1025.md §5): roughness and metallic per texel from the colour itself, no model —
        # a smooth even paint (low local spread) glossier, a busy texture rougher; a grey, unsaturated surface with
        # strong highlights metallic; very dark low-saturation patches (glass, screens) glossy. MAT_ROUGHNESS, when set,
        # is the mean the map is centred on. A rule of thumb, not a material reading
        from scipy import ndimage as ndi
        c = np.asarray(mat.baseColorTexture.convert('RGB'), np.float32) / 255
        V_ = c.max(-1)
        S_ = (V_ - c.min(-1)) / np.maximum(V_, 1e-3)
        L_ = c @ np.array([0.299, 0.587, 0.114], np.float32)
        m1 = ndi.uniform_filter(L_, 9)
        spread = np.sqrt(np.maximum(ndi.uniform_filter(L_ * L_, 9) - m1 * m1, 0))
        hi = ndi.maximum_filter(L_, 15) - m1                       # a highlight near: the brightest around above the mean
        r0 = float(os.environ.get('MAT_ROUGHNESS') or 0.6)
        rough = np.clip(r0 + 3.0 * (spread - float(np.median(spread))), 0.08, 1.0)   # (centred on r0)
        glass = (V_ < 0.18) & (S_ < 0.25)
        rough = np.where(glass, 0.1, rough)
        metal = np.clip((0.15 - S_) / 0.1, 0, 1) * np.clip((hi - 0.2) / 0.3, 0, 1) * (V_ > 0.25)
        metal *= float(os.environ.get('MAT_METAL_MAX', '0.8'))
        mr = np.stack([np.ones_like(rough), rough, metal], -1)       # glTF: G roughness, B metallic
        mat.metallicRoughnessTexture = Image.fromarray((mr * 255).astype(np.uint8))
        mat.roughnessFactor, mat.metallicFactor = 1.0, 1.0
        if rough_map is not None:
            # (TEX_MODE=parts or regions, T2) the regions' roughness and metallic; the settings' 재질 거칠기 centres the roughness on
            # it, 금속성 강도 scales the metallic
            rough_map, metal_map = rough_map
            if os.environ.get('MAT_ROUGHNESS'):
                rough_map = np.clip(rough_map - float(rough_map.mean()) + float(os.environ['MAT_ROUGHNESS']), 0.04, 1.0)
            metal_map = metal_map * float(os.environ.get('MAT_METAL_MAX', '0.8'))
            mr = np.stack([np.ones_like(rough_map), rough_map, metal_map], -1)
            mat.metallicRoughnessTexture = Image.fromarray((mr * 255).astype(np.uint8))
            rough, metal = rough_map, metal_map
        print(f'[bake] material map from the colour: roughness {float(rough.mean()):.2f} (σ {float(rough.std()):.2f}), '
              f'metallic on {float((metal > 0.2).mean()):.1%} of the texels', flush=True)
    elif os.environ.get('MAT_ROUGHNESS'):
        mat.metallicRoughnessTexture = None
        mat.roughnessFactor = float(os.environ['MAT_ROUGHNESS'])
        mat.metallicFactor = float(os.environ.get('MAT_METALLIC', '0'))
    if os.environ.get('AO_MAP', '1') == '1':
        # (11-01 user, 4-1) ambient occlusion in the metallic-roughness texture's R (glTF's ORM packing), as the
        # occlusion texture: per vertex (ambient_occlusion), drawn over the UVs
        from image_to_3d.output import texture_color as TC
        from scipy import ndimage as ndi
        ta = time.time()
        aov = ambient_occlusion(glb.vertices, glb.faces, glb.vertex_normals, int(os.environ.get('AO_RAYS', '32')),
                                float(os.environ.get('AO_RADIUS', '0.015')))
        mrt = mat.metallicRoughnessTexture
        Hh, Ww = (np.asarray(mrt).shape[:2] if mrt is not None else np.asarray(mat.baseColorTexture).shape[:2])
        dr_, rast, ft = TC._uv_raster(np.asarray(glb.visual.uv), np.asarray(glb.faces), Hh, Ww)
        aot, _ = dr_.interpolate(torch.tensor(aov, dtype=torch.float32, device='cuda')[None, :, None].contiguous(), rast.contiguous(), ft)
        cov = (rast[0, ..., 3] > 0).cpu().numpy()
        ao = np.ones((Hh, Ww), np.float32)
        ao[cov] = aot[0, ..., 0].cpu().numpy()[cov]
        if (~cov).any():
            _, (iy, ix) = ndi.distance_transform_edt(~cov, return_indices=True)
            ao[~cov] = ao[iy[~cov], ix[~cov]]
        mr = np.asarray(mrt.convert('RGB')).copy() if mrt is not None else np.stack(
            [np.full((Hh, Ww), 255, np.uint8), np.full((Hh, Ww), int(255 * (mat.roughnessFactor or 1.0)), np.uint8),
             np.full((Hh, Ww), int(255 * (mat.metallicFactor or 0.0)), np.uint8)], -1)
        if mrt is None:
            mat.roughnessFactor, mat.metallicFactor = 1.0, 1.0
        mr[..., 0] = (np.clip(ao, 0, 1) * 255).astype(np.uint8)
        mat.metallicRoughnessTexture = Image.fromarray(mr)
        mat.occlusionTexture = mat.metallicRoughnessTexture
        print(f'[bake] ambient occlusion: mean {float(aov.mean()):.2f}, under 0.5 on {float((aov < 0.5).mean()):.1%} of the '
              f'vertices ({time.time() - ta:.0f} s)', flush=True)
    scene = trimesh.Scene()
    scene.add_geometry(glb, geom_name='surface')
    counts = {'surface': len(glb.faces)}
    if rails_path:
        rl = trimesh.load(rails_path, force='mesh', process=False)
        # to_glb writes (x, z, −y) and ROT turns that into (−x, y, −z): the same for the rails, straight from the ply
        rl.apply_transform(np.diag([-1.0, 1.0, -1.0, 1.0]))
        rl.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name='steel', baseColorFactor=[205, 208, 212, 255], metallicFactor=1.0, roughnessFactor=0.25))
        scene.add_geometry(rl, geom_name='rails')
        counts['rails'] = len(rl.faces)
    lines_path = __import__('os').environ.get('LINES')
    if lines_path and __import__('os').path.exists(lines_path):
        ln = trimesh.load(lines_path, force='mesh', process=False)
        # lines.py writes the generator frame; the glb is (−x, y, −z) of it (to_glb's (x, z, −y), then ROT)
        ln.apply_transform(np.diag([-1.0, 1.0, -1.0, 1.0]))
        vc = np.asarray(ln.visual.vertex_colors)
        ln.visual = trimesh.visual.ColorVisuals(ln, vertex_colors=vc)
        scene.add_geometry(ln, geom_name='lines')
        counts['lines'] = len(ln.faces)
    # in metres (10-20: the glb was in the generator's unit cube, the real size only in the metadata — a printer or
    # another engine read it some 40 times too small): MPU = make_asset's metres per unit, from --length
    mpu = float(os.environ.get('MPU', '1'))
    for gm in scene.geometry.values():
        gm.apply_scale(mpu)
    # the colour texture as JPEG, the others PNG — no WebP (10-21 user: Windows 3D Viewer refused every lod0.glb; the
    # EXT_texture_webp extension was marked required, the files without a texture opened). JPEG 92: about WebP's size
    for gm in scene.geometry.values():
        mat = getattr(gm.visual, 'material', None)
        if getattr(mat, 'baseColorTexture', None) is not None:
            buf = io.BytesIO()
            mat.baseColorTexture.convert('RGB').save(buf, 'JPEG', quality=92)
            buf.seek(0)
            mat.baseColorTexture = Image.open(buf)
    if nmap_flat is not None:
        # the frame the normal map was baked in, in the glb's own axes (the same tangents, turned with the mesh)
        glb.vertex_attributes['TANGENT'] = NB.tangents(glb.vertices, glb.faces, glb.visual.uv, glb.vertex_normals)
    scene.export(out)
    if nmap_flat is not None:
        NB.tangent_attribute(out)
    print(f'[bake] {len(glb.faces):,} faces {counts}, texture {size}², ×{mpu} m, {time.time() - t:.0f} s → {out}', flush=True)


if __name__ == '__main__':
    main()
