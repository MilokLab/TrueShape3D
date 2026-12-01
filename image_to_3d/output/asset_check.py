"""The delivered glbs checked against what each use asks of them (11-01 user, 요구 스펙.txt — 3D printing, PC / WebGL,
mobile, physics simulators, checklist A–F; free web checkers failed every asset and Blender's clean-ups did not get
them through). CPU only (runtime/envs/main/bin/python); any glb, ours or imported.

usage: python -m image_to_3d.output.asset_check <job dir> [--analysis <density>]   → <job>/asset_check.json (the web
       page's 「검증」 tab; --analysis: shape_analysis.py first, the job list's 형상 분석 button)

Per glb of the job (shape.glb, lod0.glb, lod1.glb …):
  A common     glTF structure valid (header, chunks, every accessor inside its buffer view, images that decode — the
               part of Khronos' glTF Validator a script can do), meshes, triangles, dimensions in metres, normals,
               degenerate faces, self-intersections (the run's own count: analysis.json for the shape, the LOD guard's)
  B integrity  read by position (a textured glb splits its vertices at every UV seam): watertight, open and
               non-manifold edges, duplicate vertices (same place, UV and normal) and faces, connected pieces, edges
               wound against their neighbours
  C rendering  per textured primitive: UV islands, UVs outside 0–1, UV overlap (texels covered twice, rastered at
               1024²), stretch (Sander's L2 and L∞: the 3D → UV map's singular values over its mean scale), UV space
               used, texel density (px per metre, the triangles' 5th–95th percentile), islands closer than 2 px
               (texture bleed with mip maps), normal map, metallic-roughness
  D real-time  triangles, vertices, materials, primitives (draw calls), textures and their memory (RGBA8 with mip
               maps: w·h·4·4/3), file size, nodes; the LODs' faces and how far each lies from LOD0 (sampled: 95th
               percentile and max, % of the diagonal)
  E physics    from the shape analysis: parts, convex pieces (convex.glb), volume, mass, centre of mass, inertia; the
               origin against the box (centre, base)
  F printing   from the above: watertight, manifold, crossing, the thinnest wall (the analysis's thickness)
Verdicts per use (the spec's tables; need = required / recommended / optional / important / conditional /
required_if — the spec's 필수 / 권장 / 선택 …, codes since 11-03 so the page can show them in its language; a note is a
key of the page's chk.* texts or plain text): pass, warn, fail, info (a value without a threshold the spec
gives), manual (a picture's judgment — the texture bake's stripes and seams).
"""
import json
import os
import struct
import sys
import time

import numpy as np

KIND = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
NCOMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}


def glb_structure(path):
    """The glb container and its accessors, as the glTF 2.0 spec lays them out → (json, problems [str])."""
    b = open(path, 'rb').read()
    bad = []
    if len(b) < 20 or b[:4] != b'glTF':
        return None, ['not a glb (magic)']
    ver, total = struct.unpack('<II', b[4:12])
    if ver != 2:
        bad.append(f'version {ver}, not 2')
    if total != len(b):
        bad.append(f'length field {total} ≠ file {len(b)}')
    n, kind = struct.unpack('<II', b[12:20])
    if kind != 0x4E4F534A:
        return None, bad + ['first chunk is not JSON']
    try:
        j = json.loads(b[20:20 + n])
    except ValueError as e:
        return None, bad + [f'JSON chunk: {e}']
    binb = b''
    if 20 + n + 8 <= len(b):
        m, kind2 = struct.unpack('<II', b[20 + n:28 + n])
        if kind2 == 0x004E4942:
            binb = b[28 + n:28 + n + m]
    if j.get('asset', {}).get('version') != '2.0':
        bad.append('asset.version is not "2.0"')
    bvs = j.get('bufferViews', [])
    for i, bv in enumerate(bvs):
        if bv.get('byteOffset', 0) + bv['byteLength'] > len(binb):
            bad.append(f'bufferView {i} runs past the buffer')
    for i, a in enumerate(j.get('accessors', [])):
        if 'bufferView' not in a:
            continue
        bv = bvs[a['bufferView']]
        size = KIND.get(a['componentType'], 4) * NCOMP.get(a['type'], 1)
        stride = bv.get('byteStride', size)
        need = a.get('byteOffset', 0) + (a['count'] - 1) * stride + size if a['count'] else 0
        if need > bv['byteLength']:
            bad.append(f'accessor {i} runs past its bufferView')
    for i, mesh in enumerate(j.get('meshes', [])):
        for p in mesh['primitives']:
            if 'POSITION' not in p.get('attributes', {}):
                bad.append(f'mesh {i}: a primitive without POSITION')
    for i, im in enumerate(j.get('images', [])):
        if 'bufferView' in im:
            bv = bvs[im['bufferView']]
            try:
                from PIL import Image
                import io
                Image.open(io.BytesIO(binb[bv.get('byteOffset', 0):bv.get('byteOffset', 0) + bv['byteLength']])).load()
            except Exception as e:
                bad.append(f'image {i} does not decode ({str(e)[:60]})')
    return j, bad


def by_position(V, F):
    """One vertex per place → faces on the merged vertices (quantised at 1e-7 of the size)."""
    q = np.round(V / max(float(np.ptp(V, 0).max()), 1e-12) * 1e7).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    return inv.ravel()[F]


def integrity(V, F, uv=None, N=None):
    """B (and A's degenerate faces), read by position."""
    import trimesh
    Fw = by_position(V, F)
    degen = (Fw[:, 0] == Fw[:, 1]) | (Fw[:, 1] == Fw[:, 2]) | (Fw[:, 0] == Fw[:, 2])
    G = Fw[~degen]
    dup_f = len(G) - len(np.unique(np.sort(G, 1), axis=0))
    e = np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]])
    ue, ix, cnt = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    ix = ix.ravel()
    s = np.zeros(len(ue), int)
    np.add.at(s, ix, (e[:, 0] < e[:, 1]).astype(int))
    flip = int(((cnt == 2) & ((s == 0) | (s == 2))).sum())
    # duplicate vertices: the same place, UV and normal (a seam's split vertices are not duplicates)
    key = [np.round(V / max(float(np.ptp(V, 0).max()), 1e-12) * 1e7)]
    if uv is not None:
        key.append(np.round(np.asarray(uv) * 1e6))
    if N is not None:
        key.append(np.round(np.asarray(N) * 1e4))
    used = np.unique(F)
    k = np.concatenate(key, 1)[used]
    dup_v = len(k) - len(np.unique(k, axis=0))
    nv = int(Fw.max()) + 1 if len(Fw) else 0
    comp = trimesh.graph.connected_components(trimesh.Trimesh(np.zeros((nv, 3)), G, process=False).face_adjacency,
                                              nodes=np.arange(len(G)), min_len=1) if len(G) else []
    sizes = sorted((len(c) for c in comp), reverse=True)
    vol = None
    if len(G):
        Vw = np.zeros((nv, 3))
        Vw[Fw.ravel()] = V[F.ravel()]
        a, b, c = Vw[G[:, 0]], Vw[G[:, 1]], Vw[G[:, 2]]
        vol = float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6)
    return dict(watertight=bool(len(G) and (cnt == 2).all() and dup_f == 0), open_edges=int((cnt == 1).sum()),
                non_manifold_edges=int((cnt > 2).sum()), duplicate_vertices=int(dup_v), duplicate_faces=int(dup_f),
                degenerate_faces=int(degen.sum()), pieces=len(sizes), small_pieces=int(sum(1 for x in sizes if x <= 10)),
                wound_against=flip, signed_volume=vol, outward=bool(vol is not None and vol > 0))


def raster_uv(uv, F, R=1024):
    """Each UV triangle rastered at R² by pixel centres → (count of triangles per pixel, the island … filled later)."""
    T = np.asarray(uv, np.float64)[F] * R
    T[..., 1] = R - T[..., 1]                                   # (glTF's v down from the top of the image)
    x0 = np.clip(np.floor(T[..., 0].min(1) - 0.5).astype(int), 0, R - 1)
    x1 = np.clip(np.ceil(T[..., 0].max(1) - 0.5).astype(int), 0, R - 1)
    y0 = np.clip(np.floor(T[..., 1].min(1) - 0.5).astype(int), 0, R - 1)
    y1 = np.clip(np.ceil(T[..., 1].max(1) - 0.5).astype(int), 0, R - 1)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    n = w * h
    cnt = np.zeros((R, R), np.int32)
    tri_of = np.full((R, R), -1, np.int64)
    for s0 in range(0, len(F), 200_000):
        sl = slice(s0, s0 + 200_000)
        ns = n[sl]
        if not ns.sum():
            continue
        t = np.repeat(np.arange(s0, s0 + len(ns)), ns)
        k = np.arange(ns.sum()) - np.repeat(np.cumsum(ns) - ns, ns)
        px = x0[t] + k % w[t] + 0.5
        py = y0[t] + k // w[t] + 0.5
        a, b, c = T[t, 0], T[t, 1], T[t, 2]
        d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        ok = np.abs(d) > 1e-12
        l1 = ((b[:, 0] - px) * (c[:, 1] - py) - (c[:, 0] - px) * (b[:, 1] - py)) / np.where(ok, d, 1)
        l2 = ((c[:, 0] - px) * (a[:, 1] - py) - (a[:, 0] - px) * (c[:, 1] - py)) / np.where(ok, d, 1)
        l3 = 1 - l1 - l2
        inside = ok & (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        ix, iy = (px[inside] - 0.5).astype(int), (py[inside] - 0.5).astype(int)
        np.add.at(cnt, (iy, ix), 1)
        tri_of[iy, ix] = t[inside]
    return cnt, tri_of


def rendering(V, F, uv, tex_wh, R=1024):
    """C for one textured primitive (V in metres)."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    uv = np.asarray(uv, np.float64)
    nv = len(V)
    # islands: faces joined by shared UV vertices (the glb's own indices: split at every seam)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    _, vcomp = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv)), directed=False)
    fisl = vcomp[F[:, 0]]
    islands = len(np.unique(fisl))
    out01 = float(((uv[np.unique(F)] < 0) | (uv[np.unique(F)] > 1)).any(1).mean())
    # stretch: the 3D → UV map per triangle (Sander et al. 2001's L2 and L∞), over the surface's mean scale
    P, Q = V[F], uv[F]
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    a3 = np.linalg.norm(np.cross(e1, e2), axis=1) / 2
    ux = e1 / np.maximum(np.linalg.norm(e1, axis=1), 1e-20)[:, None]
    nrm = np.cross(e1, e2)
    vy = np.cross(nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-20)[:, None], ux)
    x1, x2, y2 = np.linalg.norm(e1, axis=1), (e2 * ux).sum(1), (e2 * vy).sum(1)
    q1, q2 = Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]
    a2 = (q1[:, 0] * q2[:, 1] - q2[:, 0] * q1[:, 1]) / 2
    ok = (a3 > 1e-14) & (np.abs(a2) > 1e-14)
    # the map from the triangle's own 2D frame (x1, 0), (x2, y2) to UV: J = [q1 q2] · [[x1, x2], [0, y2]]⁻¹
    inv = np.zeros((len(F), 2, 2))
    inv[ok, 0, 0], inv[ok, 0, 1], inv[ok, 1, 1] = 1 / x1[ok], -x2[ok] / (x1[ok] * y2[ok]), 1 / y2[ok]
    J = np.einsum('fij,fjk->fik', np.stack([q1, q2], 2), inv)
    sv = np.linalg.svd(J[ok], compute_uv=False)
    scale = np.sqrt(np.abs(a2[ok]).sum() / a3[ok].sum()) if ok.any() else 1.0
    l2 = np.sqrt((sv ** 2).sum(1) / 2) / scale
    linf = sv[:, 0] / scale
    flipped = int((np.sign(a2[ok]) != np.sign(np.median(np.sign(a2[ok])))).sum()) if ok.any() else 0
    tw, th = tex_wh
    dens = np.sqrt(np.abs(a2[ok]) * tw * th / a3[ok])           # px per metre (V in metres)
    cnt, tri = raster_uv(uv, F, R)
    cov = cnt > 0
    # islands closer than 2 px (at R²): a 5 × 5 window holding two islands
    # (12-02, the known-shape check: six islands 34 px apart read 2.6 % close — the empty texels' mark, the int64
    # maximum, wrapped to −1 in the int32 island ids and again through ndimage's filter, so every island's rim next to
    # empty texels counted as near another island: a false warning on every textured asset) the mark one past the ids
    I = np.where(cov, fisl[np.maximum(tri, 0)], -1).astype(np.int64)
    empty = int(fisl.max()) + 1
    hi = ndimage.maximum_filter(I, 5)
    lo = ndimage.minimum_filter(np.where(cov, I, empty), 5)
    close = cov & (hi != lo) & (lo != empty)
    wt = a3[ok] / a3[ok].sum()
    return dict(uv_islands=int(islands), uv_outside_01=round(out01, 4),
                uv_overlap=round(float((cnt >= 2).sum() / max(cov.sum(), 1)), 4),
                uv_flipped_faces=flipped, uv_used=round(float(cov.mean()), 4),
                stretch_l2_mean=round(float((l2 * wt).sum()), 3), stretch_l2_p95=round(float(np.percentile(l2, 95)), 3),
                stretch_linf_max=round(float(linf.max()), 2) if len(linf) else None,
                texel_density_px_m=dict(p5=round(float(np.percentile(dens, 5)), 1), median=round(float(np.median(dens)), 1),
                                        p95=round(float(np.percentile(dens, 95)), 1)) if len(dens) else None,
                islands_within_2px=round(float(close.sum() / max(cov.sum(), 1)), 4), raster=R)


def file_report(path, crossing=None):
    """A to D for one glb."""
    import trimesh
    t0 = time.time()
    j, bad = glb_structure(path)
    r = dict(A=dict(glb_valid=j is not None and not bad, glb_problems=bad), B={}, C={}, D={})
    if j is None:
        return r
    sc = trimesh.load(path, force='scene', process=False)
    # (a node's geometry by the name the node holds — another tool's glb names its nodes apart from its meshes)
    tris = [(g, T) for g, T in ((sc.geometry[sc.graph[n][1]], sc.graph[n][0]) for n in sc.graph.nodes_geometry)
            if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not tris:
        r['A'].update(meshes=0)
        return r
    allV, allF, off = [], [], 0
    prim_c = []
    for g, T in tris:
        V = trimesh.transform_points(np.asarray(g.vertices, np.float64), T)
        allV.append(V)
        allF.append(np.asarray(g.faces) + off)
        off += len(V)
        vis = g.visual
        mat = getattr(vis, 'material', None)
        img = getattr(mat, 'baseColorTexture', None) if mat is not None else None
        uv = getattr(vis, 'uv', None)
        if img is not None and uv is not None and len(uv) == len(g.vertices):
            prim_c.append(rendering(V, np.asarray(g.faces), uv, img.size))
    V, F = np.concatenate(allV), np.concatenate(allF)
    uvs = [getattr(g.visual, 'uv', None) for g, _ in tris]
    uv_all = np.concatenate(uvs) if all(u is not None and len(u) == len(g.vertices) for u, (g, _) in zip(uvs, tris)) else None
    nrm_all = np.concatenate([np.asarray(g.vertex_normals) for g, _ in tris])
    has_n = all('NORMAL' in p.get('attributes', {}) for m in j.get('meshes', []) for p in m['primitives'] if p.get('mode', 4) == 4)
    ext = np.ptp(V, 0)
    r['A'].update(meshes=len(j.get('meshes', [])), triangles=int(len(F)), dimensions_m=[round(float(x), 4) for x in ext],
                  normals=has_n, self_intersecting_faces=crossing,
                  textures_load=not any('image' in x for x in bad))
    r['B'] = integrity(V, F, uv_all, nrm_all)
    r['A']['degenerate_faces'] = r['B']['degenerate_faces']
    mats = j.get('materials', [])
    r['C'] = dict(primitives=prim_c, materials_pbr=all('pbrMetallicRoughness' in m for m in mats) if mats else False,
                  normal_map=any('normalTexture' in m for m in mats), occlusion_map=any('occlusionTexture' in m for m in mats),
                  metallic_roughness_map=any('metallicRoughnessTexture' in m.get('pbrMetallicRoughness', {}) for m in mats))
    # D: the file's own counts
    from PIL import Image
    import io
    mem, sizes = 0.0, []
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[12:16])[0]
    binb = b[28 + n:]
    for im in j.get('images', []):
        if 'bufferView' in im:
            bv = j['bufferViews'][im['bufferView']]
            try:
                w, h = Image.open(io.BytesIO(binb[bv.get('byteOffset', 0):bv.get('byteOffset', 0) + bv['byteLength']])).size
            except Exception:
                continue
            sizes.append([w, h])
            mem += w * h * 4 * 4 / 3
    prims = sum(len(m['primitives']) for m in j.get('meshes', []))
    r['D'] = dict(triangles=int(len(F)), vertices=int(sum(len(g.vertices) for g, _ in tris)), materials=len(mats),
                  draw_calls=int(prims), textures=sizes, texture_memory_mb=round(mem / 2 ** 20, 2),
                  file_mb=round(os.path.getsize(path) / 2 ** 20, 2), nodes=len(j.get('nodes', [])))
    r['origin'] = dict(box_centre_m=[round(float(x), 4) for x in (V.min(0) + V.max(0)) / 2],
                       base_m=round(float(V[:, 1].min()), 4))
    r['seconds'] = round(time.time() - t0, 1)
    r['_mesh'] = (V, F)
    return r


def deviation(Va, Fa, Vb, Fb, n=100_000, seed=0):
    """How far mesh b lies from mesh a: points sampled on b, their distance to points sampled densely on a (an upper
    bound of the true distance) → (95th percentile, max) as % of a's diagonal."""
    import trimesh
    from scipy.spatial import cKDTree
    A = trimesh.Trimesh(Va, Fa, process=False)
    B = trimesh.Trimesh(Vb, Fb, process=False)
    pa = trimesh.sample.sample_surface(A, 4 * n, seed=seed)[0]
    pb = trimesh.sample.sample_surface(B, n, seed=seed + 1)[0]
    d = cKDTree(pa).query(pb, workers=-1)[0]
    diag = float(np.linalg.norm(np.ptp(Va, 0)))
    return round(float(np.percentile(d, 95)) / diag * 100, 3), round(float(d.max()) / diag * 100, 3)


def item(name, value, status, need, note=''):
    return dict(item=name, value=value, status=status, need=need, note=note)


def verdicts(files, ana, has_convex, length):
    """Per use, the spec's items (11-01 요구 스펙.txt) on the file that use takes."""
    lods = sorted((k for k in files if k.startswith('lod')), key=lambda k: int(k[3:-4]))
    master = files.get('shape.glb') or (files[lods[0]] if lods else None)
    top = files[lods[0]] if lods else master
    low = files[lods[-1]] if lods else master
    out = {}
    pf = lambda ok: 'pass' if ok else 'fail'

    def geo(f):
        B, A = f['B'], f['A']
        return [item('Watertight', B['watertight'], pf(B['watertight']), 'required'),
                item('Manifold (non-manifold edges)', B['non_manifold_edges'], pf(B['non_manifold_edges'] == 0), 'required'),
                item('Boundary edges', B['open_edges'], pf(B['open_edges'] == 0), 'required'),
                item('Self-intersection (faces)', A.get('self_intersecting_faces'),
                     'info' if A.get('self_intersecting_faces') is None else pf(A['self_intersecting_faces'] == 0), 'required',
                     '' if A.get('self_intersecting_faces') is not None else 'no_cross_count'),
                item('Duplicate faces', B['duplicate_faces'], pf(B['duplicate_faces'] == 0), 'required'),
                item('Degenerate faces', B['degenerate_faces'], pf(B['degenerate_faces'] == 0), 'required'),
                item('Normal orientation (wound against / outward)', [B['wound_against'], B['outward']],
                     pf(B['wound_against'] == 0 and B['outward']), 'required')]

    def dims(f, need):
        d = max(f['A']['dimensions_m'])
        ok = length is None or abs(d - length) <= 0.02 * length
        return item('Scale / dimensions (m, the longest side)', [round(d, 3), length], pf(ok) if length else 'info', need)

    def uv_items(f, need):
        c = f['C']['primitives']
        if not c:
            return [item('UV mapping', None, 'fail', need, 'no_textured_prim')]
        ov = max(p['uv_overlap'] for p in c)
        return [item('UV mapping (outside 0–1)', max(p['uv_outside_01'] for p in c), pf(max(p['uv_outside_01'] for p in c) == 0), need),
                item('UV overlap (texels twice)', ov, 'pass' if ov < 0.01 else 'warn' if ov < 0.05 else 'fail', need),
                item('UV stretch (L2 mean / p95)', [c[0]['stretch_l2_mean'], c[0]['stretch_l2_p95']],
                     'pass' if c[0]['stretch_l2_p95'] < 2 else 'warn', 'recommended'),
                item('UV islands within 2 px', max(p['islands_within_2px'] for p in c),
                     'pass' if max(p['islands_within_2px'] for p in c) < 0.02 else 'warn', 'recommended', 'mip_bleed'),
                item('Texture bake (holes, stripes, seams)', None, 'manual', need, 'by_pictures')]

    if master:
        it = geo(master) + [dims(master, 'required'),
                            item('Connected shells', master['B']['pieces'], 'info', 'required', 'shell_each'),
                            item('Minimum wall thickness (m)', (ana or {}).get('thickness_range_m', [None])[0], 'info', 'required',
                                 'wall_by_process')]
        out['print'] = dict(file='shape.glb' if 'shape.glb' in files else lods[0], items=it)
    if top:
        tri = top['D']['triangles']
        tex = max((max(s) for s in top['D']['textures']), default=0)
        it = [item('GLB validation', top['A']['glb_problems'] or 'ok', pf(top['A']['glb_valid']), 'required'),
              item('Normal consistency (wound against)', top['B']['wound_against'], pf(top['B']['wound_against'] == 0), 'required')]
        it += uv_items(top, 'required')
        it += [item('Material (PBR)', top['C']['materials_pbr'], pf(top['C']['materials_pbr']), 'required'),
               item('Triangles (PC 10k–100k, high 100k–300k; WebGL 5k–50k, high 50k–150k)', tri,
                    'pass' if tri <= 100_000 else 'warn' if tri <= 300_000 else 'fail', 'recommended'),
               item('Texture (PC 2K–4K, WebGL 1K–2K)', tex, 'pass' if tex <= 2048 else 'warn', 'recommended', 'webgl_2k'),
               item('LOD levels', len(lods), 'pass' if len(lods) >= 2 else 'warn', 'recommended'),
               item('Watertight', top['B']['watertight'], 'info', 'optional'),
               item('GLB size (MB)', top['D']['file_mb'], 'info', 'recommended', 'webgl_size')]
        out['pc_webgl'] = dict(file=lods[0] if lods else 'shape.glb', items=it)
    if low:
        tri = low['D']['triangles']
        tex = max((max(s) for s in low['D']['textures']), default=0)
        it = [item('Triangles (small 0.5k–3k … main 50k–100k)', tri, 'pass' if tri <= 50_000 else 'warn' if tri <= 100_000 else 'fail', 'required'),
              item('Vertices', low['D']['vertices'], 'info', 'required'),
              item('Materials', low['D']['materials'], 'pass' if low['D']['materials'] <= 2 else 'warn', 'important'),
              item('Draw calls', low['D']['draw_calls'], 'pass' if low['D']['draw_calls'] <= 3 else 'warn', 'important'),
              item('Texture resolution (512–1024)', tex, 'pass' if tex <= 1024 else 'warn', 'recommended'),
              item('Texture memory (MB, RGBA8 + mips)', low['D']['texture_memory_mb'], 'info', 'important', 'before_compression'),
              item('Normal consistency (wound against)', low['B']['wound_against'], pf(low['B']['wound_against'] == 0), 'required')]
        it += uv_items(low, 'required')
        it += [item('LOD levels', len(lods), 'pass' if len(lods) >= 3 else 'warn', 'important')]
        out['mobile'] = dict(file=lods[-1] if lods else 'shape.glb', items=it)
    if top:
        whole = (ana or {}).get('whole') or {}
        bd = (ana or {}).get('boundary') or {}
        parts = len((ana or {}).get('parts') or [])
        it = [dims(top, 'required'),
              item('Component separation (parts)', parts, 'warn' if parts > 1 else 'info', 'required',
                   'parts_in_analysis' if parts > 1 else ''),
              item('Collision geometry (convex pieces)', bd.get('pieces'), pf(has_convex), 'required', 'convex.glb'),
              item('Mass properties (volume m³, mass kg, centre of mass)', [whole.get('volume_m3'), whole.get('mass_kg'), whole.get('centre_of_mass')],
                   pf(bool(whole.get('volume_m3'))), 'required'),
              item('Inertia tensor', whole.get('inertia_kg_m2') is not None, pf(whole.get('inertia_kg_m2') is not None), 'required'),
              item('Pivot / origin (box centre, base y, m)', [top['origin']['box_centre_m'], top['origin']['base_m']], 'info', 'required',
                   'origin_box'),
              item('Joint compatibility', None, 'manual', 'required_if', 'joint_manual'),
              item('Self-intersection (faces)', top['A'].get('self_intersecting_faces'), 'info', 'required'),
              item('Watertight', top['B']['watertight'], 'info', 'conditional', 'fluid_volume')]
        out['physics'] = dict(file=lods[0] if lods else 'shape.glb', items=it)
    for k, v in out.items():
        st = [x['status'] for x in v['items'] if x['need'] in ('required', 'important')]
        v['verdict'] = 'fail' if 'fail' in st else 'warn' if 'warn' in st else 'pass'
    return out


def check_job(job):
    """Every glb of the job → the record (also <job>/asset_check.json)."""
    rec = {}
    rp = os.path.join(job, 'make_asset.json')
    if os.path.exists(rp):
        rec = json.load(open(rp))
    ap = os.path.join(job, 'analysis', 'analysis.json')
    ana = json.load(open(ap)) if os.path.exists(ap) else (json.load(open(os.path.join(job, 'analysis.json')))
                                                          if os.path.exists(os.path.join(job, 'analysis.json')) else None)
    names = [f for f in ('shape.glb',) if os.path.exists(os.path.join(job, f))]
    names += sorted((f for f in os.listdir(job) if f.startswith('lod') and f.endswith('.glb') and f[3:-4].isdigit()),
                    key=lambda f: int(f[3:-4]))
    lods_rec = rec.get('lods') or {}
    files = {}
    for f in names:
        cross = None
        if f == 'shape.glb' and ana:
            cross = (ana.get('topology') or {}).get('self_intersecting_faces')
        elif f[:-4] in lods_rec:
            cross = lods_rec[f[:-4]].get('crossing_faces')
        elif f == 'lod0.glb' and ana and not rec.get('lods', {}).get('lod0') and 'bake' in rec.get('steps', {}):
            # (LOD0 is the master once baked; an imported job's lod0.glb is the glb as imported until then)
            cross = (ana.get('topology') or {}).get('self_intersecting_faces')
        files[f] = file_report(os.path.join(job, f), cross)
    lods = [f for f in names if f.startswith('lod')]
    if len(lods) > 1 and '_mesh' in files[lods[0]]:
        Va, Fa = files[lods[0]]['_mesh']
        for f in lods[1:]:
            if '_mesh' in files[f]:
                p95, mx = deviation(Va, Fa, *files[f]['_mesh'])
                files[f]['D']['deviation_from_lod0_pct'] = dict(p95=p95, max=mx)
    for f in files.values():
        f.pop('_mesh', None)
    length = rec.get('length') if not rec.get('imported') else None
    out = dict(job=os.path.abspath(job), files=files,
               verdicts=verdicts(files, ana, os.path.exists(os.path.join(job, 'analysis', 'convex.glb'))
                                 or os.path.exists(os.path.join(job, 'convex.glb')), length),
               note='summary')
    json.dump(out, open(os.path.join(job, 'asset_check.json'), 'w'), indent=1, ensure_ascii=False)
    return out


def main():
    job = sys.argv[1]
    t = time.time()
    if '--analysis' in sys.argv:
        # (the web page's 형상 분석 button) the shape analysis first — its numbers are the physics and printing items'
        import subprocess
        subprocess.run([sys.executable, '-m', 'image_to_3d.output.shape_analysis', job, '--density',
                        sys.argv[sys.argv.index('--analysis') + 1]], check=True)
    r = check_job(job)
    vs = ', '.join(k + ' ' + v['verdict'] for k, v in r['verdicts'].items())
    print(f'[asset_check] {vs} — {len(r["files"])} glb ({time.time() - t:.0f} s) → {os.path.join(job, "asset_check.json")}',
          flush=True)


if __name__ == '__main__':
    main()
