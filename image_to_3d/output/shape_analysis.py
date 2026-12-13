"""Shape analysis (the web page's 「형상 분석」 tab): the geometry metadata of a finished job, from its FINAL mesh — the
same items however many views were drawn (user 10-16). (runtime/envs/main/bin/python)

usage: shape_analysis.py <job dir> [--density <kg/m³>, default 1000]
→ <job>/analysis/analysis.json, parts.glb (each part its colour), thickness.glb (thin red → thick blue),
  seen.glb (green: a drawn view sees it, orange: the generator guessed it), boundary.glb, difference.glb, convex.glb

Two groups of metadata a physics simulation reads, each made from the final mesh its own way (10-20 user — the mesh
is what is seen, the metadata what is computed with, and the two need not agree):
  mass      volume, mass, centre of mass, inertia: from the closed surface itself where it is closed (exactly — the
            divergence theorem), else from a voxel solid; with both, how far the voxels stand from the exact values
  boundary  collision and contact: convex pieces (CoACD), and how far that boundary stands from the visible surface —
            boundary.glb (the mesh translucent red, the pieces' edges blue, their corners yellow), difference.glb (the
            mesh coloured red where it sticks out of the boundary, blue where the boundary stands beyond it) and six
            walls (±X, ±Y, ±Z) touched by the boundary: how deep the visible mesh goes into each, or how far it floats

Every number is in metres in the delivered glb's frame (lod0.glb: Y up; generator (x, y, z) → (−x, y, −z) · mpu, mpu
= make_asset's metres per unit from --length). Items:
  parts       stage 6's part labels (s6/shape_parts.npz) carried to the final mesh by the nearest stage-6 vertex;
              without them, the connected pieces. Per part: box size, surface area, volume, centre of mass, inertia
              tensor about its own centre (and the whole's), for a uniform density (--density)
  volume      the closed solid filled on a voxel grid (ANA_GRID, default 160 along the longest side; a point is inside
              by its signed distance, ray-stab — a few open edges do not leak); each inside voxel belongs to the part
              of its nearest surface vertex
  contacts    pairs of parts whose voxels touch, with the touching area
  thickness   per vertex: the distance along the inward normal to the surface's other side (ray cast); per part its
              minimum, 5th percentile and median
  symmetry    the mirror plane x = 0 (make_asset's mirror axis): the share of the surface whose mirror lies within
              one voxel of the surface, and the mean distance
  topology    open edges (used by one face), non-manifold edges (three or more), self-intersections (an edge passing
              through a face not its own — edges cast as rays)
  seen        per face: which drawn views (views.json 'real') see it — rendered under each view's fitted camera; area
              share seen / guessed, per part too
  convex      (--convex) CoACD (MIT) on the mesh decimated to ANA_CONVEX_FACES (20,000): convex pieces for physics
"""
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from image_to_3d.output import glb_name

GRID = int(os.environ.get('ANA_GRID', '160'))
CONVEX_FACES = int(os.environ.get('ANA_CONVEX_FACES', '20000'))


def to_glb(P, mpu):
    """generator (x, y, z) → the delivered glb's frame (−x, y, −z), in metres (10-20: was (−x, z, y) — height and length
    swapped against lod0.glb, which is o_voxel's to_glb (x, z, −y) and then bake.py's ROT)."""
    P = np.asarray(P, np.float64)
    return np.stack([-P[:, 0], P[:, 1], -P[:, 2]], 1) * mpu


def palette(n):
    rng = np.random.default_rng(7)
    c = rng.uniform(60, 230, (max(n, 1), 3))
    return np.concatenate([c, np.full((len(c), 1), 255)], 1).astype(np.uint8)


def heat(t, lo, hi):
    """thin (red) → thick (blue)."""
    u = np.clip((t - lo) / max(hi - lo, 1e-9), 0, 1)
    c = np.stack([255 * (1 - u), 80 + 100 * (1 - abs(u - 0.5) * 2), 255 * u, np.full_like(u, 255)], 1)
    return np.where(np.isfinite(t)[:, None], c, [160, 160, 160, 255]).astype(np.uint8)


def save_glb(path, V, F, vcol=None, fcol=None):
    m = trimesh.Trimesh(V, F, process=False)
    if fcol is not None:
        m.visual = trimesh.visual.ColorVisuals(m, face_colors=fcol)
    elif vcol is not None:
        m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=vcol)
    m.export(path)
    glb_name.stamp(path)                                 # (12-13 user: the header names TrueShape3D)


def labels_of(job, rec, V):
    """Per final vertex: stage 6's part (nearest stage-6 vertex), or the connected piece."""
    sp, pt = os.path.join(job, 's6', 'shape_parts.npz'), os.path.join(job, 's6', 'shape.pt')
    if rec.get('mesh_in', '').endswith('shape.pt') and os.path.exists(sp) and os.path.exists(pt):
        s = torch.load(pt, weights_only=False)
        Vs = s['vertices'].float().numpy()
        lab = np.load(sp)['vpart'].astype(np.int64)
        if len(lab) == len(Vs):
            d, i = cKDTree(Vs).query(V, workers=-1)
            return lab[i], 'stage 6 parts'
    return None, 'connected pieces'


def exact_mass(V, F, mpu, density):
    """Volume, mass, centre of mass and inertia (about the centre of mass) from the closed surface itself — no voxel
    error: the mesh as delivered when it is closed, else after closing its holes; None when it stays open or its
    faces are not wound one way."""
    m = trimesh.Trimesh(to_glb(V, mpu), F, process=True)
    how = 'exact, closed mesh'
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
        how = 'exact, after closing its holes'
    if not (m.is_watertight and m.is_winding_consistent):
        return None
    if m.volume < 0:
        m.invert()
    m.density = density
    mp = m.mass_properties
    return dict(method=how, volume_m3=float(mp['volume']), mass_kg=float(mp['mass']),
                centre_of_mass=np.asarray(mp['center_mass']).round(5).tolist(),
                inertia_kg_m2=np.asarray(mp['inertia']).round(8).tolist())


def line_colour(path, rgba):
    """Give a glb's line primitives a material of this colour (trimesh writes them without one: white)."""
    import struct
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[12:16])[0]
    j = json.loads(b[20:20 + n])
    rest = b[20 + n:]
    j.setdefault('materials', []).append(dict(name='edges', pbrMetallicRoughness=dict(baseColorFactor=rgba, metallicFactor=0.0)))
    for m in j['meshes']:
        for p in m['primitives']:
            if p.get('mode', 4) in (1, 3):
                p['material'] = len(j['materials']) - 1
    js = json.dumps(j, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    out = b[:12] + struct.pack('<I', len(js)) + b'JSON' + js + rest
    open(path, 'wb').write(out[:8] + struct.pack('<I', len(out)) + out[12:])


def crossings(V, F, bvh, faces=None, edges=None):
    """Self-intersections: each edge cast from one end toward the other, its origin lifted off the surface by 1 % of
    its length along its two faces' mean normal (on the surface the ray only grazes its own faces), once outward and
    once inward; a hit short of the edge's length is a crossing when the edge's ends lie on opposite sides of the
    hit face's plane and the face holds neither end. bvh: image_to_3d.mesh.bvh.BVH of (V, F); faces (indices): only their edges
    cast — against every face; edges: (unique edges, each face edge's index into them), when called again on one F.
    → (the number of edges crossing a face, the set of faces crossing or crossed) — the analysis's count; solidify.py
    holds the closing's vertices by it (11-01)"""
    if edges is None:
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        edges = np.unique(e, axis=0, return_inverse=True)
    ue, inv = edges
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True).clip(1e-20)
    en = np.zeros((len(ue), 3))
    np.add.at(en, inv.ravel(), np.tile(fn, (3, 1)))
    en /= np.linalg.norm(en, axis=1, keepdims=True).clip(1e-20)
    tol = 1e-3 * float(np.median(np.linalg.norm(V[ue[:, 1]] - V[ue[:, 0]], axis=1)))
    cast = np.arange(len(ue)) if faces is None else np.unique(inv.reshape(3, -1)[:, faces])
    uc, en = ue[cast], en[cast]
    Ve = V[uc]
    Lh = np.linalg.norm(Ve[:, 1] - Ve[:, 0], axis=1)
    dirs = (Ve[:, 1] - Ve[:, 0]) / Lh.clip(1e-20)[:, None]
    bad = []
    for sgn in (1.0, -1.0):
        o = Ve[:, 0] + en * (sgn * 0.01 * Lh)[:, None]
        _, fid, dep = bvh.ray_trace(torch.tensor(o, dtype=torch.float32, device='cuda'), torch.tensor(dirs, dtype=torch.float32, device='cuda'))
        fid, dep = fid.cpu().numpy(), dep.cpu().numpy()
        ti = np.nonzero((fid >= 0) & (dep < Lh))[0]
        fi = fid[ti]
        T = V[F[fi]]
        nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True).clip(1e-20)
        sa = np.einsum('ij,ij->i', Ve[ti, 0] - T[:, 0], nrm)
        sb = np.einsum('ij,ij->i', Ve[ti, 1] - T[:, 0], nrm)
        own = (F[fi] == uc[ti, 0:1]).any(1) | (F[fi] == uc[ti, 1:2]).any(1)
        cross = ~own & (sa * sb < 0) & (np.minimum(np.abs(sa), np.abs(sb)) > tol)
        # and the segment's point on that plane inside the triangle (barycentric, strictly)
        q = Ve[ti, 0] + (sa / np.where(sa - sb == 0, 1, sa - sb))[:, None] * (Ve[ti, 1] - Ve[ti, 0])
        v0, v1, v2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], q - T[:, 0]
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.where(d00 * d11 - d01 * d01 == 0, 1, d00 * d11 - d01 * d01)
        bv, bw = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
        cross &= (bv > 1e-6) & (bw > 1e-6) & (bv + bw < 1 - 1e-6)
        bad += [(int(e_), int(f_)) for e_, f_ in zip(cast[ti[cross]], fi[cross])]
    bad_e = np.unique([e_ for e_, _ in bad]).astype(np.int64) if bad else np.zeros(0, np.int64)
    edge_face = np.tile(np.arange(len(F)), 3)                    # (e's rows are the faces' three edges in turn)
    bad_f = {f_ for _, f_ in bad} | set(edge_face[np.isin(inv.ravel(), bad_e)].tolist())
    return len({e_ for e_, _ in bad}), bad_f


def hull_sd(Q, hulls):
    """Each point's signed distance to the union of the convex pieces: < 0 inside (its depth below the nearest face
    plane of the piece holding it deepest), > 0 outside (the largest face-plane distance of the nearest piece — a
    lower bound of the true distance)."""
    from scipy.spatial import ConvexHull
    q = torch.tensor(Q, dtype=torch.float32, device='cuda')
    best = torch.full((len(Q),), float('inf'), device='cuda')
    for hv, _ in hulls:
        eq = torch.tensor(ConvexHull(hv).equations, dtype=torch.float32, device='cuda')    # n·x + d ≤ 0 inside
        for s in range(0, len(Q), 500_000):
            best[s:s + 500_000] = torch.minimum(best[s:s + 500_000], (q[s:s + 500_000] @ eq[:, :3].T + eq[:, 3]).max(1).values)
    return best.cpu().numpy().astype(np.float64)


def main():
    job = sys.argv[1]
    density = float(sys.argv[sys.argv.index('--density') + 1]) if '--density' in sys.argv else 1000.0
    t0 = time.time()
    rec = json.load(open(os.path.join(job, 'make_asset.json')))
    mpu = float(rec.get('mpu', 1.0))
    mesh = trimesh.load(os.path.join(job, 'final.ply'), process=False)
    V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    out_dir = os.path.join(job, 'analysis')
    os.makedirs(out_dir, exist_ok=True)
    import cumesh
    from image_to_3d.mesh.bvh import BVH
    Vt = torch.tensor(V, dtype=torch.float32, device='cuda')
    Ft = torch.tensor(F, dtype=torch.int32, device='cuda')
    bvh = BVH(Vt, Ft)
    res = dict(job=os.path.abspath(job), units='metres, the delivered glb frame (Y up)', metres_per_unit=mpu,
               density_kg_m3=density, faces=int(len(F)), vertices=int(len(V)))

    # parts
    vlab, how = labels_of(job, rec, V)
    if vlab is None:
        vlab = trimesh.graph.connected_component_labels(mesh.edges, node_count=len(V)).astype(np.int64)
    ids, vlab = np.unique(vlab, return_inverse=True)
    flab = vlab[F[:, 0]]
    npart = len(ids)
    res['parts_from'] = how

    # topology
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    res['topology'] = dict(edges=int(len(ue)), open_edges=int((cnt == 1).sum()), non_manifold_edges=int((cnt > 2).sum()),
                           watertight=bool((cnt == 2).all()))
    n_bad_e, bad_f = crossings(V, F, bvh)
    res['topology']['self_intersecting_edges'] = n_bad_e
    res['topology']['self_intersecting_faces'] = int(len(bad_f))

    # solid on a voxel grid
    lo, hi = V.min(0), V.max(0)
    h = (hi - lo).max() / GRID
    n = np.maximum(1, np.ceil((hi - lo) / h).astype(int)) + 2
    g0 = lo - h
    idx = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3)
    P = g0 + (idx + 0.5) * h
    inside = np.zeros(len(P), bool)
    # (12-02, the known-shape check: a box open on top — the whole exact after closing its holes, 1 m³, its parts'
    # voxels empty through the hole, 0.004 kg) an open mesh's voxel solid from the mesh its holes closed, as the exact
    # mass reads it, when that closes it
    bvh_in = bvh
    if not res['topology']['watertight']:
        mc = trimesh.Trimesh(V, F, process=True)
        trimesh.repair.fill_holes(mc)
        if mc.is_watertight:
            bvh_in = BVH(torch.tensor(np.asarray(mc.vertices), dtype=torch.float32, device='cuda'),
                         torch.tensor(np.asarray(mc.faces), dtype=torch.int32, device='cuda'))
            res['voxel_solid_from'] = 'the mesh with its holes closed'
    for s in range(0, len(P), 2_000_000):
        sd = bvh_in.signed_distance(torch.tensor(P[s:s + 2_000_000], dtype=torch.float32, device='cuda'), mode='raystab')[0]
        inside[s:s + 2_000_000] = (sd < 0).cpu().numpy()
    Pin = P[inside]
    _, near = cKDTree(V).query(Pin, workers=-1)
    plab = vlab[near]
    vox_m = h * mpu
    Pg = to_glb(Pin, mpu)
    vol = vox_m ** 3
    total_vol = float(len(Pin) * vol)
    com_all = Pg.mean(0) if len(Pg) else np.zeros(3)

    def inertia(Q, c, m_each):
        r = Q - c
        x, y, z = r[:, 0], r[:, 1], r[:, 2]
        I = np.array([[np.sum(y * y + z * z), -np.sum(x * y), -np.sum(x * z)],
                      [-np.sum(x * y), np.sum(x * x + z * z), -np.sum(y * z)],
                      [-np.sum(x * z), -np.sum(y * z), np.sum(x * x + y * y)]]) * m_each
        I += np.eye(3) * m_each * len(Q) * vox_m ** 2 / 6       # each voxel's own (a cube's) share
        return I
    voxel = dict(method=f'voxel solid, {vox_m:.4g} m cells', volume_m3=total_vol, mass_kg=total_vol * density,
                 centre_of_mass=com_all.round(5).tolist(),
                 inertia_kg_m2=inertia(Pg, com_all, vol * density).round(8).tolist() if len(Pg) else None)
    # (the surface integral counts a region where the surface crosses itself twice: exact only without such crossings)
    exact = exact_mass(V, F, mpu, density) if not res['topology']['self_intersecting_faces'] else None
    res['whole'] = dict(exact or voxel, voxel_m=vox_m, box_size=(to_glb(V, mpu).max(0) - to_glb(V, mpu).min(0)).round(5).tolist())
    res['mass'] = dict(method=(exact or voxel)['method'], voxel=voxel, exact=exact, parts_by='voxel solid (each cell to '
                       'the part of its nearest surface vertex)')
    if exact:
        res['mass']['voxel_vs_exact'] = dict(
            volume_share=float(total_vol / exact['volume_m3'] - 1),
            centre_of_mass_shift_m=float(np.linalg.norm(np.subtract(voxel['centre_of_mass'], exact['centre_of_mass']))))

    eps = 1e-6
    # thickness: from each vertex along the inward normal
    vn = torch.tensor(np.asarray(mesh.vertex_normals), dtype=torch.float32, device='cuda')
    vn = torch.nn.functional.normalize(vn, dim=1)
    _, tf, td = bvh.ray_trace(Vt - vn * eps, -vn)
    thick = np.where(tf.cpu().numpy() >= 0, td.cpu().numpy(), np.nan) * mpu

    # symmetry about x = 0
    samp, sf = trimesh.sample.sample_surface(mesh, 200000, seed=1)
    mir = samp * np.array([-1.0, 1.0, 1.0])
    md = bvh.unsigned_distance(torch.tensor(mir, dtype=torch.float32, device='cuda'))[0].cpu().numpy()
    res['symmetry'] = dict(plane='x = 0 (generator) — the glb\'s YZ plane', share_within_1_voxel=float((md <= h).mean()),
                           mean_distance_m=float(md.mean() * mpu))

    # seen by the drawn views
    seen = np.zeros(len(F), np.int32)
    seen_by = {}
    vd = os.path.join(job, rec.get('views_dir', 'views'))
    try:
        from image_to_3d.repair import zoom_check as ZC
        tj = json.load(open(os.path.join(vd, 'transforms.json')))
        real = json.load(open(os.path.join(vd, 'views.json'))).get('real') or [f['file_path'] for f in tj['frames']]
        for fr in tj['frames']:
            if fr['file_path'] not in real:
                continue
            # each vertex against the view's depth buffer (texture_color.project's test) — at 1024² many of the
            # final mesh's faces are under a pixel and a face-id image misses them
            c2w = np.array(fr['transform_matrix'])
            S = 1024
            tri, dep, _ = ZC.render(V, F, c2w, tj['camera_angle_x'], S)
            W_ = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)
            w2c = np.linalg.inv(c2w)
            cc = W_ @ w2c[:3, :3].T + w2c[:3, 3]
            w = -cc[:, 2]
            f_ = 1.0 / np.tan(tj['camera_angle_x'] / 2)
            col, row = (f_ * cc[:, 0] / w + 1) / 2 * S, (1 - f_ * cc[:, 1] / w) / 2 * S
            ci, ri = np.clip(col.astype(int), 0, S - 1), np.clip(row.astype(int), 0, S - 1)
            vv = (tri[ri, ci] >= 0) & (np.abs(w - dep[ri, ci]) <= 2.0 / S)
            fv = vv[F].sum(1) >= 2
            seen[fv] += 1
            seen_by[fr['file_path']] = int(fv.sum())
    except Exception as ex:  # noqa: BLE001
        res['seen_error'] = repr(ex)[:200]
    area = mesh.area_faces * mpu ** 2
    res['seen'] = dict(views=seen_by, area_share_seen=float(area[seen > 0].sum() / area.sum()),
                       area_share_guessed=float(area[seen == 0].sum() / area.sum()))

    # per part
    Vg = to_glb(V, mpu)
    parts = []
    for k in range(npart):
        vm, fm, pm = vlab == k, flab == k, plab == k
        if not fm.any():
            continue
        Q = Pg[pm]
        c = Q.mean(0) if len(Q) else Vg[vm].mean(0)
        t = thick[vm]
        t = t[np.isfinite(t)]
        parts.append(dict(part=int(ids[k]), faces=int(fm.sum()), box_min=Vg[vm].min(0).round(5).tolist(),
                          box_size=(Vg[vm].max(0) - Vg[vm].min(0)).round(5).tolist(),
                          surface_area_m2=float(area[fm].sum()), volume_m3=float(len(Q) * vol), mass_kg=float(len(Q) * vol * density),
                          centre_of_mass=c.round(5).tolist(),
                          inertia_kg_m2=inertia(Q, c, vol * density).round(8).tolist() if len(Q) else None,
                          thickness_m=dict(min=float(t.min()), p5=float(np.percentile(t, 5)), median=float(np.median(t))) if len(t) else None,
                          seen_share=float(area[fm & (seen > 0)].sum() / max(area[fm].sum(), 1e-12))))
    res['parts'] = parts

    # contacts: neighbouring inside voxels of two parts
    grid = -np.ones(n, np.int64)
    gi = idx[inside]
    grid[gi[:, 0], gi[:, 1], gi[:, 2]] = plab
    pairs = {}
    for ax in range(3):
        A = np.take(grid, np.arange(n[ax] - 1), axis=ax)
        B = np.take(grid, np.arange(1, n[ax]), axis=ax)
        m = (A >= 0) & (B >= 0) & (A != B)
        for x, y in zip(A[m], B[m]):
            key = (int(min(x, y)), int(max(x, y)))
            pairs[key] = pairs.get(key, 0) + 1
    # (12-02, the known-shape check: a 0.5 m cube on a 1 m cube read 2.3 m², finely meshed 14.5 m², for 0.25 m²) the
    # interface the nearest-vertex labels draw through the solid, counted in voxel faces — not the touching area
    res['contacts_note'] = 'approximate: voxel faces between parts labelled by the nearest surface vertex'
    res['contacts'] = [dict(parts=[int(ids[a_]), int(ids[b_])], area_m2=float(c_ * vox_m ** 2)) for (a_, b_), c_ in
                       sorted(pairs.items(), key=lambda t: -t[1])]

    # coloured meshes
    Fg = F
    save_glb(os.path.join(out_dir, 'parts.glb'), Vg, Fg, fcol=palette(npart)[flab])
    tv = thick.copy()
    fin = tv[np.isfinite(tv)]
    save_glb(os.path.join(out_dir, 'thickness.glb'), Vg, Fg,
             vcol=heat(tv, *(np.percentile(fin, [2, 98]) if len(fin) else (0, 1))))
    sc = np.where(seen[:, None] > 0, [60, 180, 80, 255], [235, 140, 40, 255]).astype(np.uint8)
    save_glb(os.path.join(out_dir, 'seen.glb'), Vg, Fg, fcol=sc)
    res['thickness_range_m'] = [float(np.percentile(fin, 2)), float(np.percentile(fin, 98))] if len(fin) else None

    # the physical boundary: convex pieces (CoACD, MIT) of the mesh decimated to ANA_CONVEX_FACES
    import coacd
    coacd.set_log_level('error')
    tc = time.time()
    lowm = mesh.simplify_quadric_decimation(face_count=min(CONVEX_FACES, len(F)))
    thr = float(os.environ.get('ANA_CONVEX_THRESHOLD', '0.05'))
    hulls = [(np.asarray(hv, np.float64), np.asarray(hf)) for hv, hf in
             coacd.run_coacd(coacd.Mesh(to_glb(lowm.vertices, mpu), np.asarray(lowm.faces)), threshold=thr)]
    sc_ = trimesh.Scene()
    col = palette(len(hulls))
    for i, (hv, hf) in enumerate(hulls):
        hm = trimesh.Trimesh(hv, hf, process=False)
        hm.visual = trimesh.visual.ColorVisuals(hm, face_colors=np.tile(col[i], (len(hf), 1)))
        sc_.add_geometry(hm, geom_name=f'convex_{i:03d}')
    sc_.export(os.path.join(out_dir, 'convex.glb'))
    glb_name.stamp(os.path.join(out_dir, 'convex.glb'))
    # the visible surface against it: each vertex's signed distance (> 0: the mesh sticks out of the boundary — into
    # whatever the boundary touches; < 0: the boundary stands beyond the mesh — a gap, the object seen floating) …
    sd = hull_sd(Vg, hulls)
    # … and the boundary's own surface against the mesh (a filled hollow stands off the mesh though the mesh is inside)
    hs = np.concatenate([trimesh.sample.sample_surface(trimesh.Trimesh(hv, hf, process=False), max(200, int(
        60000 * trimesh.Trimesh(hv, hf, process=False).area / max(sum(trimesh.Trimesh(a, b, process=False).area
                                                                     for a, b in hulls), 1e-12))), seed=2)[0]
                         for hv, hf in hulls])
    hs_gen = np.stack([-hs[:, 0], hs[:, 1], -hs[:, 2]], 1) / mpu
    off = bvh.unsigned_distance(torch.tensor(hs_gen, dtype=torch.float32, device='cuda'))[0].cpu().numpy() * mpu
    Hv = np.concatenate([hv for hv, _ in hulls])
    walls = {}
    for name, ax, sg in (('+X', 0, 1), ('-X', 0, -1), ('+Y', 1, 1), ('-Y', 1, -1), ('+Z', 2, 1), ('-Z', 2, -1)):
        walls[name] = float(sg * Vg[:, ax].max() if sg > 0 else -Vg[:, ax].min()) - float(sg * Hv[:, ax].max() if sg > 0 else -Hv[:, ax].min())
    out_ = sd > 0
    q = lambda a: dict(p95=float(np.percentile(a, 95)), max=float(a.max())) if len(a) else dict(p95=0.0, max=0.0)
    res['boundary'] = dict(
        method=f'convex decomposition (CoACD, threshold {thr}) of the mesh at {len(lowm.faces):,} faces', pieces=len(hulls),
        hull_vertices=int(len(Hv)), seconds=round(time.time() - tc, 1),
        mesh_outside_share=float(out_.mean()), mesh_sticks_out_m=q(sd[out_]), boundary_beyond_mesh_m=q(-sd[~out_]),
        boundary_surface_off_mesh_m=dict(mean=float(off.mean()), **q(off)),
        walls_m=walls, walls_note='> 0: the visible mesh goes this deep into a wall the boundary touches, < 0: it floats this far')
    # boundary.glb: the mesh translucent red, the pieces' edges blue, their corners yellow
    disp = mesh.simplify_quadric_decimation(face_count=min(150000, len(F)))
    vis = trimesh.Trimesh(to_glb(disp.vertices, mpu), disp.faces, process=False)
    vis.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        name='mesh', baseColorFactor=[235, 70, 70, 80], alphaMode='BLEND', doubleSided=True, metallicFactor=0.0))
    bsc = trimesh.Scene()
    bsc.add_geometry(vis, geom_name='mesh')
    diag = float(np.linalg.norm(Vg.max(0) - Vg.min(0)))
    edges = []
    for hv, hf in hulls:
        hm = trimesh.Trimesh(hv, hf, process=True)
        # the piece's real edges: between faces not in one plane (a hull's flat faces come triangulated)
        fe = hm.face_adjacency_edges[hm.face_adjacency_angles > np.radians(1)]
        edges.append(hm.vertices[fe])
    seg = np.concatenate(edges) if edges else np.zeros((0, 2, 3))
    if len(seg):
        path = trimesh.load_path(seg)
        path.colors = np.tile([40, 90, 230, 255], (len(path.entities), 1))
        bsc.add_geometry(path, geom_name='edges')
    dot = trimesh.creation.icosphere(subdivisions=0, radius=0.005 * diag)
    corners = np.unique(np.round(Hv, 6), axis=0)
    dots = trimesh.Trimesh(np.concatenate([dot.vertices + c for c in corners]),
                           np.concatenate([dot.faces + i * len(dot.vertices) for i in range(len(corners))]), process=False)
    dots.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        name='corners', baseColorFactor=[250, 195, 20, 255], metallicFactor=0.0))
    bsc.add_geometry(dots, geom_name='corners')
    bsc.export(os.path.join(out_dir, 'boundary.glb'))
    glb_name.stamp(os.path.join(out_dir, 'boundary.glb'))
    line_colour(os.path.join(out_dir, 'boundary.glb'), [0.16, 0.35, 0.9, 1.0])
    # difference.glb: the mesh coloured by that signed distance (red out, blue in, white on the boundary)
    lim = max(float(np.percentile(np.abs(sd), 98)), 1e-9)
    u = np.clip(sd / lim, -1, 1)
    dcol = np.stack([255 * np.where(u > 0, 1, 1 + u), 255 * (1 - np.abs(u)), 255 * np.where(u < 0, 1, 1 - u),
                     np.full_like(u, 255)], 1).astype(np.uint8)
    save_glb(os.path.join(out_dir, 'difference.glb'), Vg, F, vcol=dcol)
    res['boundary']['difference_range_m'] = lim
    # the mass group's own pictures (10-20 user: one button per item, its 3D view and its numbers alone)
    #  volume.glb  the visible mesh translucent red, the voxel solid the volume is computed from blue (its surface)
    #  mass.glb    each part coloured by its mass (light → heavy)
    #  com.glb     the mesh translucent, the whole's centre of mass (red) and each part's (its colour), a line to the ground
    from skimage import measure
    occ = np.zeros(n, bool)
    occ[gi[:, 0], gi[:, 1], gi[:, 2]] = True
    vsc = trimesh.Scene()
    ghost = trimesh.Trimesh(vis.vertices, vis.faces, process=False)
    ghost.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        name='mesh', baseColorFactor=[235, 70, 70, 70], alphaMode='BLEND', doubleSided=True, metallicFactor=0.0))
    vsc.add_geometry(ghost, geom_name='mesh')
    if occ.any():
        mv, mf, _, _ = measure.marching_cubes(np.pad(occ, 1).astype(np.float32), 0.5)
        vox = trimesh.Trimesh(to_glb(g0 + (mv - 1 + 0.5) * h, mpu), mf, process=False)
        if len(vox.faces) > 150000:
            vox = vox.simplify_quadric_decimation(face_count=150000)
        vox.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name='voxels', baseColorFactor=[70, 120, 235, 255], metallicFactor=0.0, roughnessFactor=0.8, doubleSided=True))
        vsc.add_geometry(vox, geom_name='voxels')
    vsc.export(os.path.join(out_dir, 'volume.glb'))
    glb_name.stamp(os.path.join(out_dir, 'volume.glb'))
    pm_ = {p['part']: p['mass_kg'] for p in parts}
    mk = np.array([pm_.get(int(ids[k]), 0.0) for k in range(npart)])
    save_glb(os.path.join(out_dir, 'mass.glb'), Vg, F, fcol=heat(mk[flab], float(mk.min()), float(mk.max()))[:, [2, 1, 0, 3]])
    csc = trimesh.Scene()
    csc.add_geometry(ghost.copy(), geom_name='mesh')
    ball = lambda c, r, rgba, name: csc.add_geometry(
        trimesh.Trimesh(trimesh.creation.icosphere(subdivisions=2, radius=r).vertices + np.asarray(c),
                        trimesh.creation.icosphere(subdivisions=2).faces, process=False,
                        visual=trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
                            name=name, baseColorFactor=rgba, metallicFactor=0.0))), geom_name=name)
    pal = palette(npart)
    for k, p in enumerate(parts):
        ball(p['centre_of_mass'], 0.008 * diag, [int(x) for x in pal[k % len(pal)]], f'part_{p["part"]}')
    c0 = np.asarray(res['whole']['centre_of_mass'], float)
    ball(c0, 0.018 * diag, [230, 30, 30, 255], 'whole')
    csc.add_geometry(trimesh.load_path(np.array([[c0, [c0[0], float(Vg[:, 1].min()), c0[2]]]])), geom_name='to_ground')
    csc.export(os.path.join(out_dir, 'com.glb'))
    glb_name.stamp(os.path.join(out_dir, 'com.glb'))
    line_colour(os.path.join(out_dir, 'com.glb'), [0.9, 0.12, 0.12, 1.0])
    res['files'] = sorted(f for f in os.listdir(out_dir) if f.endswith('.glb'))
    res['seconds'] = round(time.time() - t0, 1)
    json.dump(res, open(os.path.join(out_dir, 'analysis.json'), 'w'), indent=1, ensure_ascii=False)
    tp = res['topology']
    print(f'[analysis] {npart} parts ({how}); volume {total_vol:.4g} m³; open edges {tp["open_edges"]}, non-manifold '
          f'{tp["non_manifold_edges"]}, self-intersecting faces {tp["self_intersecting_faces"]}; symmetric '
          f'{res["symmetry"]["share_within_1_voxel"]:.1%}; seen {res["seen"]["area_share_seen"]:.1%} '
          f'({res["seconds"]} s) → {out_dir}', flush=True)


if __name__ == '__main__':
    main()
