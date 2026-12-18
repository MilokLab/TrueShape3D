"""The closed surface made the delivered mesh, one role per step (10-29 user: the order settled; the face count search,
the dense surface's own smoothing and the planar merge taken out). No learned component (runtime/envs/main/bin/python).

usage: post_mesh.py <dense.ply> <out dir> <voxel>
       post_mesh.py --guard <lod.ply> <out.ply> <voxel>   a LOD's reduction checked (guard(); make_asset's bake and lod)
       post_mesh.py --untangle <mesh.ply> <voxel> <record.json>   the delivered mesh's crossings undone in place (make_asset's lines step, last)
  → <out>/smooth.ply (step 2: the normal map's source), <out>/hull.ply (step 3: the mesh Blender finishes),
    <out>/post_mesh.json

  (11-01 user: no asset passed a mesh check) the closing's surface is a closed 2-manifold; each step below keeps it
  one — the reductions' flat shells taken out after them
  1 even     CuMesh's GPU reduction (edge-length and skinny-triangle terms): even, well-shaped triangles, as many as
             give edges of about POST_EDGE (2.8) voxels over the surface's area; the flat shells it leaves taken out
             — the normal map's surface, and its face count the delivered mesh's
  2 smooth   rolling guidance normal filtering over POST_SIGMA (2.5) voxels, vertices held to 3 voxels (10-29 user:
             at 3 a car's roof and rear window creases, a few degrees, faded); since 11-13 (user, POST_DETAIL, default
             1) only where every drawing that sees the place shows it plain over a wide reach — a grille's folds were
             smoothed away with the rest (mesh/detail_weight.py; the views dir as POST_VIEWS, make_asset passes it)
             (surface_denoise.py): the generator's stair and wobble eased, folds kept; a vertex whose move makes
             its faces cross others put back → smooth.ply
  3 reduce   (12-19 user, in place of 11-28's repair + adaptive remeshing and its curvature error PMP_ERR) the dense
             surface itself reduced to step 1's face count by mesh/reduce.py (runtime/bin/pmp_reduce, built by
             setup/install.sh): triangles gathered where it bends, long along the grain where it does not, the +X half
             mirrored when the object is (POST_SYM); its flat shells taken out, its crossings untangled (a crossing
             face's vertices to their neighbours' mean, within 3 voxels). Without the program the smoothed even mesh,
             repaired, instead (said in the record)
The stair and the wobble come from the generator (its grid, its stage 4–6 shape); none of these steps makes them.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh

from image_to_3d.mesh import reduce as R
from image_to_3d.mesh import surface_denoise as SD

EDGE = float(os.environ.get('POST_EDGE', '2.8'))
SIGMA = float(os.environ.get('POST_SIGMA', '2.5'))
def one_place_faces(F):
    """The faces whose three vertices are three (after merging by place) — a sliver of tiny area is a face still: taking
    it out opened the surface (11-01, a LOD of the wrecking ball: trimesh's nondegenerate_faces took one, 3 edges open)."""
    F = np.asarray(F)
    return (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])


def apart_coincident(V, F, share=0.1):
    """Vertices of different index on one place, each moved a share of the way to its own faces' mean centre → (V, n).
    (11-01: CuMesh's non-manifold repair splits an edge's vertex into copies left on one place — by index a manifold,
    by position, as a mesh check and Blender's merge by distance read it, not: the Untitled glb's hull kept one such
    edge, Blender's merge made it 1 open and 3 non-manifold edges. 0.1 of the faces' reach is ~1e-4 of the unit cube
    at our edges, above Blender's 1e-5 merge.)"""
    V = np.array(V, np.float64)
    F = np.asarray(F)
    used = np.unique(F)
    q = np.round(V[used] / max(float(np.ptp(V, 0).max()), 1e-12) * 1e7).astype(np.int64)
    _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    dup = used[cnt[inv.ravel()] > 1]
    # (12-19) and those closer than Blender's merge (1e-5, in the mesh's units) without being on one place: the
    # reduction keeps the dense surface's own vertices, and the closing can leave two within it (the sedan: 14 pairs —
    # Blender's merge then took 26 faces out and opened the mesh)
    from scipy.spatial import cKDTree
    pr = cKDTree(V[used]).query_pairs(2e-5, output_type='ndarray')
    if len(pr):
        dup = np.union1d(dup, used[pr.ravel()])
    if not len(dup):
        return V, 0
    C = V[F].mean(1)
    acc = np.zeros_like(V)
    n = np.zeros(len(V))
    np.add.at(acc, F.ravel(), np.repeat(C, 3, axis=0))
    np.add.at(n, F.ravel(), 1)
    V[dup] += share * (acc[dup] / n[dup, None] - V[dup])
    return V, int(len(dup))


def drop_flat_shells(V, F, voxel):
    """Shells enclosing less than a voxel's volume taken out. The closing makes solids a voxel thick at least; the
    reductions leave two-face "pillows" — two triangles on the same three places, on their own vertices over the
    surface (the wrecking ball: fast-simplification 29 and 3 of 4–6 faces, CuMesh 10): every one a duplicate face, and its
    edges non-manifold wherever the surface is read by position. → (V, F, shells dropped)"""
    lab = trimesh.graph.connected_component_labels(trimesh.Trimesh(V, F, process=False).face_adjacency, node_count=len(F))
    a, b, c = (np.asarray(V, np.float64)[F[:, k]] for k in range(3))
    vol = np.bincount(lab, np.einsum('ij,ij->i', a, np.cross(b, c)) / 6)
    keep = np.abs(vol)[lab] >= voxel ** 3
    used = np.unique(F[keep])
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F[keep]].astype(F.dtype), int((np.abs(vol) < voxel ** 3).sum())


def uncrossed(V0, V1, F, voxel):
    """V1 (a step's move of V0) with the vertices of faces it makes cross others put back where they were in V0 —
    the closing's rule (solidify.py: free unless its faces cross; the analysis's test). → (V, vertices put back)"""
    import cumesh
    from image_to_3d.mesh.bvh import BVH
    from scipy.spatial import cKDTree
    from image_to_3d.output.shape_analysis import crossings
    V, F = np.array(V1, np.float64), np.asarray(F)
    Ft = torch.tensor(F, dtype=torch.int32, device='cuda')
    edges = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0, return_inverse=True)
    back, near = np.zeros(len(V), bool), None
    for _ in range(6):
        _, bad = crossings(V, F, BVH(torch.tensor(V, dtype=torch.float32, device='cuda'), Ft), near, edges)
        vs = np.unique(F[sorted(bad)]) if bad else np.zeros(0, np.int64)
        vs = vs[~back[vs]]
        if not len(vs):
            break
        back[vs] = True
        V[vs] = np.asarray(V0, np.float64)[vs]
        near = np.nonzero(cKDTree(V[vs]).query(V[F].mean(1), distance_upper_bound=3 * voxel)[0] < np.inf)[0]
    return V, int(back.sum())


def untangled(V, F, voxel, rounds=12, max_voxels=3.0):
    """The remesher's crossings undone where they are (11-01: the wrecking ball's remeshed surface crossed itself at 452
    faces, 7 before — two in three pairs a vertex's own fan laid over itself, not turned over; the rest across a thin
    part): a crossing face's vertices moved to their neighbours' mean, again where it still crosses, each at most
    max_voxels from where the remesher put it (the smoothing's hold). Nothing to put them back to — the remesher made
    them. Kept only when fewer faces cross after it (a LOD of 5,000 faces: its crossings are its own coarseness, and
    the moves made more). → (V, vertices moved, faces still crossing)"""
    import cumesh
    from image_to_3d.mesh.bvh import BVH
    from scipy.spatial import cKDTree
    from image_to_3d.output.shape_analysis import crossings
    V, F = np.array(V, np.float64), np.asarray(F)
    V0 = V.copy()
    Ft = torch.tensor(F, dtype=torch.int32, device='cuda')
    edges = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0, return_inverse=True)
    E = edges[0]
    deg = np.bincount(E.ravel(), minlength=len(V)).astype(np.float64)
    moved, near, bad, first = np.zeros(len(V), bool), None, set(), None
    for _ in range(rounds):
        _, bad = crossings(V, F, BVH(torch.tensor(V, dtype=torch.float32, device='cuda'), Ft), near, edges)
        first = len(bad) if first is None else first
        if not bad:
            break
        vs = np.unique(F[sorted(bad)])
        mean = np.zeros_like(V)
        np.add.at(mean, E[:, 0], V[E[:, 1]])
        np.add.at(mean, E[:, 1], V[E[:, 0]])
        d = mean[vs] / deg[vs, None] - V0[vs]
        n = np.linalg.norm(d, axis=1, keepdims=True)
        V[vs] = V0[vs] + d * np.minimum(1.0, max_voxels * voxel / np.maximum(n, 1e-12))
        moved[vs] = True
        near = np.nonzero(cKDTree(V[vs]).query(V[F].mean(1), distance_upper_bound=3 * voxel)[0] < np.inf)[0]
    if near is not None and bad:          # (the last count over the whole surface)
        _, bad = crossings(V, F, BVH(torch.tensor(V, dtype=torch.float32, device='cuda'), Ft), None, edges)
    if len(bad) > first:
        return V0, 0, first
    return V, int(moved.sum()), len(bad)


def drop_fins(F):
    """Faces hanging off the surface by a fold: one edge of the face open (on it alone), every other edge of it shared
    by three faces or more. Taken out, its open edge goes and each non-manifold edge falls back toward two faces; no
    edge opens. (11-19: the red supercar's LOD1 out of Blender's decimation held one such face — 1 open edge, 2
    non-manifold — and its bake's hole filling (CuMesh fill_holes, inside o_voxel's to_glb) launched a kernel over zero
    joined boundary edges: CUDA error 9.) Again until none is left. → (F, faces dropped)"""
    F = np.asarray(F)
    dropped = 0
    for _ in range(8):
        E = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=2)          # (F, 3, 2)
        _, inv, cnt = np.unique(E.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True)
        use = cnt[inv.ravel()].reshape(-1, 3)
        fin = ((use == 1).sum(1) == 1) & np.all((use == 1) | (use > 2), axis=1)
        if not fin.any():
            break
        F = F[~fin]
        dropped += int(fin.sum())
    return F, dropped


def close_holes(V, F):
    """Every hole left closed (11-28: the closing's surface is closed; after the reduction's non-manifold repair 1 to 5
    small loops of 3–8 edges stayed open on 8 of 28 test runs — shape.glb then not watertight). A loop of three edges
    takes one face, a longer one a fan from a new vertex at its mean, the faces turned against the loop's own faces; a
    loop that is one face's own three edges (a face touching the rest at its corners only) takes that face out. A loop
    that passes a vertex twice is left as it is. → (V, F, loops closed, loops left)"""
    V, F = np.asarray(V, np.float64), np.asarray(F)
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(he, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    open_he = he[cnt[inv.ravel()] == 1]
    if not len(open_he):
        return V, F, 0, 0
    nxt = {}
    pinched = set()
    for a, b in open_he.tolist():
        if a in nxt:
            pinched.add(a)
        nxt[a] = b
    tri_at = {tuple(sorted(f)): i for i, f in enumerate(F.tolist())}
    newV, newF, done, left, seen, drop = [], [], 0, 0, set(), []
    for s in list(nxt):
        if s in seen:
            continue
        loop, x, ok = [], s, True
        while x not in seen:
            seen.add(x)
            loop.append(x)
            if x in pinched or x not in nxt:
                ok = False
                break
            x = nxt[x]
        if not ok or x != s or len(loop) < 3:
            left += 1
            continue
        # the loop's half-edges run a→b inside existing faces; the new faces run b→a
        if len(loop) == 3 and tuple(sorted(loop)) in tri_at:
            drop.append(tri_at[tuple(sorted(loop))])        # (a face alone on its three edges: taken out, not doubled)
        elif len(loop) == 3:
            newF.append([loop[0], loop[2], loop[1]])
        else:
            c = len(V) + len(newV)
            newV.append(V[loop].mean(0))
            for k in range(len(loop)):
                newF.append([c, loop[(k + 1) % len(loop)], loop[k]])
        done += 1
    if drop:
        F = np.delete(F, drop, axis=0)
    if newV:
        V = np.concatenate([V, np.array(newV)])
    if newF:
        F = np.concatenate([F, np.array(newF, F.dtype)])
    return V, F, done, left


def final_untangle(path, voxel, rec_path):
    """The delivered mesh's crossings undone in place (11-28: hull.ply is untangled here, but stage 6's moves and the
    lines step's pulls crossed faces again — the crane 14 → 56, the biplane 0 → 125 — and the 3D-print check failed on
    23 of 28 runs; untangled after them: 56 → 4, 125 → 0). Its other data (vertex colours) kept. → record at rec_path"""
    m = trimesh.load(path, process=False, force='mesh')
    t = time.time()
    V, moved, left = untangled(np.asarray(m.vertices, np.float64), np.asarray(m.faces), voxel)
    if moved:
        m.vertices = V
        m.export(path)
    rec = dict(untangled=moved, still_crossing=left, seconds=round(time.time() - t, 1))
    json.dump(rec, open(rec_path, 'w'), indent=1)
    print(f'[post_mesh] the delivered mesh untangled: {json.dumps(rec)}', flush=True)
    return rec


def guard(src, out, voxel):
    """A LOD's reduction kept as the master is (11-01 user: the master made right whatever its face count, the LODs cut
    it down): one vertex per place, degenerate faces, fins (drop_fins) and flat shells out, crossings untangled within
    3 of the master's voxels (not the LOD's own edges — at 5,000 faces those moves crumpled the wrecking ball); its
    checks recorded. → record (also <out>.json)"""
    m = trimesh.load(src, force='mesh', process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)
    m.update_faces(one_place_faces(m.faces))
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    F, fins = drop_fins(F)
    V, F, flat = drop_flat_shells(V, F, voxel)
    V, F, holes, holes_left = close_holes(V, F)
    V, moved, left = untangled(V, F, voxel)
    V, apart = apart_coincident(V, F)
    trimesh.Trimesh(V, F, process=False).export(out)
    # (counted as the use-case check counts — by position: 11-01, by index this one said 105 open edges where the
    # check of the same LOD said 0)
    from image_to_3d.output.asset_check import integrity
    it = integrity(V, F)
    rec = dict(faces=int(len(F)), open_edges=it['open_edges'], non_manifold_edges=it['non_manifold_edges'],
               watertight=it['watertight'], crossing_faces=left, untangled=moved, fins_dropped=fins,
               flat_shells_dropped=flat, coincident_moved_apart=apart, holes_closed=holes, holes_left=holes_left)
    json.dump(rec, open(out + '.json', 'w'), indent=1)
    print(f'[post_mesh] guard {os.path.basename(out)}: {json.dumps(rec)}', flush=True)
    return rec


def main():
    import cumesh
    if sys.argv[1] == '--guard':
        guard(sys.argv[2], sys.argv[3], float(sys.argv[4]))
        return
    if sys.argv[1] == '--untangle':
        final_untangle(sys.argv[2], float(sys.argv[3]), sys.argv[4])
        return
    src, out, voxel = sys.argv[1], sys.argv[2], float(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    rec, t = {}, time.time()
    m = trimesh.load(src, force='mesh', process=False)
    # (11-01) one vertex per place: the closing holds a vertex in its cell, and two cells' can meet (the wrecking ball:
    # 9) — read by position, their faces are degenerate and their edges non-manifold
    m.merge_vertices(merge_tex=True, merge_norm=True)
    m.update_faces(one_place_faces(m.faces))
    V, F = np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32)
    rec['dense_faces'] = int(len(F))
    area = float(trimesh.Trimesh(V, F, process=False).area)
    target = int(area / (np.sqrt(3) / 4 * (EDGE * voxel) ** 2))
    c = cumesh.CuMesh()
    c.init(torch.tensor(V, dtype=torch.float32, device='cuda'), torch.tensor(F, dtype=torch.int32, device='cuda'))
    if target < len(F):
        c.simplify(target)
    Vt, Ft = c.read()
    Vn, Fn, flat = drop_flat_shells(Vt.cpu().numpy(), Ft.cpu().numpy(), voxel)     # (its pillows)
    Vt, Ft = torch.tensor(Vn, device='cuda'), torch.tensor(Fn, device='cuda')
    rec['even'] = dict(target=target, faces=int(len(Ft)), flat_shells_dropped=flat, seconds=round(time.time() - t, 1))
    t = time.time()
    Vs, st = SD.denoise(Vt.float(), Ft.long(), voxel, sigma_s=SIGMA, k=64, max_voxels=3.0)
    if os.environ.get('POST_DETAIL', '1') == '1' and os.environ.get('POST_VIEWS'):
        # (11-13 user: the default; POST_DETAIL=0 the whole surface as before) the smoothing only where the drawings
        # show the place plain over a wide reach (detail_weight.py): a grille kept, a bonnet smoothed
        from image_to_3d.mesh import detail_weight as DW
        sv, st['detail'] = DW.strength(Vt.float(), Ft.long(), os.environ['POST_VIEWS'], voxel, SIGMA)
        Vs = Vt.float() + sv[:, None] * (Vs - Vt.float())
    Vb, n_back = uncrossed(Vt.cpu().numpy(), Vs.cpu().numpy(), Ft.cpu().numpy(), voxel)
    Vs = torch.tensor(Vb, dtype=torch.float32, device='cuda')
    rec['smooth'] = dict(st, put_back_from_crossing=n_back, seconds=round(time.time() - t, 1))
    Vn, Fn = Vs.cpu().numpy().astype(np.float64), Ft.cpu().numpy()
    trimesh.Trimesh(Vn, Fn, process=False).export(os.path.join(out, 'smooth.ply'))
    t = time.time()
    if R.available():
        # (12-19 user) the delivered mesh reduced from the dense surface itself to the even step's face count (its
        # area at 2.8-voxel edges): gathered where it bends, long along the grain where it does not (reduce.py); the
        # +X half reduced and mirrored when the object is symmetric (POST_SYM, make_asset's mirror())
        Vr, Fr, rec['reduce'] = R.reduce(np.asarray(V, np.float64), np.asarray(F, np.int64), target, voxel,
                                         sym=os.environ.get('POST_SYM') == '1', work=out)
    else:
        # without the program (setup/install.sh builds it) the even, smoothed mesh, repaired
        c = cumesh.CuMesh()
        c.init(Vs.float().contiguous(), Ft.int().contiguous())
        c.remove_duplicate_faces()
        c.remove_degenerate_faces()
        c.repair_non_manifold_edges()
        c.remove_non_manifold_faces()
        c.fill_holes(4 * voxel)
        c.unify_face_orientations()
        Vr, Fr = c.read()
        Vr, Fr = Vr.cpu().numpy().astype(np.float64), Fr.cpu().numpy()
        rec['reduce'] = dict(skipped=f'no {R.TOOL} (setup/install.sh builds it) — the even mesh kept')
    # (11-28) flat shells out, crossings untangled, the holes left closed
    Vr, Fr, flat = drop_flat_shells(Vr, Fr, voxel)
    Vr, Fr, holes, holes_left = close_holes(Vr, Fr)
    Vr, n_moved, left = untangled(Vr, Fr, voxel)
    rec['reduce'].update(flat_shells_dropped=flat, untangled=n_moved, still_crossing=left,
                         seconds_all=round(time.time() - t, 1))
    Vr, apart = apart_coincident(Vr, Fr)
    from image_to_3d.output.asset_check import integrity
    it = integrity(Vr, Fr)
    rec['hull'] = dict(faces=int(len(Fr)), coincident_moved_apart=apart, holes_closed=holes, holes_left=holes_left,
                       open_edges=it['open_edges'], non_manifold_edges=it['non_manifold_edges'], watertight=it['watertight'])
    trimesh.Trimesh(Vr, Fr, process=False).export(os.path.join(out, 'hull.ply'))
    json.dump(rec, open(os.path.join(out, 'post_mesh.json'), 'w'), indent=1)
    print(f'[post_mesh] {json.dumps(rec)}', flush=True)


if __name__ == '__main__':
    main()
