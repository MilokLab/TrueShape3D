"""The closed surface made the delivered mesh, one role per step (10-29 user: the order settled; the face count search,
the dense surface's own smoothing and the planar merge taken out). No learned component (runtime/envs/main/bin/python).

usage: post_mesh.py <dense.ply> <out dir> <voxel>
  → <out>/smooth.ply (step 4: the normal map's source), <out>/hull.ply (step 6: the mesh Blender finishes),
    <out>/post_mesh.json

  1 cut      fast-simplification once to half the faces (POST_FS, 0.5) — only to make the next step light
  2 even     CuMesh's GPU reduction (edge-length and skinny-triangle terms): even, well-shaped triangles, as many as
             give edges of about POST_EDGE (2.8) voxels over the surface's area (the shuttle: about 1 M — the remesher
             takes 2.5 min there; at 2 voxels, 1.9 M, it took 10)
  3 smooth   rolling guidance normal filtering over POST_SIGMA (2.5) voxels, vertices held to 3 voxels (10-29 user:
             at 3 a car's roof and rear window creases, a few degrees, faded)
             (surface_denoise.py): the generator's stair and wobble eased, folds kept
  4 repair   duplicate and degenerate faces out, non-manifold edges repaired, small holes filled, one orientation —
             the remesher needs a manifold
  5 adapt    adaptive remeshing (pmp-library, MIT: Botsch & Kobbelt 2004 with Dunyach et al. 2013's curvature-adaptive
             edge length, folds over 30° kept as feature lines; runtime/bin/pmp_remesh, built by setup/install.sh):
             dense where the surface bends, large where it is flat, even within one region; curvature error 0.1 voxel
             (at 0.25 a car's windscreen, roof and rear window ran into one shell). Without the program the
             step is skipped (said in the record)
The stair and the wobble come from the generator (its grid, its stage 4–6 shape); none of these steps makes them.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch
import trimesh

from image_to_3d import paths
from image_to_3d.mesh import surface_denoise as SD

FS = float(os.environ.get('POST_FS', '0.5'))
EDGE = float(os.environ.get('POST_EDGE', '2.8'))
SIGMA = float(os.environ.get('POST_SIGMA', '2.5'))
PMP = os.environ.get('PMP_REMESH', os.path.join(paths.HOME, 'bin', 'pmp_remesh'))


def remesh(V, F, voxel, out_dir):
    """pmp's adaptive remeshing through its program (raw arrays in, raw arrays out)."""
    a, b = os.path.join(out_dir, 'remesh_in.bin'), os.path.join(out_dir, 'remesh_out.bin')
    with open(a, 'wb') as f:
        f.write(np.array([len(V), len(F)], np.int64).tobytes())
        f.write(np.ascontiguousarray(V, np.float64).tobytes())
        f.write(np.ascontiguousarray(F, np.int32).tobytes())
    # min edge 0.5 voxel, max 23 voxels, curvature error 0.1 voxel, folds over 30°, 5 rounds (10-29 user: at 0.25 a car's
    # windscreen, roof and rear window ran into one smooth shell — those creases fold a few degrees, no fold line keeps
    # them; at 0.1 the remesher keeps triangles there: the car 254 k → 534 k faces)
    r = subprocess.run([PMP, a, b, str(0.5 * voxel), str(23 * voxel), str(0.1 * voxel), '30', '5'],
                       capture_output=True, text=True)
    print(r.stderr.strip(), flush=True)
    if r.returncode or not os.path.exists(b):
        raise RuntimeError(f'pmp_remesh failed ({r.returncode})')
    with open(b, 'rb') as f:
        nv, nf = np.frombuffer(f.read(16), np.int64)
        V2 = np.frombuffer(f.read(int(nv) * 24), np.float64).reshape(-1, 3)
        F2 = np.frombuffer(f.read(int(nf) * 12), np.int32).reshape(-1, 3)
    os.remove(a)
    os.remove(b)
    return V2, F2


def main():
    import cumesh
    import fast_simplification
    src, out, voxel = sys.argv[1], sys.argv[2], float(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    rec, t = {}, time.time()
    m = trimesh.load(src, force='mesh', process=False)
    V, F = np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32)
    rec['dense_faces'] = int(len(F))
    V, F = fast_simplification.simplify(V, F, target_count=int(len(F) * FS))
    rec['cut'] = dict(faces=int(len(F)), seconds=round(time.time() - t, 1))
    t = time.time()
    area = float(trimesh.Trimesh(V, F, process=False).area)
    target = int(area / (np.sqrt(3) / 4 * (EDGE * voxel) ** 2))
    c = cumesh.CuMesh()
    c.init(torch.tensor(V, dtype=torch.float32, device='cuda'), torch.tensor(F, dtype=torch.int32, device='cuda'))
    if target < len(F):
        c.simplify(target)
    Vt, Ft = c.read()
    rec['even'] = dict(target=target, faces=int(len(Ft)), seconds=round(time.time() - t, 1))
    t = time.time()
    Vs, st = SD.denoise(Vt.float(), Ft.long(), voxel, sigma_s=SIGMA, k=64, max_voxels=3.0)
    rec['smooth'] = dict(st, seconds=round(time.time() - t, 1))
    Vn, Fn = Vs.cpu().numpy().astype(np.float64), Ft.cpu().numpy()
    trimesh.Trimesh(Vn, Fn, process=False).export(os.path.join(out, 'smooth.ply'))
    t = time.time()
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
    rec['repair'] = dict(faces=int(len(Fr)), seconds=round(time.time() - t, 1))
    t = time.time()
    if os.path.exists(PMP):
        Vr, Fr = remesh(Vr, Fr, voxel, out)
        rec['adapt'] = dict(faces=int(len(Fr)), seconds=round(time.time() - t, 1))
    else:
        rec['adapt'] = dict(skipped=f'no {PMP} (setup/install.sh builds it)')
    trimesh.Trimesh(Vr, Fr, process=False).export(os.path.join(out, 'hull.ply'))
    json.dump(rec, open(os.path.join(out, 'post_mesh.json'), 'w'), indent=1)
    print(f'[post_mesh] {json.dumps(rec)}', flush=True)


if __name__ == '__main__':
    main()
