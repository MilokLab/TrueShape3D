"""The face reduction's count found per shape from the error it leaves (runtime/envs/main/bin/python; 10-21 user: a fixed
target cut every shape by the same count whatever it lost) — and its cut, the result (10-27).

usage: qem_search.py search <dense.ply> <out.json> <voxel>   the smallest count that passes; its mesh in QEM_DIR
       qem_search.py check  <dense.ply> <mesh.ply> <out.json> <voxel>   the measures of a finished mesh

Every candidate is cut from the same dense mesh (solidify.py's output, held as arrays — read once) — never a cut of a
cut. The measures, in voxels of the solidify grid (`voxel`, 1 / its cells along the box), so one setting reads the same
on any object:
  both ways   points sampled on the dense surface → distance to the candidate (detail it lost), and on the candidate →
              distance to the dense surface (where it stands off): p95, p99 and p99.9 of the two together (p99.9 in
              place of the maximum, which a single stray sample decides)
  local       the box in 16³ regions; each region's p99 (regions with ≥ 64 samples): damage gathered in one part (a
              grille, a thin piece) that the global percentiles average away
A candidate passes when all four are within QEM_TOL_P95 / P99 / P999 / LOCAL (default 0.15 / 0.25 / 0.45 / 0.5 voxel —
10-27 user: p99 a quarter of a voxel and local half a voxel, about 2.5 / 5 cm on a 100 m object, for simulation and lab
use as well; p95 and p99.9 in the old proportion to p99. Until 10-27 0.015 / 0.025 / 0.045 / 0.06, fixed from one
Blender result — a fortieth of a voxel, finer than the dense mesh's own grid, met by Blender's collapse alone in 3–5
probes of 2–3 min).

The cuts: fast-simplification (MIT; Forstmann's quadric collapse), 3–5 s each, the count bisected on a log scale until
the bracket is under 8 % (30–50 s an object). At the same count its error is 7–10× Blender's (test/qem_fs), but under the
tolerances above at about a fifth of the dense faces, the silhouettes 0.1 % apart. Its collapse checks no topology
(non-manifold edges 32 → 193 on the car) — accepted (10-27 user). Blender's and CuMesh's searches taken out (10-27).
"""
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh

N = 400_000
TOL = {k: float(os.environ.get(f'QEM_TOL_{k.upper()}', d)) for k, d in
       (('p95', 0.15), ('p99', 0.25), ('p999', 0.45), ('local', 0.5))}


def bvh_of(V, F):
    import cumesh
    return cumesh.cuBVH(torch.as_tensor(np.asarray(V), dtype=torch.float32, device='cuda'),
                        torch.as_tensor(np.asarray(F), dtype=torch.int32, device='cuda'))


def dist(bvh, P):
    out = []
    for s in range(0, len(P), 1 << 20):
        d, _, _ = bvh.unsigned_distance(torch.as_tensor(P[s:s + (1 << 20)], dtype=torch.float32, device='cuda'),
                                        return_uvw=True)
        out.append(d.cpu().numpy())
    return np.concatenate(out)


class Ref:
    """The dense mesh: its BVH, its own samples, the regions' grid."""

    def __init__(self, path, voxel):
        m = trimesh.load(path, process=False, force='mesh')
        self.V, self.F, self.h = np.asarray(m.vertices), np.asarray(m.faces), voxel
        self.bvh = bvh_of(self.V, self.F)
        self.P, _ = trimesh.sample.sample_surface(m, N, seed=0)
        self.lo, self.span = self.V.min(0), np.maximum(self.V.max(0) - self.V.min(0), 1e-9)

    def measure(self, V, F):
        m = trimesh.Trimesh(V, F, process=False)
        Q, _ = trimesh.sample.sample_surface(m, N, seed=1)
        d = np.concatenate([dist(bvh_of(V, F), self.P), dist(self.bvh, Q)]) / self.h
        pts = np.concatenate([self.P, Q])
        b = np.clip(((pts - self.lo) / self.span * 16).astype(int), 0, 15) @ np.array([256, 16, 1])
        o = np.lexsort((d, b))
        cnt = np.bincount(b, minlength=4096)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        ok = cnt >= 64
        loc = d[o][start[ok] + np.floor(0.99 * (cnt[ok] - 1)).astype(int)]
        r = {'faces': int(len(F)), 'p95': float(np.percentile(d, 95)), 'p99': float(np.percentile(d, 99)),
             'p999': float(np.percentile(d, 99.9)), 'local': float(loc.max()) if len(loc) else 0.0,
             'local_regions_over': int((loc > TOL['local']).sum())}
        r['pass'] = all(r[k] <= TOL[k] for k in TOL)
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}


def worst(r):
    """How far the worst measure is from its tolerance (1 = at it)."""
    return max(r[k] / TOL[k] for k in TOL)


def search(dense, out, voxel):
    search_fs(Ref(dense, voxel), out, voxel, time.time())


def search_fs(ref, out, voxel, t0):
    """fast-simplification cuts of the dense mesh (held as arrays, loaded once), bisected on a log scale until the
    bracket is under 8 %; the smallest passing count with no failing count probed above it. Its mesh is the result."""
    import fast_simplification
    full = len(ref.F)
    out_dir = os.environ.get('QEM_DIR', os.path.join(os.path.dirname(os.path.abspath(out)), 'qem_probes'))
    os.makedirs(out_dir, exist_ok=True)
    V0, F0 = ref.V.astype(np.float32), ref.F.astype(np.int32)
    probes, seen, meshes = [], {}, {}

    def run(t):
        t = int(max(1000, min(t, full)))
        if t not in seen:
            ts = time.time()
            V, F = fast_simplification.simplify(V0, F0, target_count=t) if t < full else (V0, F0)
            cut_s = time.time() - ts
            r = dict(ref.measure(np.asarray(V, np.float64), np.asarray(F)), target=t, seconds=round(cut_s, 1))
            probes.append(r)
            seen[t] = r
            meshes[t] = (V, F)
            if len(meshes) > 3:                          # (only the bracket's ends are needed; memory)
                lo_, hi_ = bracket()
                for k in [k for k in meshes if k not in (lo_, hi_, t)]:
                    del meshes[k]
            print(f'[qem_search] fs {t:>9,} → {r["faces"]:,} faces ({cut_s:.1f} s): p95 {r["p95"]} p99 {r["p99"]} '
                  f'p99.9 {r["p999"]} local {r["local"]} (worst {worst(r):.2f}) {"pass" if r["pass"] else "fail"} '
                  f'({time.time() - t0:.0f} s)', flush=True)
        return seen[t]

    def bracket():
        passing = [t for t in seen if seen[t]['pass']]
        hi = min(passing) if passing else None
        lo = max([t for t in seen if not seen[t]['pass'] and (hi is None or t < hi)], default=None)
        return lo, hi

    run(full // 4)
    lo, hi = bracket()
    while hi is None and max(seen) < full:               # (failing: widen up to the dense mesh itself)
        run(min(full, max(seen) * 2))
        lo, hi = bracket()
    while lo is None and hi is not None and hi > 1000 and min(seen) > 1000:
        run(hi // 2)
        lo, hi = bracket()
    while lo is not None and hi is not None and hi / lo > 1.08:
        run(int(np.sqrt(lo * hi)))
        lo, hi = bracket()
    ok = sorted(t for t in seen if seen[t]['pass'] and all(seen[u]['pass'] for u in seen if u >= t))
    target, met = (ok[0], True) if ok else (full, False)
    if target in meshes:
        V, F = meshes[target]
    else:                                                # (dropped from memory: cut again — the same count, the same cut)
        V, F = fast_simplification.simplify(V0, F0, target_count=target) if target < full else (V0, F0)
    mesh = os.path.join(out_dir, f'q{target}.ply')
    trimesh.Trimesh(np.asarray(V), np.asarray(F), process=False).export(mesh)
    nonmono = any(seen[a]['pass'] and not seen[b]['pass'] for a in seen for b in seen if b > a)
    res = {'target': int(target), 'met': met, 'non_monotonic': nonmono, 'mesh': mesh, 'chosen': seen[target],
           'probe': 'fs', 'voxel': voxel, 'tolerance': TOL, 'dense_faces': int(full), 'probes': probes,
           'seconds': round(time.time() - t0, 1)}
    json.dump(res, open(out, 'w'), indent=1)
    print(f'[qem_search] target {target:,} ({"met" if met else "NOT met"}{", non-monotonic" if nonmono else ""}), '
          f'{len(probes)} fast-simplification cuts, {res["seconds"]} s → {out}', flush=True)


def check(dense, mesh, out, voxel):
    ref = Ref(dense, voxel)
    m = trimesh.load(mesh, process=False, force='mesh')
    r = ref.measure(np.asarray(m.vertices), np.asarray(m.faces))
    json.dump(dict(r, tolerance=TOL, voxel=voxel), open(out, 'w'), indent=1)
    print(f'[qem_search] check {mesh}: {r}', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'search':
        search(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    else:
        check(sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]))
