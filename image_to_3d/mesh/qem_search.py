"""The QEM face target found per shape from the error it leaves (runtime/envs/main/bin/python; 10-21 user: a fixed
target — 400k × (resolution / 1024)², a game budget — cut every shape by the same count whatever it lost).

usage: qem_search.py search <dense.ply> <out.json> <voxel>   the smallest target that passes (Blender probes)
       qem_search.py check  <dense.ply> <mesh.ply> <out.json> <voxel>   the measures of a finished mesh (Blender's)

Every candidate is cut from the same dense mesh (solidify.py's output) — never a cut of a cut. The measures, in voxels
of the solidify grid (`voxel`, 1 / its cells along the box), so one setting reads the same on any object:
  both ways   points sampled on the dense surface → distance to the candidate (detail it lost), and on the candidate →
              distance to the dense surface (where it stands off): p95, p99 and p99.9 of the two together (p99.9 in
              place of the maximum, which a single stray sample decides)
  local       the box in 16³ regions; each region's p99 (regions with ≥ 64 samples): damage gathered in one part (a
              grille, a thin piece) that the global percentiles average away
A candidate passes when all four are within QEM_TOL_P95 / P99 / P999 / LOCAL (default 0.015 / 0.025 / 0.045 / 0.06
voxel: the fixed 506k-face Blender result on one car, 10-21 — quality first, the game cut a tool of its own later;
provisional, recorded per run in make_asset.json to be judged across objects).

Probes (QEM_PROBE): blender (default) — the collapse the asset is made with (blender_fix.py, its symmetry: QEM_SYM),
each from the dense mesh (~2 min), the next count from a log–log line through the last two (the error fell about as
1 / count on the car), the chosen probe's mesh is the result; gpu — cumesh's collapse (~2 s), bisected: on the car it
needed several times Blender's faces for the same error (p99 0.088 at 1.46M against Blender's 0.080 at 200k), so its
count is no measure of Blender's — kept for comparison.

search   starts from QEM_MIN … QEM_START_MAX (default 100k … 1.5M) — a starting bracket, not a limit: a failing top
         is widened ×1.5 up to the dense mesh's own count — and bisects on a log scale until the bracket is under 8 %.
         The count found is kept only if 1.15× it passes too (the measures need not fall monotonically with the
         count); otherwise the smallest probed count from which every probed count above passes. `non_monotonic`
         records a pass below a fail.
         The probes are cumesh's GPU collapse (~2 s), not Blender's — make_asset checks Blender's result with `check`
         and raises the target when it fails there.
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
       (('p95', 0.015), ('p99', 0.025), ('p999', 0.045), ('local', 0.06))}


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


def probe_blender(ref, target, dense, out_dir):
    import subprocess
    from image_to_3d import paths
    from image_to_3d.make_asset import HERE, winpath
    os.makedirs(out_dir, exist_ok=True)
    ply = os.path.join(out_dir, f'q{int(target)}.ply')
    subprocess.run([paths.blender(), '-b', '--factory-startup', '-t', '4', '--python',
                    winpath(os.path.join(HERE, 'blender', 'blender_fix.py')), '--', winpath(dense), winpath(ply),
                    winpath(ply[:-4] + '.blend'), str(int(target)), 'holes=0', f'sym={os.environ.get("QEM_SYM", "0")}'],
                   check=True, capture_output=True)
    m = trimesh.load(ply, process=False, force='mesh')
    return dict(ref.measure(np.asarray(m.vertices), np.asarray(m.faces)), target=int(target), mesh=ply)


def probe(ref, target):
    import cumesh
    c = cumesh.CuMesh()
    c.init(torch.as_tensor(ref.V, dtype=torch.float32, device='cuda'), torch.as_tensor(ref.F, dtype=torch.int32, device='cuda'))
    c.simplify(int(target))
    v, f = c.read()
    return dict(ref.measure(v.cpu().numpy(), f.cpu().numpy()), target=int(target))


def search(dense, out, voxel):
    t0 = time.time()
    ref = Ref(dense, voxel)
    if os.environ.get('QEM_PROBE', 'blender') == 'blender':
        return search_blender(ref, dense, out, voxel, t0)
    # the bracket is where the search starts, not a limit (10-21 user: quality first — a game cut is a tool of its
    # own later; Meshy's car has 1.7M faces): failing at the top it is widened ×1.5 up to the dense mesh's own count
    full = len(ref.F)
    lo = int(os.environ.get('QEM_MIN', 100_000))
    hi = min(int(os.environ.get('QEM_START_MAX', 1_500_000)), full)
    probes, seen = [], {}

    def run(t):
        t = int(min(t, full))
        if t in seen:
            return seen[t]
        r = probe(ref, t)
        probes.append(r)
        seen[t] = r['pass']
        print(f'[qem_search] {t:>9,} → {r["faces"]:,} faces: p95 {r["p95"]} p99 {r["p99"]} p99.9 {r["p999"]} '
              f'local {r["local"]} ({r["local_regions_over"]} regions over) {"pass" if r["pass"] else "fail"}', flush=True)
        return r['pass']

    while not run(hi) and hi < full:
        lo, hi = hi, int(min(full, hi * 1.5))
    met = seen[hi]
    if met and run(lo):
        target = lo
    elif not met:
        target = hi                                     # (even the dense count fails: the measure's own floor)
    else:
        while hi / lo > 1.08:
            mid = int(round(np.sqrt(lo * hi)))
            if run(mid):
                hi = mid
            else:
                lo = mid
        target = hi
        # the measures need not fall monotonically with the count (where the collapse puts vertices): the target is
        # kept only if the next step up passes too; otherwise the smallest probed count from which every probed
        # count above passes
        if met and not run(target * 1.15):
            ok = sorted(t for t in seen)
            target = next(t for t in ok if all(seen[u] for u in ok if u >= t))
    nonmono = any(seen[a] and not seen[b] for a in seen for b in seen if b > a)
    res = {'target': int(target), 'met': met, 'non_monotonic': nonmono, 'voxel': voxel, 'tolerance': TOL,
           'dense_faces': int(len(ref.F)), 'probes': probes, 'seconds': round(time.time() - t0, 1)}
    json.dump(res, open(out, 'w'), indent=1)
    print(f'[qem_search] target {target:,} ({"met" if met else "NOT met at the ceiling"}), {len(probes)} probes, '
          f'{res["seconds"]} s → {out}', flush=True)


def search_blender(ref, dense, out, voxel, t0):
    """Blender probes, the next count from the log–log line of the worst measure through the last two probes; the
    bracket closes to 8 %, the count kept only if every probed count above it passes too."""
    full = len(ref.F)
    out_dir = os.environ.get('QEM_DIR', os.path.join(os.path.dirname(os.path.abspath(out)), 'qem_probes'))
    probes, seen = [], {}

    def run(t):
        t = int(max(1000, min(t, full)))
        if t not in seen:
            r = probe_blender(ref, t, dense, out_dir)
            probes.append(r)
            seen[t] = r
            print(f'[qem_search] blender {t:>9,} → {r["faces"]:,} faces: p95 {r["p95"]} p99 {r["p99"]} p99.9 {r["p999"]} '
                  f'local {r["local"]} (worst {worst(r):.2f} of its tolerance) {"pass" if r["pass"] else "fail"} '
                  f'({time.time() - t0:.0f} s)', flush=True)
        return seen[t]

    def nxt():
        # the two latest probes: log(worst) on log(count), solved for worst = 0.95 (a little inside the tolerance)
        a, b = probes[-2], probes[-1]
        x1, x2, y1, y2 = np.log(a['faces']), np.log(b['faces']), np.log(worst(a)), np.log(worst(b))
        k = (y2 - y1) / (x2 - x1) if x2 != x1 else -1.0
        k = k if k < -0.2 else -1.0                      # (flat or rising: fall back to error ∝ 1 / count)
        return int(np.exp(x2 + (np.log(0.95) - y2) / k))

    # (10-27 optimisation, docs/DESIGN_PLAN_1026.md §9 — fast-simplification measured 7–20× Blender's error at the same
    # count, so the probes stay Blender's; fewer of them): the second count from the first probe by error ∝ 1 / count
    # (was ×2 or ÷2 whatever the error), and the search ends at a passing probe already near the tolerance (its worst
    # ≥ QEM_NEAR of it — at most ~1 / QEM_NEAR more faces than the bracket's 8 %) — 4 probes were 2–3
    near = float(os.environ.get('QEM_NEAR', '0.85'))
    start = int(os.environ.get('QEM_START', 500_000))
    r = run(start)
    if not (r['pass'] and worst(r) >= near):
        run(min(max(start * worst(r) / 0.95, start / 4), start * 4))
    for _ in range(int(os.environ.get('QEM_PROBES', 7)) - 2):
        passing = [t for t in seen if seen[t]['pass']]
        failing = [t for t in seen if not seen[t]['pass']]
        hi = min(passing) if passing else None
        lo = max([t for t in failing if hi is None or t < hi], default=None)
        if hi is not None and (lo is None and hi <= 1000 or lo is not None and hi / lo <= 1.08 or worst(seen[hi]) >= near):
            break
        t = nxt()
        if hi is not None:
            t = min(t, int(hi / 1.04))                   # (inside the bracket)
        if lo is not None:
            t = max(t, int(lo * 1.04))
        if t in seen:
            t = int(np.sqrt((lo or 1000) * (hi or full)))
        if t in seen:
            break
        run(t)
    # the smallest passing count with no failing probe above it (monotonic in what was probed)
    ok = sorted(t for t in seen if seen[t]['pass'] and all(seen[u]['pass'] for u in seen if u >= t))
    if ok:
        target, met = ok[0], True
    else:
        target, met = full, False                        # (nothing passed: the dense mesh as it is)
        run(full)
    nonmono = any(seen[a]['pass'] and not seen[b]['pass'] for a in seen for b in seen if b > a)
    res = {'target': int(target), 'met': met, 'non_monotonic': nonmono, 'mesh': seen[target]['mesh'],
           'chosen': {k: v for k, v in seen[target].items() if k != 'mesh'}, 'probe': 'blender', 'voxel': voxel,
           'tolerance': TOL, 'dense_faces': int(full), 'probes': probes, 'seconds': round(time.time() - t0, 1)}
    json.dump(res, open(out, 'w'), indent=1)
    print(f'[qem_search] target {target:,} ({"met" if met else "NOT met"}{", non-monotonic" if nonmono else ""}), '
          f'{len(probes)} Blender probes, {res["seconds"]} s → {out}', flush=True)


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
