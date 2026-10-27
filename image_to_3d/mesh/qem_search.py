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
A candidate passes when all four are within QEM_TOL_P95 / P99 / P999 / LOCAL (default 0.15 / 0.25 / 0.45 / 0.5 voxel —
10-27 user: p99 a quarter of a voxel and local half a voxel, about 2.5 / 5 cm on a 100 m object, for simulation and lab
use as well; p95 and p99.9 in the old proportion to p99 (0.5 tried first: the cut looked coarser than Blender's). Until 10-27 0.015 / 0.025 / 0.045 / 0.06, the fixed 506k-face Blender result on one car — a
fortieth of a voxel, finer than the dense mesh's own grid, and only Blender's collapse met it, 3–5 probes of 2–3 min).

Probes (QEM_PROBE): fs (default, 10-27) — fast-simplification (MIT, already a dependency; Forstmann's quadric collapse),
3–5 s a cut, bisected on the count (test/qem_fs: at the same count its error is 7–10× Blender's, but under the
tolerances above at about a quarter of the dense faces, the silhouettes 0.1 % apart). Its collapse checks no topology
(non-manifold edges 32 → 193 on the car) — accepted (10-27 user): its cut is the result (make_asset QEM_FINAL=fs);
blender — the collapse the asset is made with (blender_fix.py, its symmetry: QEM_SYM),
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


def blender_cut(target, dense, out_dir):
    """Blender's collapse of the dense mesh to target faces → the .ply (a Windows process, one core for the collapse)."""
    import subprocess
    from image_to_3d import paths
    from image_to_3d.make_asset import HERE, winpath
    os.makedirs(out_dir, exist_ok=True)
    ply = os.path.join(out_dir, f'q{int(target)}.ply')
    subprocess.run([paths.blender(), '-b', '--factory-startup', '-t', '4', '--python',
                    winpath(os.path.join(HERE, 'blender', 'blender_fix.py')), '--', winpath(dense), winpath(ply),
                    winpath(ply[:-4] + '.blend'), str(int(target)), 'holes=0', f'sym={os.environ.get("QEM_SYM", "0")}'],
                   check=True, capture_output=True)
    return ply


def measure_ply(ref, ply, target):
    m = trimesh.load(ply, process=False, force='mesh')
    return dict(ref.measure(np.asarray(m.vertices), np.asarray(m.faces)), target=int(target), mesh=ply)


def probe_blender(ref, target, dense, out_dir):
    return measure_ply(ref, blender_cut(target, dense, out_dir), target)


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
    mode = os.environ.get('QEM_PROBE', 'fs')
    if mode == 'blender':
        return search_blender(ref, dense, out, voxel, t0)
    if mode == 'fs':
        return search_fs(ref, out, voxel, t0)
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


def search_blender(ref, dense, out, voxel, t0):
    """Blender probes, the next count from the log–log line of the worst measure through the last two probes; the
    bracket closes to 8 %, the count kept only if every probed count above it passes too."""
    full = len(ref.F)
    out_dir = os.environ.get('QEM_DIR', os.path.join(os.path.dirname(os.path.abspath(out)), 'qem_probes'))
    probes, seen = [], {}

    def run_many(ts):
        """Blender's cuts side by side (QEM_PARALLEL — its collapse runs on one core; 10-27), then measured one by one."""
        ts = sorted({int(max(1000, min(t, full))) for t in ts} - set(seen))
        if not ts:
            return
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(ts)) as ex:
            plys = list(ex.map(lambda t: blender_cut(t, dense, out_dir), ts))
        for t, ply in zip(ts, plys):
            r = measure_ply(ref, ply, t)
            probes.append(r)
            seen[t] = r
            print(f'[qem_search] blender {t:>9,} → {r["faces"]:,} faces: p95 {r["p95"]} p99 {r["p99"]} p99.9 {r["p999"]} '
                  f'local {r["local"]} (worst {worst(r):.2f} of its tolerance) {"pass" if r["pass"] else "fail"} '
                  f'({time.time() - t0:.0f} s)', flush=True)

    def bracket():
        passing = [t for t in seen if seen[t]['pass']]
        hi = min(passing) if passing else None
        lo = max([t for t in seen if not seen[t]['pass'] and (hi is None or t < hi)], default=None)
        return lo, hi

    def nxt(lo, hi):
        # log(worst) on log(count) through the bracket's two ends (else the two probes nearest the aim), solved for
        # worst = QEM_AIM (a little inside the tolerance)
        if lo is not None and hi is not None:
            a, b = seen[lo], seen[hi]
        else:
            a, b = sorted(probes, key=lambda r: abs(np.log(worst(r) / aim)))[:2] if len(probes) > 1 else (probes[0], probes[0])
        x1, x2, y1, y2 = np.log(a['faces']), np.log(b['faces']), np.log(worst(a)), np.log(worst(b))
        k = (y2 - y1) / (x2 - x1) if x2 != x1 else slope
        k = k if k < -0.2 else slope                     # (flat or rising: fall back to the usual slope)
        return int(np.exp(x2 + (np.log(aim) - y2) / k))

    # (10-27 optimisation, docs/DESIGN_PLAN_1026.md §9 — fast-simplification measured 7–20× Blender's error at the same
    # count, so the probes stay Blender's): the next count from the error's log–log slope aimed at QEM_AIM of the
    # tolerance, the search ending at a passing probe already near it (worst ≥ QEM_NEAR — at most ~1 / QEM_NEAR more
    # faces than the bracket's 8 %), and QEM_PARALLEL (2) cuts side by side: a round is one cut's wait — the first round
    # 500k and 1M (this object's own slope), then the aimed count and one 12 % above it. Slope measured on 10 runs of
    # 10-26c / 10-27: −1.3 … −2.1 (QEM_SLOPE −1.6 where one probe is all there is). 4 sequential probes were 2 rounds
    near = float(os.environ.get('QEM_NEAR', '0.85'))
    slope = float(os.environ.get('QEM_SLOPE', '-1.6'))
    aim = float(os.environ.get('QEM_AIM', '0.9'))
    par = int(os.environ.get('QEM_PARALLEL', '2'))
    start = int(os.environ.get('QEM_START', 500_000))
    run_many([start, start * 2] if par > 1 else [start])
    for _ in range(int(os.environ.get('QEM_ROUNDS', 6))):
        lo, hi = bracket()
        if hi is not None and (lo is None and hi <= 1000 or lo is not None and hi / lo <= 1.08 or worst(seen[hi]) >= near):
            break
        t = nxt(lo, hi)
        if hi is not None:
            t = min(t, int(hi / 1.04))                   # (inside the bracket)
        if lo is not None:
            t = max(t, int(lo * 1.04))
        if t in seen:
            t = int(np.sqrt((lo or 1000) * (hi or full)))
        if t in seen:
            break
        ts = [t]
        if par > 1:
            t2 = int(t * 1.12)
            if hi is None or t2 < hi / 1.04:
                ts.append(t2)
        run_many(ts)
    # the smallest passing count with no failing probe above it (monotonic in what was probed)
    ok = sorted(t for t in seen if seen[t]['pass'] and all(seen[u]['pass'] for u in seen if u >= t))
    if ok:
        target, met = ok[0], True
    else:
        target, met = full, False                        # (nothing passed: the dense mesh as it is)
        run_many([full])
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
