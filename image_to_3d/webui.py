"""Local web page for make_asset.py (10-15 redesign): left — the input (a toggle, 10-21: one turnaround sheet, or one
picture per view — each picture's object boxed on its own, its role chosen the same way), resolution, seed, save
folder and two buttons: the shape (make_asset --until sheet) and then the texture (--from texture: texture, bake, LOD;
10-18 user — the texture its own button, on the decided pipeline: no texture choice any more); centre — the sheet's
views (each box's role and an on/off toggle: not every sheet has every view) and the result (3D viewer + review
picture); right — the task queue, the settings (optional switches) and the log.

usage: runtime/envs/main/bin/python -m image_to_3d.webui [port, default 8765] → open http://localhost:8765
       (setup/webui.sh starts it; setup/webui.cmd does the same from Windows and opens the browser)
Standard library only (the 3D viewer is Google's <model-viewer>, loaded by the browser). Jobs live in jobs/<job>/ at
the project root; when one ends its lod<i>.glb, summary.png, panels.png and make_asset.json are copied to the
save folder (a Linux path, or under WSL a Windows path such as D:\\assets) under <name>_<job time>/, with the run's
records (json, logs, stage pictures) under its diag/.

Jobs run one at a time (the generator takes the GPU). Memory (10-15 user: it seemed to pile up across queued jobs):
each job runs in its own process group — every process it started is ended with it (os.killpg, never pkill -f) —
and the file cache (WSL's above all) is emptied before and after every job, a failed or cancelled one too (make_asset.py itself
empties it only on success). Windows gets the cache back sooner with autoMemoryReclaim in .wslconfig (user's choice).
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from image_to_3d import ROOT, paths, serve, step as M, step_env  # noqa: E402

JOBS = os.environ.get('I3D_JOBS', os.path.join(ROOT, 'jobs'))   # (I3D_JOBS: the jobs on another disk)
PY = paths.PY
STATE = os.path.join(JOBS, 'jobs.json')
os.makedirs(JOBS, exist_ok=True)
LOCK = threading.Lock()
RUNNING = {}                      # job id → Popen of its make_asset run
STEPS = ['panels', 'views', 'cameras', 'witness', 'struct', 'generate', 'project', 'splat', 'integrate', 'regen', 'parts', 'relations',
         'repair', 'shape', 'solidify', 'rails', 'qem', 'tubes', 'lines', 'sheet', 'analysis', 'texture', 'bake', 'lod']   # (make_asset's order)
# (the shape part runs through the shape analysis — 10-25 user: it is part of the run; 'analysis' alone: older jobs' part)
PARTS = {'shape': STEPS[:STEPS.index('analysis') + 1], 'texture': STEPS[STEPS.index('texture'):], 'analysis': ['analysis']}
ANALYSIS = ('analysis.json', 'parts.glb', 'thickness.glb', 'seen.glb', 'boundary.glb', 'difference.glb', 'convex.glb',
            'volume.glb', 'mass.glb', 'com.glb')   # (shape_analysis.py's outputs)
ROLES = ('front', 'side', 'rear', 'side_mirror', 'top')
# the job's small records copied beside the asset under diag/ (11-01 user: a job folder is ~760 MB, not kept after a
# test): every json, log and picture of a stage — its decisions, the sheet, the views, the evidence pictures (≈ 14 MB)
DIAG_EXT = ('.json', '.log', '.png', '.out', '.txt')
DIAG_SKIP = ('depth_cache', 'mask_cache', 'inputs')
DIAG_MAX = 3_000_000
# the optional switches (settings tab): name → (default, what it sets). (10-27 user: what the pipeline always does is no
# switch — stages 2–6, the plan view (its box on or off is the choice), the hull fusion, the pitch, the structure stage's
# camera, the material map, the memory clean-up and the time lines always on; the GPU pre-reduction, the
# visibility three-state (the ballot's rule), the structure seed score and the structure turn-down weight gone;
# 10-28 user: VGGT on the GPU gone — the witness step 123.6 → 110.7 s on the shuttle sheet, VRAM peak 5.87 GB, CPU kept)
SWITCHES = {
    'lines': (True, 'arg --lines'), 'mirror': (True, 'arg --mirror'), 'rails': (False, 'arg --rails'), 'lod2': (False, 'flag --lod2'),
    'sam3_batch': (True, 'env SAM3_BATCH=2 (off: 1)'),
    # (11-01 user) the drawn views' projection judged by the first shape, redrawn for the rig when clearly orthographic
    'proj': (True, 'env PROJ=1 (off: 0 — judged only)'),
    'hf_online': (False, 'env HF_ONLINE'),
    # (10-29 user: the texture trials, each to be tried in the page — all off: the bake as before)
    # (11-01 user) the texture per region of the 3D shape — the default; off: the projection as before (regions wins)
    'tex_parts': (True, 'env TEX_MODE=parts (off: project)'),
    'tex_regions': (False, 'env TEX_MODE=regions'), 'tex_snap': (False, 'env TEX_SNAP=1'), 'tex_gs': (True, 'env TEX_GS=1 (off: 0)'),
    'tex_repaint': (False, 'env TEX_REPAINT=1'), 'normal_round': (False, 'env NORMAL_ROUND=0.0013'),
}


def load():
    try:
        return json.load(open(STATE, encoding='utf-8'))
    except (OSError, ValueError):
        return {'jobs': {}, 'outdir': ''}


def save(st):
    tmp = STATE + '.tmp'
    json.dump(st, open(tmp, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    os.replace(tmp, STATE)


# the sheet reading's models kept on the CPU while the page is open (10-20 user: an upload read BiRefNet, DINOv3 and
# MoGe-2 from the disk again each time, 45 s): one model server per environment (serve.py --models), started with the
# page, ending itself after MODEL_IDLE s without an upload (its ~3 GB of RAM back) and started again by the next one.
# I3D_RESIDENT=0: off — each upload reads in a process of its own, as before
RESIDENT = os.environ.get('I3D_RESIDENT', '1') == '1'
MODEL_IDLE = int(os.environ.get('I3D_MODEL_IDLE', '900'))
MODEL_SERVERS = {'main': (lambda: PY, 'birefnet,dinov3'), 'mono': (lambda: paths.MONO_PY, 'moge2')}
_SRV = {}
_SRV_LOCK = threading.Lock()


def model_server(name, wait=0.0):
    """The socket of the model server `name` (started if it is not running), or None; wait: seconds to wait for it
    to be ready (a server still loading answers nothing — the caller then reads on its own)."""
    if not RESIDENT:
        return None
    with _SRV_LOCK:
        p, sock = _SRV.get(name, (None, None))
        if p is None or p.poll() is not None:
            py, models = MODEL_SERVERS[name]
            sock = os.path.join(tempfile.gettempdir(), f'i23d_models_{name}_{os.getpid()}.sock')
            log = open(os.path.join(JOBS, f'models_{name}.log'), 'a')
            p = subprocess.Popen([py(), *M('serve'), sock, '--models', models, '--idle', str(MODEL_IDLE)],
                                 stdout=log, stderr=subprocess.STDOUT, env=paths.ld_path(step_env()), cwd=ROOT)
            _SRV[name] = (p, sock)
    t = time.time()
    while not os.path.exists(sock) and p.poll() is None and time.time() - t < wait:
        time.sleep(0.2)
    return sock if os.path.exists(sock) and p.poll() is None else None


def drop_caches():
    paths.drop_caches()


def part_steps(j):
    """The steps this job's run goes through: the shape, the texture, or all (a job from before the two buttons)."""
    return PARTS.get(j.get('part'), STEPS)


def progress(jd):
    """(current step, {step: seconds}, {step: peaks}, [steps finished in this run]) from make_asset.py's own records."""
    rec, cur, ran = {}, None, []
    try:
        rec = json.load(open(os.path.join(jd, 'make_asset.json')))
    except (OSError, ValueError):
        pass
    try:
        for line in open(os.path.join(jd, 'run.out'), encoding='utf-8', errors='replace'):
            m = re.match(r'\[make_asset\] (\w+) …', line)
            if m:
                cur = m.group(1)
            m = re.match(r'\[make_asset\] (\w+) [\d.]+ s ·', line)
            if m:
                ran.append(m.group(1))
    except OSError:
        pass
    return cur, rec.get('steps', {}), rec.get('peaks', {}), ran


def import_glb(jd, data):
    """A glb into a job: its meshes as one (their scene transforms applied), taken as metres with Y up — the frame of
    our lod0.glb — and turned into the generator frame shape_analysis reads: final.ply = (−x, y, −z) / mpu, centred,
    the longest side 1 unit (mpu = that side in metres). The glb itself is the job's shape.glb and lod0.glb (the
    result tab shows it). → the longest side in metres."""
    import io
    import numpy as np
    import trimesh
    sc = trimesh.load(io.BytesIO(data), file_type='glb', force='scene')
    m = sc.to_geometry() if hasattr(sc, 'to_geometry') else sc.dump(concatenate=True)
    if not isinstance(m, trimesh.Trimesh) or not len(m.faces):
        raise ValueError('no triangle mesh in it')
    V = np.asarray(m.vertices, np.float64)
    V = V - (V.min(0) + V.max(0)) / 2
    mpu = float(np.ptp(V, 0).max())
    if mpu <= 0:
        raise ValueError('a flat or empty mesh')
    G = np.stack([-V[:, 0], V[:, 1], -V[:, 2]], 1) / mpu
    # one vertex per position (a textured glb splits its vertices at every UV seam: 10-25, a crane truck's lod0.glb read
    # as 746,106 open edges and 47,019 pieces, its analysis 796 s)
    g = trimesh.Trimesh(G, np.asarray(m.faces), process=False)
    g.merge_vertices(merge_tex=True, merge_norm=True)
    g.remove_unreferenced_vertices()
    g.export(os.path.join(jd, 'final.ply'))
    g.export(os.path.join(jd, 'source.ply'))           # (11-01: the shape run's input — make_asset --imported)
    for f in ('shape.glb', 'lod0.glb', 'source.glb'):
        open(os.path.join(jd, f), 'wb').write(data)
    json.dump({'imported': True, 'mpu': round(mpu, 6), 'steps': {}}, open(os.path.join(jd, 'make_asset.json'), 'w'), indent=1)
    return round(mpu, 4)


def made(jd):
    """(shape made, texture made): final.ply there; lod0.glb there and not older than the shape."""
    ply, glb = os.path.join(jd, 'final.ply'), os.path.join(jd, 'lod0.glb')
    shape = os.path.exists(ply)
    return shape, os.path.exists(glb) and (not shape or os.path.getmtime(glb) >= os.path.getmtime(ply))


def analysed(jd):
    """The shape analysis there and not older than the shape."""
    a, ply = os.path.join(jd, 'analysis', 'analysis.json'), os.path.join(jd, 'final.ply')
    return os.path.exists(a) and (not os.path.exists(ply) or os.path.getmtime(a) >= os.path.getmtime(ply))


def step_times(quality):
    """{step: median seconds} over the finished runs of this quality — every make_asset.json under jobs/ and test/
    that has its total (a job taken off the list still counts: its folder stays)."""
    import glob
    acc = {}
    for f in glob.glob(os.path.join(JOBS, '*', 'make_asset.json')) + glob.glob(os.path.join(ROOT, 'test', '*', 'make_asset.json')):
        try:
            r = json.load(open(f))
        except (OSError, ValueError):
            continue
        if r.get('quality') != quality or 'total' not in r:
            continue
        for k, v in r.get('steps', {}).items():
            acc.setdefault(k, []).append(v)
    return {k: sorted(v)[len(v) // 2] for k, v in acc.items()}


def eta(j, cur, steps, ran):
    """Seconds left for a running job: the expected times of its part's steps still to come plus what the current one
    still needs (its expected time less the time spent in it so far); None while no finished job of this quality exists."""
    est = step_times(j.get('quality'))
    if not est or not j.get('started'):
        return None
    in_cur = max(time.time() - j['started'] - sum(steps.get(s, 0) for s in ran), 0)
    left = sum(est.get(s, 0) for s in part_steps(j) if s not in ran and s != cur)
    return round(left + max(est.get(cur, 0) - in_cur, 0))


_HW = {'t': 0, 'v': None}


def gpus():
    """The NVIDIA GPUs this machine sees (10-20 user: the compute GPU chosen — several cards, an external one): index, name,
    memory (MiB) and UUID. A job names its GPU by UUID (nvidia-smi's order and CUDA's can differ)."""
    try:
        o = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,uuid', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=5).stdout
        return [dict(index=int(i), name=n.strip(), mem=int(float(m)), uuid=u.strip())
                for i, n, m, u in (ln.split(',') for ln in o.strip().splitlines() if ln.count(',') == 3)]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def chosen_gpu(st=None):
    """The GPU the page has chosen (st['gpu'], a UUID), else the first one; None without nvidia-smi."""
    gs = gpus()
    want = (st or load()).get('gpu')
    return next((g for g in gs if g['uuid'] == want), gs[0] if gs else None)


def gpu_env(g):
    """A job's environment for its GPU: only that card visible (every step uses 'the' CUDA device), and the token cap
    in proportion to its memory (TOKEN_CAP 8 000 was set for 8 GB) unless TOKEN_CAP is set by hand."""
    if not g:
        return {}
    env = {'CUDA_VISIBLE_DEVICES': g['uuid']}
    if not os.environ.get('TOKEN_CAP'):
        env['TOKEN_CAP'] = str(int(8000 * g['mem'] / 8192))
    return env


def hardware():
    """CPU / GPU use and memory (the WSL machine's RAM; the GPU from nvidia-smi), cached 2 s."""
    if time.time() - _HW['t'] < 2 and _HW['v']:
        return _HW['v']
    import psutil
    vm = psutil.virtual_memory()
    v = {'cpu': psutil.cpu_percent(None), 'ram': vm.used / 2 ** 30, 'ram_total': vm.total / 2 ** 30}
    try:
        g_ = chosen_gpu()
        o = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
                            '--format=csv,noheader,nounits'] + (['-i', g_['uuid']] if g_ else []),
                           capture_output=True, text=True, timeout=5).stdout
        g, used, tot, temp = [float(x) for x in o.strip().splitlines()[0].split(',')]
        v.update(gpu=g, vram=used / 1024, vram_total=tot / 1024, temp=temp)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    _HW.update(t=time.time(), v=v)
    return v


def command(j):
    jd = os.path.join(JOBS, j['id'])
    sw = j.get('switches') or {}          # (an imported glb's job has none until its first run)
    if j.get('part') == 'analysis':
        # the shape analysis tab: the geometry metadata of the final mesh (shape_analysis.py)
        # (11-01) and then the use-case check (asset_check.py --analysis runs the analysis first)
        return ([PY, *M('asset_check'), jd, '--analysis', str(float(j.get('density') or 1000))]), gpu_env(j.get('gpu'))
    if j.get('imported'):
        # (11-01 user) an imported glb: its shape (closing … analysis) or its texture (its own colours as the volume, the
        # bake, the LODs) — the steps a sheet's views are needed for left out (make_asset --imported)
        cmd = [PY, *M('make_asset'), os.path.join(jd, 'source.glb'), jd, '--length', str(j['length']), '--quality',
               j.get('quality') or 'low', '--rails', '0', '--lines', '0', '--imported',
               '--from', 'texture' if j.get('part') == 'texture' else 'solidify']
        if j.get('part') == 'shape':
            cmd += ['--until', 'analysis']
        if j.get('lods'):
            cmd += ['--lods', j['lods']]
        return cmd, dict(gpu_env(j.get('gpu')), TIME_DETAIL='1')
    cmd = [PY, *M('make_asset'), j['sheet'], jd, '--length', str(j['length']), '--quality', j['quality'],
           '--boxes', os.path.join(jd, 'boxes.json'), '--lines', str(int(sw.get('lines', True))),
           '--top', '1', '--mirror', str(int(sw.get('mirror', True))), '--rails', str(int(sw.get('rails', False))),
           '--fuse', 'hull']
    if sw.get('lod2'):
        cmd.append('--lod2')
    if j.get('lods'):
        cmd += ['--lods', j['lods']]
    if j.get('seed') is not None:
        cmd += ['--seed', str(int(j['seed']))]
    # (10-27) the plan view's turn asked only where the judgment is unsure — not again once chosen or left to it
    cmd += ['--ask-plan', '0' if (j.get('top_rot') is not None or j.get('plan_auto')) else '1']
    if j.get('resume_from'):
        cmd += ['--from', j['resume_from']]        # (이어서 실행: the step it stopped at, the earlier results kept)
    elif j.get('part') == 'texture':
        cmd += ['--from', 'texture']
    if j.get('part') == 'shape':
        cmd += ['--until', 'analysis']
    # the texture's colours: make_asset's one texture line (projection registered + blended, then matched) — no choice (10-18)
    env = {'TIME_DETAIL': '1', 'SAM3_BATCH': '2' if sw.get('sam3_batch', True) else '1'}
    env['PROJ'] = '1' if sw.get('proj', True) else '0'
    env['TEX_MODE'] = 'regions' if sw.get('tex_regions') else 'parts' if sw.get('tex_parts', True) else 'project'
    if sw.get('tex_snap'):
        env['TEX_SNAP'] = '1'
    env['TEX_GS'] = '1' if sw.get('tex_gs', True) else '0'
    if sw.get('tex_repaint'):
        env['TEX_REPAINT'] = '1'
    if sw.get('normal_round'):
        env['NORMAL_ROUND'] = '0.0013'
    if sw.get('hf_online'):
        env['HF_ONLINE'] = '1'
    if j.get('mat_rough') is not None:
        env['MAT_ROUGHNESS'] = str(j['mat_rough'])     # (the settings tab's 재질 거칠기: one value for the surface)
    if j.get('mat_metal') is not None:
        env['MAT_METAL_MAX'] = str(j['mat_metal'])     # (10-29: 금속성 강도 — the metallic map's strength)
    if j.get('seed_pick') is not None:
        env['SEED_PICK'] = str(j['seed_pick'])         # (the settings tab's 시드 후보 수; a fixed seed turns the pick off in make_asset)
    env.update(gpu_env(j.get('gpu')))
    return cmd, env


def finish(j, rc, jd):
    j['ended'] = time.time()
    j.pop('resume_from', None)
    if j['status'] == 'cancelled':
        return
    if rc == 3 and os.path.exists(os.path.join(jd, 'plan_ask.json')):
        # the plan view's turn unsure: back to the check, the choice shown (make_asset --ask-plan)
        j['status'], j['top_ask'] = 'check', True
        j['ask_info'] = json.load(open(os.path.join(jd, 'plan_ask.json')))
        return
    if rc != 0:
        j['status'] = 'failed'
        try:
            j['error'] = open(os.path.join(jd, 'run.out'), encoding='utf-8', errors='replace').read()[-800:]
        except OSError:
            j['error'] = f'exit {rc}'
        return
    j['status'] = 'done'
    try:
        dst_root = paths.local_path(j.get('outdir'))
        if dst_root:
            dst = os.path.join(dst_root, f"{j.get('safe', 'asset')}_{time.strftime('%m%d_%H%M', time.localtime(j['created']))}")
            os.makedirs(dst, exist_ok=True)
            for f in lods_of(jd) + ['shape.glb', 'summary.png', 'panels.png', 'make_asset.json']:
                if os.path.exists(os.path.join(jd, f)):
                    shutil.copy2(os.path.join(jd, f), dst)
            if j.get('sources') and os.path.isdir(os.path.join(jd, 'inputs')):
                # one picture per view: the pictures as given
                shutil.copytree(os.path.join(jd, 'inputs'), os.path.join(dst, 'inputs'), dirs_exist_ok=True)
            # the shape analysis (made in every run since 10-25): its numbers (analysis.json) and the collision pieces a
            # physics engine takes (convex.glb) beside the asset — the other glbs are the tab's views (≈ 200 MB), kept in the job
            for f in ('analysis.json', 'convex.glb'):
                if os.path.exists(os.path.join(jd, 'analysis', f)):
                    shutil.copy2(os.path.join(jd, 'analysis', f), dst)
            if os.path.exists(os.path.join(jd, 'asset_check.json')):         # (11-01: the use-case check)
                shutil.copy2(os.path.join(jd, 'asset_check.json'), dst)
            # the run's records (DIAG_EXT): where it went wrong can be read without the job folder
            # (11-01: a save folder inside the job folder was walked while it was written — diag/…/diag/… without end)
            out_real = os.path.realpath(dst_root)
            for root, dirs, files in os.walk(jd):
                dirs[:] = [d for d in dirs if d not in DIAG_SKIP
                           and os.path.commonpath([os.path.realpath(os.path.join(root, d)), out_real]) != out_real]
                for f in files:
                    src = os.path.join(root, f)
                    if f.endswith(DIAG_EXT) and os.path.getsize(src) <= DIAG_MAX:
                        to = os.path.join(dst, 'diag', os.path.relpath(src, jd))
                        os.makedirs(os.path.dirname(to), exist_ok=True)
                        shutil.copy2(src, to)
            sep = '\\' if '\\' in j['outdir'] else '/'          # (shown the way it was typed: a Windows or a Linux path)
            j['copied_to'] = j['outdir'].rstrip(sep) + sep + os.path.basename(dst)
    except OSError as e:
        j['error'] = f'복사 실패: {e}'


def worker():
    while True:
        with LOCK:
            st = load()
            nxt = next((j for j in sorted(st['jobs'].values(), key=lambda j: j['created']) if j['status'] == 'queued'), None)
            if nxt:
                nxt['status'], nxt['started'] = 'running', time.time()
                save(st)
        if not nxt:
            time.sleep(2)
            continue
        jd = os.path.join(JOBS, nxt['id'])
        clean = True                                   # (10-27: always — no switch)
        if clean:
            drop_caches()
        cmd, env = command(nxt)
        with open(os.path.join(jd, 'run.out'), 'w') as f:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=step_env(dict(os.environ, **env)),
                                 start_new_session=True)        # its own process group: ended as one
            RUNNING[nxt['id']] = p
            rc = p.wait()
        RUNNING.pop(nxt['id'], None)
        try:
            os.killpg(p.pid, signal.SIGKILL)                    # whatever it left behind
        except (ProcessLookupError, PermissionError):
            pass
        if clean:
            drop_caches()
        with LOCK:
            st = load()
            j = st['jobs'].get(nxt['id'])
            if j:
                finish(j, rc, jd)
                save(st)


def mat_num(req, key):
    """A settings-tab number (0–1) from a request, None when empty or out of range."""
    try:
        v = float(req.get(key))
    except (TypeError, ValueError):
        return None
    return v if 0.0 <= v <= 1.0 else None


def mat_rough(req):
    """The settings tab's 재질 거칠기 (0–1) from a request, None when empty or out of range (the generator's own)."""
    try:
        v = float(req.get('mat_rough'))
    except (TypeError, ValueError):
        return None
    return v if 0.0 <= v <= 1.0 else None


def lods_of(jd):
    """The job's LOD glbs, LOD0 first."""
    return sorted((f for f in os.listdir(jd) if re.fullmatch(r'lod\d+\.glb', f)), key=lambda f: int(f[3:-4])) \
        if os.path.isdir(jd) else []


def lods_spec(req):
    """The settings tab's LOD 면 수 (make_asset --lods: LOD0 first, full / a count / a share like 35%), None when empty
    or not of that form (11-01 user: the levels set by the user)."""
    v = re.sub(r'\s+', '', str(req.get('lods') or ''))
    ok = v and all(re.fullmatch(r'full|\d+|\d+(\.\d+)?%', x) for x in v.split(','))
    return v if ok and len(v.split(',')) <= 6 else None


def seed_pick(req):
    """The settings tab's 시드 후보 수 (1–10) from a request, None when empty or out of range (the generator's own, 5)."""
    try:
        v = int(req.get('seed_pick'))
    except (TypeError, ValueError):
        return None
    return v if 1 <= v <= 10 else None


def read_panels(jd, sheet, name='panels'):
    """panels.py on one picture (the model server when it is up, else a process of its own) → (its json, the run)."""
    args = [sheet, os.path.join(jd, name + '.json'), os.path.join(jd, name + '.png')]
    env = step_env(dict(os.environ, DEPTH_CACHE=os.path.join(jd, 'depth_cache'),
                        I3D_DEPTH_SOCK=model_server('mono') or '', **gpu_env(chosen_gpu())))
    code = serve.call(model_server('main', wait=120), 'image_to_3d.views.panels', args, env,
                      os.path.join(jd, name + '.log'), cwd=ROOT)
    if code is None:           # (no model server: a process of its own, as before)
        r = subprocess.run([PY, *M('panels'), *args], capture_output=True, text=True, env=env)
    else:
        r = subprocess.CompletedProcess(args, code, '', open(os.path.join(jd, name + '.log'), errors='replace').read())
    try:
        return json.load(open(os.path.join(jd, name + '.json'))), r
    except (OSError, ValueError):
        return {}, r


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype='application/json; charset=utf-8'):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == '/':
            return self.send(200, PAGE, 'text/html; charset=utf-8')
        if u.path == '/api/hw':
            return self.send(200, hardware())
        if u.path == '/api/jobs':
            st = load()
            out = []
            for j in sorted(st['jobs'].values(), key=lambda j: j['created'], reverse=True):
                jd = os.path.join(JOBS, j['id'])
                cur, steps, peaks, ran = progress(jd)
                vmax = max((v.get('vramPeakMiB', 0) for v in peaks.values()), default=0)
                # (11-01 user) the run's own share apart from the card's whole use (older records: peak − before)
                vown = max((v.get('vramOwnMiB', v.get('vramPeakMiB', 0) - v.get('vramBeforeMiB', 0)) for v in peaks.values()), default=0)
                j = dict({'views': [], 'label': j.get('name', ''), 'status': 'check'}, **j)
                ps = part_steps(j)
                shape_ok, tex_ok = made(jd)
                out.append(dict(j, step=cur, done=len([s for s in ran if s in ps]), total=len(ps),
                                seconds=round(sum(steps.values())), vram=vmax, vram_own=vown, shape_ok=shape_ok, tex_ok=tex_ok,
                                shape_glb=shape_ok and os.path.exists(os.path.join(jd, 'shape.glb')), lods=lods_of(jd),
                                ana_ok=analysed(jd), chk_ok=os.path.exists(os.path.join(jd, 'asset_check.json')),
                                eta=eta(j, cur, steps, ran) if j['status'] == 'running' else None))
            g_ = chosen_gpu(st)
            return self.send(200, {'jobs': out, 'outdir': st.get('outdir', ''), 'steps': STEPS, 'gpus': gpus(),
                                   'gpu': g_['uuid'] if g_ else None,
                                   'switches': {k: v[0] for k, v in SWITCHES.items()}})
        m = re.match(r'/api/job/([\w.-]+)/analysis/([\w.]+)$', u.path)
        if m and m.group(2) in ANALYSIS:
            f = os.path.join(JOBS, m.group(1), 'analysis', m.group(2))
            if os.path.exists(f):
                return self.send(200, open(f, 'rb').read(), 'application/json' if f.endswith('.json') else 'model/gltf-binary')
            return self.send(404, {'error': 'not yet'})
        m = re.match(r'/api/job/([\w.-]+)/pic/(\d+)$', u.path)
        if m:
            # one picture of a multi-image job (the view boxes are drawn on it)
            j = load()['jobs'].get(m.group(1))
            fs = (j or {}).get('sources') or []
            if int(m.group(2)) < len(fs) and os.path.exists(fs[int(m.group(2))]):
                f = fs[int(m.group(2))]
                ctype = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.bmp': 'image/bmp',
                         '.gif': 'image/gif'}.get(os.path.splitext(f)[1].lower(), 'image/png')
                return self.send(200, open(f, 'rb').read(), ctype)
            return self.send(404, {'error': 'no such picture'})
        m = re.match(r'/api/job/([\w.-]+)/(sheet|log|file/([\w.]+))$', u.path)
        if m:
            jid, what, name = m.group(1), m.group(2), m.group(3)
            jd = os.path.join(JOBS, jid)
            if what == 'sheet':
                j = load()['jobs'].get(jid)
                if j and os.path.exists(j['sheet']):
                    return self.send(200, open(j['sheet'], 'rb').read(), 'image/png')
            elif what == 'log':
                txt = ''
                for f in ('run.out', 'make_asset.log'):
                    try:
                        txt += f'==== {f}\n' + open(os.path.join(jd, f), encoding='utf-8', errors='replace').read()[-6000:] + '\n'
                    except OSError:
                        pass
                return self.send(200, txt, 'text/plain; charset=utf-8')
            elif (name in ('shape.glb', 'summary.png', 'panels.png', 'make_asset.json', 'asset_check.json')
                  or re.fullmatch(r'lod\d+\.glb', name)) and \
                    os.path.exists(os.path.join(jd, name)):
                ctype = {'.glb': 'model/gltf-binary', '.png': 'image/png', '.json': 'application/json'}[os.path.splitext(name)[1]]
                return self.send(200, open(os.path.join(jd, name), 'rb').read(), ctype)
            return self.send(404, {'error': 'not yet'})
        return self.send(404, {'error': 'no such page'})

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        if u.path == '/api/gpu':
            # the compute GPU for the jobs made from now on (a queued job keeps the one it was made with)
            req = json.loads(body or b'{}')
            with LOCK:
                st = load()
                st['gpu'] = req.get('uuid')
                save(st)
            return self.send(200, {'gpu': st['gpu']})
        if u.path == '/api/pickdir':
            # the save folder chosen in the desktop's own folder dialog (a page cannot read a local path itself)
            return self.send(200, {'path': paths.pick_dir()})
        if u.path == '/api/upload' and self.headers.get('X-Sizes'):
            # one picture per view (10-21 user, the multi-image toggle): X-Filenames + X-Sizes, the files one after
            # another in the body. Each picture read on its own by panels.py — the object's box without the background,
            # as a sheet's (a photo's other things may come as boxes too: off) — the largest box's role first by the
            # order given (front, side, rear, plan), then the person's choice; no reading across the pictures
            sizes = [int(x) for x in self.headers['X-Sizes'].split(',') if x]
            names = json.loads(urllib.parse.unquote(self.headers.get('X-Filenames', '[]')))
            if not sizes or len(names) != len(sizes) or sum(sizes) != len(body):
                return self.send(400, {'error': '여러 장 업로드가 어긋났습니다'})
            from PIL import Image, ImageOps
            stems = [os.path.splitext(n)[0] for n in names]
            label = os.path.commonprefix(stems).rstrip(' _-.') if len(names) > 1 else stems[0]
            label = label if len(label) >= 2 else stems[0]           # (셔틀_front + 셔틀_side → 셔틀)
            safe = re.sub(r'[^\w가-힣-]+', '_', label).strip('_')[:40] or 'asset'
            jid = time.strftime('%Y%m%d_%H%M%S') + '_' + (re.sub(r'[^A-Za-z0-9_]', '', safe)[:20] or 'asset')
            jd = os.path.join(JOBS, jid)
            os.makedirs(os.path.join(jd, 'inputs'), exist_ok=True)
            files, views, at, errs = [], [], 0, []
            for i, (n, k) in enumerate(zip(names, sizes)):
                stem, ext = os.path.splitext(n)
                stem = re.sub(r'[^\w가-힣-]+', '_', stem).strip('_')[:40] or 'view'
                f = os.path.join(jd, 'inputs', f'{i + 1}_{stem}{ext.lower() or ".png"}')
                open(f, 'wb').write(body[at:at + k])
                at += k
                try:
                    im = Image.open(f)
                    if im.getexif().get(0x0112, 1) != 1:
                        # a phone photo turned by its EXIF tag: written upright, the way the page shows it
                        f = os.path.splitext(f)[0] + '.png'
                        im = ImageOps.exif_transpose(im)
                        im.save(f)
                    w, h = im.size
                except OSError as e:
                    return self.send(400, {'error': f'그림을 읽지 못했습니다: {n} ({e})'})
                files.append(f)
                pj, r = read_panels(jd, f, f'panels_{i + 1}')
                if r.returncode:
                    errs.append(f'{n}: {r.stderr[-200:]}')
                area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
                boxes = sorted((r_['box'] for r_ in pj.get('regions', [])), key=area, reverse=True) or [[0, 0, w, h]]
                role = ('front', 'side', 'rear', 'top')[i] if i < 4 else 'off'
                for k, b in enumerate(boxes):
                    views.append(dict(index=len(views), pic=i, box=b, role=role if k == 0 else 'off',
                                      on=k == 0 and role != 'off', file=f, src=n))
            job = {'id': jid, 'name': names[0] if len(names) == 1 else f'{names[0]} 외 {len(names) - 1}장', 'label': label,
                   'safe': safe, 'length': 0, 'sheet': files[0], 'sources': files, 'created': time.time(),
                   'status': 'check', 'views': views, 'flip': False, 'panels_error': '\n'.join(errs)[-400:], 'problem': ''}
            with LOCK:
                st = load()
                st['jobs'][jid] = job
                save(st)
            return self.send(200, job)
        if u.path == '/api/upload':
            name = urllib.parse.unquote(self.headers.get('X-Filename', 'sheet.png'))
            ext = os.path.splitext(name)[1].lower() or '.png'
            label = os.path.splitext(name)[0]
            safe = re.sub(r'[^\w가-힣-]+', '_', label).strip('_')[:40] or 'asset'
            jid = time.strftime('%Y%m%d_%H%M%S') + '_' + (re.sub(r'[^A-Za-z0-9_]', '', safe)[:20] or 'asset')
            jd = os.path.join(JOBS, jid)
            os.makedirs(jd, exist_ok=True)
            if ext == '.glb':
                # a glb from anywhere (10-25 user: to analyse it — another tool's asset beside ours): a job with a shape and
                # nothing to generate; its 형상 분석 button in the job list makes the analysis
                try:
                    length = import_glb(jd, body)
                except Exception as e:
                    shutil.rmtree(jd, ignore_errors=True)
                    return self.send(400, {'error': f'glb를 읽지 못했습니다: {str(e)[:200]}'})
                job = {'id': jid, 'name': name, 'label': label, 'safe': safe, 'length': length, 'sheet': '', 'created': time.time(),
                       'status': 'done', 'views': [], 'imported': True}
                with LOCK:
                    st = load()
                    st['jobs'][jid] = job
                    save(st)
                return self.send(200, job)
            sheet = os.path.join(jd, 'sheet' + ext)
            open(sheet, 'wb').write(body)
            pj, r = read_panels(jd, sheet)
            regions = pj.get('regions', [])
            views = [dict(index=r_['index'], box=r_['box'], role=r_.get('kind') if r_.get('kind') in ROLES else 'off',
                          on=r_.get('kind') in ROLES, bow_right=r_.get('bow_right'), nose=r_.get('nose_by')) for r_ in regions]
            job = {'id': jid, 'name': name, 'label': label, 'safe': safe, 'length': 0, 'sheet': sheet, 'created': time.time(),
                   'status': 'check', 'views': views, 'flip': bool(pj.get('side_flip', False)),
                   'panels_error': r.stderr[-400:] if r.returncode else '',
                   # the read held back (side direction unsure) or a view missing: the page asks the user once
                   'side_nose': pj.get('side_nose'), 'problem': pj.get('problem', '')}
            with LOCK:
                st = load()
                st['jobs'][jid] = job
                save(st)
            return self.send(200, job)
        m = re.match(r'/api/job/([\w.-]+)/(start|cancel|delete|resume|texture|analyze)$', u.path)
        if not m:
            return self.send(404, {'error': 'no such action'})
        jid, act = m.groups()
        with LOCK:
            st = load()
            j = st['jobs'].get(jid)
            if not j:
                return self.send(404, {'error': 'no such job'})
            if act == 'resume':
                # a failed or cancelled job again from the step it stopped at (make_asset --from; its earlier outputs stay)
                if j['status'] not in ('failed', 'cancelled'):
                    return self.send(409, {'error': '실패하거나 취소된 작업만 이어서 실행할 수 있습니다'})
                cur, _, _, _ = progress(os.path.join(JOBS, jid))
                j['resume_from'] = cur if cur in part_steps(j) else part_steps(j)[0]
                j['status'], j['error'] = 'queued', ''
                save(st)
                return self.send(200, {'ok': True, 'from': j['resume_from']})
            if act == 'texture':
                # the texture on the shape this job made (make_asset --from texture: texture, bake, LOD)
                if j['status'] in ('queued', 'running'):
                    return self.send(409, {'error': '이미 대기 중이거나 실행 중입니다'})
                if not made(os.path.join(JOBS, jid))[0]:
                    return self.send(409, {'error': '형상을 먼저 만들어 주세요'})
                j.pop('resume_from', None)
                j.update(part='texture', status='queued', error='', copied_to='', gpu=chosen_gpu(st),
                         mat_rough=mat_rough(json.loads(body or b'{}')), mat_metal=mat_num(json.loads(body or b'{}'), 'mat_metal'),
                         lods=lods_spec(json.loads(body or b'{}')))
                save(st)
                return self.send(200, j)
            if act == 'analyze':
                # the job list's 형상 분석 (10-25 user): an imported glb, or a job made before the analysis was part of the
                # run — the analysis alone, queued like a run (it uses the GPU); density ANA_DENSITY's default
                if j['status'] in ('queued', 'running'):
                    return self.send(409, {'error': '이미 대기 중이거나 실행 중입니다'})
                if not made(os.path.join(JOBS, jid))[0]:
                    return self.send(409, {'error': '형상이 있는 작업만 분석할 수 있습니다'})
                j.pop('resume_from', None)
                j.update(part='analysis', density=1000.0, gpu=chosen_gpu(st), status='queued', error='', copied_to='')
                save(st)
                return self.send(200, j)
            if act == 'cancel':
                if j['status'] in ('queued', 'check'):
                    j['status'] = 'cancelled'
                elif j['status'] == 'running':
                    j['status'] = 'cancelled'
                    p = RUNNING.get(jid)
                    if p:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            pass
                save(st)
                return self.send(200, {'ok': True})
            if act == 'delete':
                if j['status'] == 'running':
                    return self.send(409, {'error': '실행 중인 작업은 먼저 취소해 주세요'})
                del st['jobs'][jid]
                save(st)
                return self.send(200, {'ok': True})
            req = json.loads(body or b'{}')
            if j.get('imported'):
                # (11-01 user) an imported glb's shape made by this pipeline: closed, reduced, analysed and checked
                # (make_asset --imported: solidify … analysis); its texture is the [텍스처 생성] button's
                if j['status'] in ('queued', 'running'):
                    return self.send(409, {'error': '이미 대기 중이거나 실행 중입니다'})
                sw = {k: bool(req.get('switches', {}).get(k, v[0])) for k, v in SWITCHES.items()}
                j.pop('resume_from', None)
                j.update(part='shape', quality=req.get('quality', 'low'), switches=sw, outdir=(req.get('outdir') or '').strip(),
                         status='queued', error='', copied_to='', gpu=chosen_gpu(st), lods=lods_spec(req),
                         label=(req.get('label') or j['label']).strip())
                st['outdir'] = j['outdir']
                save(st)
                return self.send(200, j)
            if j['status'] not in ('check', 'failed', 'cancelled', 'done'):
                return self.send(409, {'error': '이미 대기 중이거나 실행 중입니다'})
            if float(req.get('length') or 0) <= 0:
                return self.send(400, {'error': '실제 크기(가장 긴 변, m)를 적어 주세요'})
            views = {v['index']: v for v in j['views']}
            boxes = {}
            for v in req.get('views', []):
                if v.get('on') and v.get('role') in ROLES and v['index'] in views:
                    if v['role'] in boxes:
                        return self.send(400, {'error': f"'{v['role']}' 역할이 두 상자에 있습니다"})
                    boxes[v['role']] = views[v['index']]['box']
                    if views[v['index']].get('file'):
                        boxes.setdefault('files', {})[v['role']] = views[v['index']]['file']   # (one picture per view)
                    if v['role'] == 'side_mirror':
                        b = views[v['index']].get('bow_right')
                        if (views[v['index']].get('nose') or '').startswith('unsure'):
                            b = None                                       # its own read held back: follow the side
                        boxes['mirror_flip'] = (not b) if b is not None else not bool(req.get('flip'))
            if 'front' not in boxes:
                return self.send(400, {'error': '정면은 켜져 있어야 합니다'})
            boxes['side_flip'] = bool(req.get('flip'))
            if 'top' in boxes and req.get('top_rot') in (0, 90, 180, 270):
                boxes['top_rot'] = int(req['top_rot'])         # (10-27: chosen in the page — make_asset turns the plan)
            plan_auto = req.get('top_rot') == 'auto'          # (asked, and left to the judgment)
            json.dump(boxes, open(os.path.join(JOBS, jid, 'boxes.json'), 'w'), indent=1)
            label = (req.get('label') or j['label']).strip()
            sw = {k: bool(req.get('switches', {}).get(k, v[0])) for k, v in SWITCHES.items()}
            j.update(views=[dict(views[v['index']], role=v.get('role'), on=bool(v.get('on'))) for v in req.get('views', [])
                            if v['index'] in views],
                     flip=bool(req.get('flip')), top_rot=boxes.get('top_rot'), plan_auto=plan_auto, nose_ok=True, label=label, safe=re.sub(r'[^\w가-힣-]+', '_', label).strip('_')[:40] or 'asset',
                     length=float(req['length']), quality=req.get('quality', 'low'), part='shape',
                     seed=int(req['seed']) if req.get('seed') not in (None, '') else None, switches=sw,
                     outdir=(req.get('outdir') or '').strip(), status='queued', error='', copied_to='', gpu=chosen_gpu(st),
                     mat_rough=mat_rough(req), mat_metal=mat_num(req, 'mat_metal'), seed_pick=seed_pick(req),
                     lods=lods_spec(req))
            st['outdir'] = j['outdir']
            save(st)
            return self.send(200, j)


PAGE = r'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>2D → 3D 에셋 생성기</title>
<script type="module" src="https://unpkg.com/@google/model-viewer@3.5.0/dist/model-viewer.min.js"></script>
<style>
:root{--bg:#15171c;--panel:#1d2027;--line:#30343d;--fg:#e4e6eb;--dim:#9aa0ab;--acc:#3b82f6;--ok:#22c55e;--bad:#ef4444}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui,'Malgun Gothic',sans-serif;height:100vh;
display:grid;grid-template-columns:290px 1fr 330px;gap:8px;padding:8px}
section{background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:auto;display:flex;flex-direction:column}
h3{margin:0 0 6px;font-size:13px;color:var(--dim);font-weight:600}.blk{padding:10px 12px;border-bottom:1px solid var(--line)}
input,select,button{background:#11131a;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:6px 8px;font:inherit}
input[type=checkbox]{padding:0}button{cursor:pointer}button.pri{background:var(--acc);border-color:var(--acc);font-weight:600}
button:disabled{opacity:.45;cursor:default}.w{width:100%}.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
#drop{border:2px dashed var(--line);border-radius:8px;padding:18px;text-align:center;color:var(--dim);cursor:pointer}
#drop.on{border-color:var(--acc);color:var(--fg)}.seg{display:flex}.seg button{flex:1;border-radius:0}.seg button:first-child{border-radius:6px 0 0 6px}
.seg button:last-child{border-radius:0 6px 6px 0}.seg button.sel{background:var(--acc);border-color:var(--acc)}
.tabs{display:flex;border-bottom:1px solid var(--line)}.tabs button{border:0;border-radius:0;background:none;padding:9px 14px;color:var(--dim)}
.tabs button.sel{color:var(--fg);border-bottom:2px solid var(--acc)}.pane{display:none;flex:1;min-height:0;overflow:auto;padding:10px}.pane.sel{display:block}table.ana{border-collapse:collapse;margin:6px 0;font-size:12px;width:100%}table.ana td,table.ana th{border:1px solid var(--line,#444);padding:3px 6px;text-align:left}
#stage{position:relative;display:inline-block}#stage img{display:block}
.ask{border:1px solid #f59e0b;background:rgba(245,158,11,.08);border-radius:6px;padding:10px 12px;margin:-24px 0 12px}
.ask button.on,.toprot button.on{outline:3px solid #ffd84a}.toprot{margin-top:8px}.toprot .opts{display:flex;gap:10px;flex-wrap:wrap;align-items:flex-end;margin-top:6px}.toprot figure{margin:0;text-align:center}
.ask .opts{display:flex;gap:14px;flex-wrap:wrap;align-items:flex-end;margin-top:8px}.ask figure{margin:0;text-align:center}
.ask canvas{display:block;border:2px solid #444;border-radius:4px;background:#111}.ask button canvas{cursor:pointer}
.ask button{background:none;border:0;padding:0;color:inherit}.ask button:hover canvas{border-color:#f59e0b}.ask.done{border-color:#555;background:none;padding:6px 12px}
.box{position:absolute;border:2px solid #22d3ee;border-radius:2px}.box.off{border-color:#555;border-style:dashed;background:rgba(0,0,0,.45)}
.tag{position:absolute;left:-2px;top:-30px;display:flex;gap:4px;align-items:center;background:#0e7490;padding:2px 4px;border-radius:4px;white-space:nowrap}
.box.off .tag{background:#444}.tag select{padding:1px 4px}.tog{position:relative;width:34px;height:18px;border-radius:9px;background:#555;cursor:pointer;flex:none}
.tog::after{content:'';position:absolute;top:2px;left:2px;width:14px;height:14px;border-radius:50%;background:#fff;transition:.15s}
.tog.on{background:var(--ok)}.tog.on::after{left:18px}#mode .tog{background:var(--acc)}#thumb .strip{display:flex;gap:4px;flex-wrap:wrap}
#thumb .strip img{height:52px;max-width:31%;object-fit:contain;border:1px solid var(--line);border-radius:4px;background:#0f1115}
#stage.multi{display:flex;flex-wrap:wrap;gap:40px 12px;padding-top:34px}#stage .pic{position:relative;max-width:calc(50% - 6px)}
#stage .pic img{display:block}#stage .pic .fn{font-size:11px;color:var(--dim);margin-top:2px}model-viewer{width:100%;height:62vh;background:#0f1115;border-radius:8px}
.card{border:1px solid var(--line);border-radius:8px;padding:8px;margin-bottom:8px;cursor:pointer}.card.sel{border-color:var(--acc)}
.card.need{border:2px solid #f59e0b;background:rgba(245,158,11,.08)}.card.need .st.check{color:#f59e0b;font-weight:bold}
.bar{height:6px;background:#2a2e37;border-radius:3px;overflow:hidden;margin:6px 0}.bar i{display:block;height:100%;background:var(--acc)}
.st{font-size:12px;color:var(--dim)}.done{color:var(--ok)}.failed,.cancelled{color:var(--bad)}pre{white-space:pre-wrap;font-size:11px;margin:0}
label.sw{display:flex;gap:8px;align-items:flex-start;padding:5px 0;border-bottom:1px solid #262a32}label.sw small{color:var(--dim);display:block}
</style></head><body>
<section>
 <div class="blk"><h3>입력 이미지</h3><div class="row" id="mode" style="margin-bottom:8px"><span id="m_single">단일 이미지</span>
  <span class="tog" id="multi" title="단일: 턴어라운드 시트 한 장 · 멀티: 시점마다 그림 한 장"></span><span id="m_multi" class="st">멀티 이미지</span></div>
  <div id="drop"></div>
  <input type="file" id="file" accept="image/*,.glb" multiple hidden><div id="thumb" class="st" style="margin-top:6px"></div></div>
 <div class="blk"><h3>3D 모델 불러오기</h3><div class="row"><button id="glbbtn">glb 불러오기</button>
  <small class="st">다른 도구로 만든 glb — 형상 정리·분석과 텍스처를 이 파이프라인으로</small></div>
  <input type="file" id="glbfile" accept=".glb" multiple hidden></div>
 <div class="blk"><h3>이름 · 실제 크기</h3><div class="row"><input id="label" class="w" placeholder="이름"></div>
  <div class="row" style="margin-top:6px"><input id="length" type="number" step="0.01" min="0" style="width:90px" placeholder="m"> m <small class="st">가장 긴 변</small></div></div>
 <div class="blk"><h3>해상도</h3><div class="seg"><button data-q="low" class="sel">저해상도</button><button data-q="high">고해상도</button></div></div>
 <div class="blk"><h3>난수</h3><div class="row"><label><input type="checkbox" id="seedfix"> 고정</label>
  <input id="seed" type="number" min="0" style="width:140px" disabled placeholder="체크를 풀면 무작위"></div></div>
 <div class="blk"><h3>저장 경로</h3><div class="row"><input id="outdir" style="flex:1;min-width:0" placeholder="예: F:\에셋\비행기">
  <button id="pickdir">폴더 선택</button></div></div>
 <div class="blk" style="margin-top:auto"><button id="go" class="pri w" disabled>형상 생성</button>
  <button id="tex" class="pri w" style="margin-top:6px" disabled>텍스처 생성</button>
  <div class="st" style="margin-top:4px">형상을 먼저 만들고, 확인한 뒤 텍스처를 입힙니다</div><div id="msg" class="st" style="margin-top:6px"></div></div>
</section>
<section>
 <div class="tabs" id="ctabs"><button data-t="views" class="sel">시점 선택</button><button data-t="result">결과</button><button data-t="analysis">형상 분석</button><button data-t="check">검증</button><span id="hw" class="st" style="margin-left:auto;padding:9px 12px"></span></div>
 <div class="pane sel" id="p_views"><div class="row" style="margin-bottom:34px"><label><input type="checkbox" id="flip"> 측면 좌우 뒤집기</label>
  <small class="st">측면도는 앞쪽이 왼쪽이어야 합니다 · 상자마다 역할과 켜기/끄기 — 그 시점이 없는 시트는 끄면 됩니다</small></div>
  <div id="ask"></div><div id="stage"><div class="st">왼쪽에 시트 그림을 넣으면 판별된 시점이 여기 나옵니다.</div></div></div>
 <div class="pane" id="p_result"><div id="res" class="st">작업 목록에서 끝난 작업을 고르면 결과가 여기 나옵니다.</div></div>
 <div class="pane" id="p_analysis"><div id="ana" class="st">작업 목록에서 형상이 만들어진 작업을 고르면 형상 분석(지오메트리 메타데이터)이 여기 나옵니다.</div></div>
 <div class="pane" id="p_check"><div id="chk" class="st">작업 목록에서 작업을 고르면 용도별 검증(3D 프린팅·PC/WebGL·모바일·물리)이 여기 나옵니다.</div></div>
</section>
<section>
 <div class="tabs" id="rtabs"><button data-t="jobs" class="sel">작업</button><button data-t="settings">설정</button><button data-t="log">로그</button></div>
 <div class="pane sel" id="p_jobs"></div><div class="pane" id="p_settings"></div><div class="pane" id="p_log"><pre id="log"></pre></div>
</section>
<script>
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const KO={analysis:'형상 분석',panels:'판별',views:'입력 준비',cameras:'카메라',witness:'깊이 증인',struct:'구조',generate:'1차 생성',project:'그림 투영',splat:'3DGS 근거',integrate:'4단계 통합',regen:'4단계 재생성',parts:'부품',relations:'관계',
 texture:'텍스처',repair:'5단계',shape:'6단계',solidify:'닫힌 표면',rails:'난간',qem:'면 줄이기',tubes:'관',lines:'가는 선',bake:'굽기',lod:'LOD',sheet:'요약'};
const STATUS={check:'시점 확인 대기',queued:'대기',running:'실행 중',done:'완료',failed:'실패',cancelled:'취소'};
const PART={shape:'형상',texture:'텍스처'};
// the plan view's turn asked in the middle of a run (exit 3): the job back at the check, waiting on the person
const topWait=j=>j.status==='check'&&!!j.top_ask&&!j.imported;
const stLabel=j=>topWait(j)?'톱뷰 방향 선택 필요':(PART[j.part]&&['queued','running','done','failed','cancelled'].includes(j.status)?PART[j.part]+' ':'')+(STATUS[j.status]||j.status);
const canGo=j=>['check','failed','cancelled','done'].includes(j.status),canTex=j=>j.shape_ok&&!['queued','running'].includes(j.status);
const askTop=j=>!!j.top_ask&&topRot===null;
function buttons(j){$('#go').disabled=j.imported?['queued','running'].includes(j.status):(!canGo(j)||askNose(j)||askTop(j));$('#tex').disabled=j.imported?['queued','running'].includes(j.status):!canTex(j);}
const ROLE={front:'정면',side:'측면',rear:'후면',side_mirror:'대칭 측면',top:'평면도',off:'(없음)'};
const SW={lines:['가는 선 복원','와이어·지지대를 실제 굵기로'],
 mirror:['좌우 대칭','6단계가 없을 때 상자 대칭'],rails:['곧은 난간','선박용'],lod2:['LOD2 만들기','8 %, 1024 텍스처'],
 sam3_batch:['SAM 3 묶음 질의','2개씩 (끄면 1개씩, 조금 느림)'],proj:['그림 투영 보정','정사영 도면이 분명하면 1차 형상 깊이로 20° 리그에 맞춰 다시 그림 (끄면 판정만)'],hf_online:['모델 내려받기 허용','새 PC 첫 실행'],
 tex_parts:['텍스처: 부품 단위 칠하기','기본 — 3D 부품마다 여러 시점의 관측 색을 묶어, 영역마다 한 색·거칠기·금속성으로 칠함(가는 부재는 가까운 물체 픽셀을 읽음). 끄면 기존 붙이기, 영역 투표를 켜면 그쪽'],tex_regions:['텍스처: 영역 투표 방식','시험 — 영역별 여러 시점 투표로 다시 칠하기 (끄면 기존 붙이기)'],tex_snap:['텍스처: 팔레트 색으로 맞추기','시험 — 영역 투표 방식에서 색을 팔레트로 고정'],
 tex_gs:['텍스처: 3DGS 보조','영역 투표 방식에서 증거가 한 시점뿐인 영역만 다른 시점 3DGS 참고'],tex_repaint:['텍스처: 팔레트 다시 칠하기(T1·T1b)','시험 — 기존 붙이기 방식 위에 팔레트·패널 다수결'],
 normal_round:['모서리 음영 마감','노멀 맵에서 모서리를 약 1칸 둥글게'],
 };
let J=[],waitTop=new Set(),sel=null,q='low',sw={},views=[],edited=null,shown='',sure=false,topRot=null;
const od=$('#outdir');
try{od.value=localStorage.getItem('outdir')||'';sw=JSON.parse(localStorage.getItem('switches')||'{}')}catch(e){}
od.onchange=()=>{try{localStorage.setItem('outdir',od.value)}catch(e){}};
$('#pickdir').onclick=async()=>{$('#msg').textContent='Windows 폴더 선택 창을 확인하세요';
 const r=await fetch('/api/pickdir',{method:'POST'});const o=await r.json();if(o.path){od.value=o.path;od.onchange();}$('#msg').textContent='';};
function tabs(id){$$('#'+id+' button').forEach(b=>b.onclick=()=>{$$('#'+id+' button').forEach(x=>x.classList.toggle('sel',x===b));
 const ps=[...b.parentElement.parentElement.querySelectorAll('.pane')];ps.forEach(p=>p.classList.toggle('sel',p.id==='p_'+b.dataset.t));if(b.dataset.t==='log')log();if(b.dataset.t==='views'){const j=J.find(x=>x.id===sel);if(j&&!j.imported)drawViews(j);}if(b.dataset.t==='analysis'){anaShown='';analysis(J.find(x=>x.id===sel));}if(b.dataset.t==='check'){chkShown='';checkView(J.find(x=>x.id===sel));}})}
tabs('ctabs');tabs('rtabs');const show=(t,k)=>$(`#${t} button[data-t=${k}]`).click();
$$('.seg button').forEach(b=>b.onclick=()=>{q=b.dataset.q;$$('.seg button').forEach(x=>x.classList.toggle('sel',x===b))});
$('#seedfix').onchange=e=>{$('#seed').disabled=!e.target.checked;if(e.target.checked&&!$('#seed').value)$('#seed').value=Math.floor(Math.random()*2**31)};
// the input (10-21 user): single — one turnaround sheet a job (several files: a job each); multi — one picture per
// view (a front, a side, …), all the files one job, each picture one box chosen the same way
let multi=false;try{multi=localStorage.getItem('multi')==='1'}catch(e){}
function drawMode(){$('#multi').classList.toggle('on',multi);$('#m_single').className=multi?'st':'';$('#m_multi').className=multi?'':'st';
 $('#drop').innerHTML=multi?'시점별 그림을 한꺼번에 끌어다 놓거나 눌러서 고르기<br><small>정면·측면·후면·평면도 등 — 모두 작업 하나 (넣은 순서대로 정면·측면·후면·평면도)</small>'
  :'시트 그림을 끌어다 놓거나 눌러서 고르기<br><small>여러 장 가능 — 장마다 작업이 하나씩</small>';}
$('#multi').onclick=()=>{multi=!multi;try{localStorage.setItem('multi',multi?'1':'0')}catch(e){}drawMode()};drawMode();
const drop=$('#drop');drop.onclick=()=>$('#file').click();$('#file').onchange=e=>up([...e.target.files]);
drop.ondragover=e=>{e.preventDefault();drop.classList.add('on')};drop.ondragleave=()=>drop.classList.remove('on');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('on');up([...e.dataTransfer.files])};
// (11-02 user) a glb's own button: the import was only the picture box taking a .glb, not to be found
$('#glbbtn').onclick=()=>$('#glbfile').click();$('#glbfile').onchange=async e=>{await up([...e.target.files]);e.target.value='';};
function thumb(src,name){$('#thumb').innerHTML=src?`<img src="${src}" style="max-width:100%;max-height:110px;border:1px solid var(--line);border-radius:4px;display:block"><div>${name||''}</div>`:'';}
const strip=(srcs,note)=>$('#thumb').innerHTML=`<div class="strip">${srcs.map(s=>`<img src="${s}">`).join('')}</div><div>${note}</div>`;
async function up(fs){if(!fs.length)return;
 // a .glb: imported as a job to analyse (10-25), whatever the mode; the pictures go on as before
 const gl=fs.filter(f=>/\.glb$/i.test(f.name));fs=fs.filter(f=>!/\.glb$/i.test(f.name));
 for(const f of gl){$('#msg').textContent='glb 불러오는 중: '+f.name;const r=await fetch('/api/upload',{method:'POST',headers:{'X-Filename':encodeURIComponent(f.name)},body:f});
  const j=await r.json();$('#msg').textContent=r.ok?'불러왔습니다 — 작업 목록의 [형상 분석]으로 분석합니다':j.error;if(r.ok){await refresh();pick(j.id);}}
 if(!fs.length){$('#file').value='';return;}
 if(multi){$('#msg').textContent=`시점 판별 중: ${fs.length}장`;strip(fs.map(f=>URL.createObjectURL(f)),fs.length+'장 (판별 중)');
  const r=await fetch('/api/upload',{method:'POST',headers:{'X-Filenames':encodeURIComponent(JSON.stringify(fs.map(f=>f.name))),
   'X-Sizes':fs.map(f=>f.size).join(',')},body:new Blob(fs)});const j=await r.json();
  $('#msg').textContent=r.ok?'':j.error;if(r.ok){await refresh();pick(j.id);}$('#file').value='';return;}
 for(const f of fs){$('#msg').textContent='시점 판별 중: '+f.name;thumb(URL.createObjectURL(f),f.name+' (판별 중)');
 const r=await fetch('/api/upload',{method:'POST',headers:{'X-Filename':encodeURIComponent(f.name)},body:f});const j=await r.json();
 await refresh();pick(j.id);} $('#msg').textContent='';}
function pick(id){sel=id;const j=J.find(x=>x.id===id);if(!j)return;edited=null;if(j.imported){thumb('',(j.name||j.label)+' (불러온 glb)');views=[];$('#stage').className='';$('#stage').innerHTML='<div class="st">불러온 glb — 시점 그림 없음. [형상 생성] = 이 메시를 닫고 줄이고 다듬어 분석·검증까지(형상 정리), [텍스처 생성] = 원본 색을 새 UV에 다시 굽고 LOD까지(형상 정리 전이면 원본 형상 그대로). 결과·형상 분석·검증 탭에서 봅니다.</div>';$('#label').value=j.label||'';$('#length').value=j.length||'';drawJobs();buttons(j);result(j);show('ctabs','result');return;}if(j.sources)strip(j.sources.map((_,i)=>`/api/job/${j.id}/pic/${i}`),j.name||j.label);else thumb('/api/job/'+j.id+'/sheet',j.name||j.label);views=j.views.map(v=>({...v}));$('#flip').checked=!!j.flip;sure=false;topRot=(j.top_rot??null);
 $('#label').value=j.label||'';$('#length').value=j.length||'';drawViews(j);drawJobs();
 buttons(j);
 if(j.shape_ok){result(j);show('ctabs','result')}else{show('ctabs','views')}}
// the picture scaled up or down to fill the pane (the boxes follow its clientWidth); a hidden pane leaves it as is
function fit(img,w,h){const k=Math.min(w/img.naturalWidth,h/img.naturalHeight);if(!(k>0))return;
 img.style.width=Math.round(img.naturalWidth*k)+'px';img.style.height=Math.round(img.naturalHeight*k)+'px'}
function drawViews(j){const s=$('#stage'),pn=$('#p_views'),pw=pn.clientWidth-20,ph=Math.max(pn.clientHeight-20,300);s.className=j.sources?'multi':'';
 if(j.sources){s.innerHTML='';j.sources.forEach((_,i)=>{const vs=views.filter(v=>(v.pic??v.index)===i),p=document.createElement('div');p.className='pic';
   p.innerHTML=`<img src="/api/job/${j.id}/pic/${i}"><div class="fn">${((vs[0]||{}).src||'').replace(/</g,'&lt;')}</div>`;s.appendChild(p);
   const img=p.querySelector('img');img.onload=()=>{fit(img,(pw-12)/2,(ph-170)/2);vs.forEach(v=>viewBox(j,v,p,img.clientWidth/img.naturalWidth))}});ask(j);
  if(j.panels_error)$('#msg').textContent='판별 경고: '+j.panels_error.slice(-120);return;}
 s.innerHTML=`<img id="sheet" src="/api/job/${j.id}/sheet">`;const img=$('#sheet');
 img.onload=()=>{fit(img,pw,ph-90);const k=img.clientWidth/img.naturalWidth;views.forEach(v=>viewBox(j,v,s,k));ask(j)};
 if(j.panels_error)$('#msg').textContent='판별 경고: '+j.panels_error.slice(-120);}
// one view's box on its picture (the sheet, or in multi-image mode the view's own picture): its role and on/off
function viewBox(j,v,s,k){const [x0,y0,x1,y1]=v.box,d=document.createElement('div');
  d.className='box'+(v.on?'':' off');Object.assign(d.style,{left:x0*k+'px',top:y0*k+'px',width:(x1-x0)*k+'px',height:(y1-y0)*k+'px'});
  d.innerHTML=`<div class="tag">#${v.index} <select>${Object.keys(ROLE).map(r=>`<option value="${r}" ${r===v.role?'selected':''}>${ROLE[r]}</option>`).join('')}</select>
   <span class="tog ${v.on?'on':''}" title="이 시점 켜기/끄기"></span></div>`;
  d.querySelector('select').onchange=e=>{v.role=e.target.value;if(v.role==='off'){v.on=false;}drawViews(j)};
  d.querySelector('.tog').onclick=()=>{v.on=!v.on;if(v.on&&v.role==='off')v.role='rear';drawViews(j)};s.appendChild(d);}
// asked only when the read failed (10-19): the side's direction held back, or no front / side found. One click on the
// side as drawn or mirrored — the one whose front end is on the left — sets the flip; jobs started once are not asked
const sideView=()=>views.find(v=>v.on&&v.role==='side'),frontView=()=>views.find(v=>v.on&&v.role==='front');
const askNose=j=>{const v=sideView();return j.side_nose!==undefined&&!j.nose_ok&&!sure&&v&&!(v.nose&&!v.nose.startsWith('unsure'))};
function crop(box,mirror,h=120){const img=$('#sheet'),[x0,y0,x1,y1]=box,c=document.createElement('canvas');
 c.height=h;c.width=Math.max(8,Math.round((x1-x0)/(y1-y0)*h));const g=c.getContext('2d');
 if(mirror){g.translate(c.width,0);g.scale(-1,1)}g.drawImage(img,x0,y0,x1-x0,y1-y0,0,0,c.width,c.height);return c}
function ask(j){const a=$('#ask');a.className='';a.innerHTML='';const miss=[];
 if(j.side_nose!==undefined){if(!frontView())miss.push('정면');if(!sideView()&&views.length>1)miss.push('측면')}   // (one picture: the front alone, 10-29)
 if(miss.length){a.className='ask';a.innerHTML=`<b>판별 보류 — ${miss.join('·')}을(를) 찾지 못했습니다.</b> 아래 상자에서 그 시점의 역할을 골라 주세요.`}
 if(askNose(j)){const sv=sideView(),fv=frontView();a.className='ask';
  a.insertAdjacentHTML('beforeend',`${miss.length?'<br>':''}<b>판별 보류 — 측면도의 앞뒤를 정하지 못했습니다.</b> 앞(정면도에 보이는 쪽)이 <b>왼쪽</b>에 오는 그림을 눌러 주세요.<div class="opts"></div>`);
  const o=a.querySelector('.opts');
  if(fv){const f=document.createElement('figure');f.append(crop(fv.box,false));f.insertAdjacentHTML('beforeend','<figcaption class="st">정면 (참고)</figcaption>');o.append(f)}
  [[false,'그린 그대로'],[true,'좌우 뒤집기']].forEach(([m,t])=>{const b=document.createElement('button'),f=document.createElement('figure');
   f.append(crop(sv.box,m));f.insertAdjacentHTML('beforeend',`<figcaption>${t}</figcaption>`);b.append(f);
   b.onclick=()=>{$('#flip').checked=m;sure=true;ask(j)};o.append(b)})}
 else if(sure&&sideView()){if(!miss.length)a.className='ask done';
  a.insertAdjacentHTML('beforeend',`${miss.length?'<br>':''}<span class="st">측면 방향 확정: ${$('#flip').checked?'좌우 뒤집기':'그린 그대로'} · </span><a href="#" id="reask">다시 고르기</a>`);
  $('#reask').onclick=e=>{e.preventDefault();sure=false;ask(j)}}
 // the plan view's turn (10-27 user: a bear's top photo taken upside down): asked only when the run found the 1:3
 // judgment unsure (j.top_ask, make_asset --ask-plan) — like the side's direction; a picture chosen is turned so and its
 // camera kept at the rig, 판정대로 leaves it to the judgment. The rig's top camera sees the front at the bottom
 const tv=views.find(v=>v.on&&v.role==='top');
 if(tv&&!j.imported&&j.top_ask){a.className='ask';a.insertAdjacentHTML('beforeend',`<div class="toprot"><b>판별 보류 — 톱뷰(평면도) 방향을 정하지 못했습니다.</b> <span class="st">앞(정면도에 보이는 쪽)이 <b>아래</b>에 오는 그림을 누르세요 (판정 여유 ${(j.ask_info||{}).margin??''}).</span><div class="opts"></div></div>`);
  const o=a.querySelector('.toprot .opts');
  [['auto','판정대로'],[0,'그대로'],[90,'왼쪽 90°'],[180,'180°'],[270,'오른쪽 90°']].forEach(([k,t])=>{const b=document.createElement('button'),f=document.createElement('figure');
   if(k!=='auto')f.append(cropRot(tv.box,k));f.insertAdjacentHTML('beforeend',`<figcaption>${t}</figcaption>`);b.append(f);if(topRot===k)b.className='on';
   b.onclick=()=>{topRot=k;ask(j)};o.append(b)})}
 buttons(j)}
// the box turned counter-clockwise by k degrees (prepare_views' ,rot<k>)
function cropRot(box,k,h=96){const img=$('#sheet'),[x0,y0,x1,y1]=box,w=x1-x0,hh=y1-y0,s=h/Math.max(w,hh),c=document.createElement('canvas');
 const sw_=k%180?hh*s:w*s,sh_=k%180?w*s:hh*s;c.width=Math.max(8,Math.round(sw_));c.height=Math.max(8,Math.round(sh_));const g=c.getContext('2d');
 g.translate(c.width/2,c.height/2);g.rotate(-k*Math.PI/180);g.drawImage(img,x0,y0,w,hh,-w*s/2,-hh*s/2,w*s,hh*s);return c}
$('#flip').onchange=()=>{sure=true;const j=J.find(x=>x.id===sel);if(j)ask(j)};
window.onresize=()=>{const j=J.find(x=>x.id===sel);if(j)drawViews(j)};
$('#go').onclick=async()=>{const j=J.find(x=>x.id===sel);if(!j)return;
 const body={views:views.map(v=>({index:v.index,role:v.role,on:v.on})),flip:$('#flip').checked,top_rot:topRot,label:$('#label').value,length:+$('#length').value,
  quality:q,seed:$('#seedfix').checked?$('#seed').value:'',outdir:od.value.trim(),switches:sw,mat_rough:($('#matRough')||{}).value||'',mat_metal:($('#matMetal')||{}).value||'',seed_pick:($('#seedPick')||{}).value||'',lods:($('#lods')||{}).value||''};
 const r=await fetch('/api/job/'+j.id+'/start',{method:'POST',body:JSON.stringify(body)});const o=await r.json();
 $('#msg').textContent=r.ok?'형상 생성을 대기열에 넣었습니다':o.error;refresh();};
$('#tex').onclick=async()=>{const j=J.find(x=>x.id===sel);if(!j)return;
 const r=await fetch('/api/job/'+j.id+'/texture',{method:'POST',body:JSON.stringify({mat_rough:($('#matRough')||{}).value||'',mat_metal:($('#matMetal')||{}).value||'',lods:($('#lods')||{}).value||''})});const o=await r.json();
 $('#msg').textContent=r.ok?'텍스처 생성을 대기열에 넣었습니다':o.error;refresh();};
// the compute GPU (10-20 user): this machine's NVIDIA cards; the jobs made from now on run on the one chosen
function drawGpu(gs,cur){let b=$('#gpusel');if(!b){b=document.createElement('div');b.id='gpusel';b.style.marginBottom='10px';$('#p_settings').prepend(b);}
 const key=gs.map(g=>g.uuid).join()+'|'+cur;if(b.dataset.key===key)return;b.dataset.key=key;
 b.innerHTML=`<h3>연산 GPU</h3>`+(gs.length?`<select id="gpuSel" style="width:100%">${gs.map(g=>`<option value="${g.uuid}" ${g.uuid===cur?'selected':''}>${g.index}: ${g.name} (${(g.mem/1024).toFixed(0)} GB)</option>`).join('')}</select>
 <div class="st" style="margin-top:4px">새로 만드는 작업부터 이 GPU로 계산합니다. 형상 토큰 상한은 VRAM에 비례(8 GB → 8,000)합니다.</div>`:'<div class="st">NVIDIA GPU를 찾지 못했습니다(nvidia-smi).</div>');
 const sel=$('#gpuSel');if(sel)sel.onchange=async e=>{await fetch('/api/gpu',{method:'POST',body:JSON.stringify({uuid:e.target.value})});b.dataset.key='';refresh();};}
function drawSettings(d){const p=$('#p_settings');p.innerHTML='<h3>선택 스위치 (기본값은 확정 파이프라인)</h3>';
 Object.keys(SW).forEach(k=>{if(!(k in sw))sw[k]=d[k];const l=document.createElement('label');l.className='sw';
  l.innerHTML=`<input type="checkbox" ${sw[k]?'checked':''}><span>${SW[k][0]}<small>${SW[k][1]}</small></span>`;
  l.querySelector('input').onchange=e=>{sw[k]=e.target.checked;try{localStorage.setItem('switches',JSON.stringify(sw))}catch(x){}};p.appendChild(l)});
 const mr=document.createElement('label');mr.className='sw';let mv='';try{mv=localStorage.getItem('mat_rough')||''}catch(x){}
 mr.innerHTML=`<input id="matRough" type="number" min="0" max="1" step="0.05" value="${mv}" style="width:70px"><span>재질 거칠기<small>0(거울)~1(무광). 비우면 생성기 값. 표면 전체에 한 값 — 바꾼 뒤 텍스처 생성을 다시 누르면 적용</small></span>`;
 mr.querySelector('input').onchange=e=>{try{localStorage.setItem('mat_rough',e.target.value)}catch(x){}};p.appendChild(mr);
 const mm=document.createElement('label');mm.className='sw';let mmv='';try{mmv=localStorage.getItem('mat_metal')||''}catch(x){}
 mm.innerHTML=`<input id="matMetal" type="number" min="0" max="1" step="0.05" value="${mmv}" style="width:70px"><span>금속성 강도<small>0(비금속)~1. 비우면 기본(0.8). 금속으로 판정된 곳에만 곱함 — 바꾼 뒤 [텍스처 생성]</small></span>`;
 mm.querySelector('input').onchange=e=>{try{localStorage.setItem('mat_metal',e.target.value)}catch(x){}};p.appendChild(mm);
 const ld=document.createElement('label');ld.className='sw';let ldv='';try{ldv=localStorage.getItem('lods')||''}catch(x){}
 ld.innerHTML=`<input id="lods" type="text" value="${ldv}" placeholder="full,35%" style="width:150px"><span>LOD 면 수<small>LOD0부터 쉼표로: full(원본 그대로)·면 수(100000)·원본 대비 비율(35%). 예) 게임 100000,30000,5000 / 모바일 20000,5000,1500. 비우면 full,35%. 단계마다 감축 뒤 무결성 검사·교차 정리 — 바꾼 뒤 [텍스처 생성]</small></span>`;
 ld.querySelector('input').onchange=e=>{try{localStorage.setItem('lods',e.target.value)}catch(x){}};p.appendChild(ld);
 const sp=document.createElement('label');sp.className='sw';let sv='';try{sv=localStorage.getItem('seed_pick')||''}catch(x){}
 sp.innerHTML=`<input id="seedPick" type="number" min="1" max="10" step="1" value="${sv}" style="width:70px"><span>시드 후보 수<small>1~10 (기본 5). 1차 생성 전에 시드 후보 n개의 뼈대 구조만 빠르게 뽑아(후보당 약 15초), 혼자만 채운 칸이 적고 다수 구조와 덜 닮은 것을 고름 — 고른 시드로 재생성·텍스처까지 (1 = 고르지 않음). 비우면 생성기 값. 시드 고정을 켜면 적용 안 됨 — 형상 생성부터 적용</small></span>`;
 sp.querySelector('input').onchange=e=>{try{localStorage.setItem('seed_pick',e.target.value)}catch(x){}};p.appendChild(sp);
 const b=document.createElement('button');b.textContent='기본값으로';b.style.marginTop='8px';b.onclick=()=>{sw={...d};try{localStorage.removeItem('switches')}catch(x){};drawSettings(d)};p.appendChild(b);}
function drawJobs(){$('#p_jobs').innerHTML=J.map(j=>{const pct=j.status==='done'?100:Math.round(100*j.done/j.total);
 return `<div class="card ${j.id===sel?'sel':''} ${topWait(j)?'need':''}" onclick="pick('${j.id}')"><b>${j.label||j.name}</b> <span class="st ${j.status}">${stLabel(j)}</span>
 ${j.status==='running'?`<div class="st">${KO[j.step]||j.step||''} · ${j.done}/${j.total} 단계${j.eta!=null?' · 남은 시간 약 '+mmss(j.eta):''}</div><div class="bar"><i style="width:${pct}%"></i></div>`:''}
 ${j.status==='done'?`<div class="st">${j.seconds} s · ${vramTxt(j)} ${j.copied_to?'· 저장: '+j.copied_to:''}</div>`:''}
 ${j.error?`<div class="st failed">${j.error.slice(-160).replace(/</g,'&lt;')}</div>`:''}
 <div class="row" style="margin-top:6px">${['queued','running','check'].includes(j.status)?`<button onclick="event.stopPropagation();act('${j.id}','cancel')">취소</button>`:''}
 ${['failed','cancelled'].includes(j.status)?`<button onclick="event.stopPropagation();act('${j.id}','resume')">이어서 실행${j.step?' ('+(KO[j.step]||j.step)+'부터)':''}</button>`:''}
 ${j.shape_ok&&!['queued','running'].includes(j.status)?`<button onclick="event.stopPropagation();act('${j.id}','analyze')">${j.ana_ok?'형상 분석 다시':'형상 분석'}</button>`:''}
 ${j.status!=='running'?`<button onclick="event.stopPropagation();act('${j.id}','delete')">목록에서 지우기</button>`:''}</div></div>`}).join('')||'<div class="st">작업이 없습니다.</div>';}
async function act(id,a){if(a==='delete'&&!confirm('목록에서 지울까요? (작업 파일은 남습니다)'))return;await fetch('/api/job/'+id+'/'+a,{method:'POST'});refresh();}
// (10-20 user: the viewer reset every 4 s — the refresh compared a key without ':g'; one key for both now)
const shownKey=j=>j.id+(j.tex_ok?':tex':':shape')+(j.shape_glb?':g':'');
function result(j){const t=Date.now();shown=shownKey(j);
 // two buttons above the viewer (10-20 user): the shape alone (shape.glb, grey) and the textured asset (lod0.glb)
 const src=f=>`/api/job/${j.id}/file/${f}?${t}`;
 const first=j.tex_ok&&!j.shape_glb?'lod0.glb':j.shape_glb&&(!j.tex_ok||resView==='shape')?'shape.glb':'lod0.glb';
 const vb=(f,label,ok)=>`<button id="vb_${f[0]}" class="${f===first?'pri':''}" ${ok?'':'disabled title="아직 없음"'} onclick="resView='${f==='shape.glb'?'shape':'tex'}';$('#mv').src='${src(f)}';$('#vb_s')&&$('#vb_s').classList.toggle('pri',${f==='shape.glb'});$('#vb_l')&&$('#vb_l').classList.toggle('pri',${f!=='shape.glb'})">${label}</button>`;
 const top=(j.shape_glb||j.tex_ok)?`<div class="row" style="margin-bottom:6px">${vb('shape.glb','형상만',j.shape_glb)}${vb('lod0.glb','텍스처',j.tex_ok)}</div>
 <model-viewer id="mv" src="${src(first)}" camera-controls shadow-intensity="0.6" exposure="1.0"></model-viewer>`:'';
 const dl=[['shape.glb',j.shape_glb]].concat((j.tex_ok?(j.lods||[]):[]).map(f=>[f,true])).filter(x=>x[1]).map(x=>`<a href="/api/job/${j.id}/file/${x[0]}" download><button>${x[0]}</button></a>`).join('');
 const msg=!j.tex_ok?`<div class="st" style="margin:8px 0">형상만 만들어진 상태입니다 — 확인한 뒤 왼쪽의 [텍스처 생성]을 누르면 텍스처가 입혀집니다.</div>`:'';
 $('#res').innerHTML=top+msg+`<div class="row" style="margin:8px 0">${dl}<a href="/api/job/${j.id}/file/summary.png" target="_blank"><button>검토 그림 크게</button></a><span class="st">${j.seconds} s · ${vramTxt(j)}</span></div>
 <img src="/api/job/${j.id}/file/summary.png?${t}" style="max-width:100%">`;}
let resView='tex';
// (11-01 user) the run's own VRAM apart from the card's whole use (the desktop, a browser, a game in it)
function vramTxt(j){return `VRAM 작업 몫 최대 ${j.vram_own} MiB (GPU 전체 최대 ${j.vram} MiB — 다른 프로그램 사용량 포함)`}
let anaShown='',anaView='volume';
// (11-01 user) the use-case check: asset_check.json — per use a verdict and its items (요구 스펙.txt), then the glbs' A–D
let chkShown='';
const ST={pass:['통과','#3a3'],warn:['주의','#c90'],fail:['불합격','#d33'],info:['참고','#888'],manual:['육안','#68c']};
const USE={print:'3D 프린팅',pc_webgl:'PC 게임 / WebGL',mobile:'모바일 게임',physics:'물리 시뮬레이터'};
function fmtv(v){if(v==null)return '-';if(Array.isArray(v))return v.map(fmtv).join(' / ');if(typeof v==='object')return Object.entries(v).map(([k,x])=>k+' '+fmtv(x)).join(', ');if(typeof v==='number')return Math.abs(v)>=1000?v.toLocaleString():String(+v.toFixed(4));return String(v)}
async function checkView(j){const box=$('#chk');
 if(!j){box.innerHTML='<div class="st">작업을 고르면 여기서 검증 결과를 봅니다.</div>';chkShown='';return;}
 if(!j.chk_ok){box.innerHTML='<div class="st">'+(['queued','running'].includes(j.status)?'검증은 형상 분석·LOD 단계 끝에 만들어집니다 — 작업이 끝나면 여기 나옵니다.':'이 작업에는 검증 결과가 없습니다 — 작업 목록의 [형상 분석] 버튼을 누르면 분석과 검증을 함께 만듭니다.')+'</div>';chkShown='';return;}
 const key=j.id+':'+(j.ended||'');if(chkShown===key)return;chkShown=key;
 const r=await (await fetch('/api/job/'+j.id+'/file/asset_check.json?'+Date.now())).json();
 const badge=s=>`<span style="color:${(ST[s]||['',''])[1]};font-weight:600">${(ST[s]||[s])[0]}</span>`;
 let h=`<div class="st">${r.note||''}</div>`;
 for(const [k,v] of Object.entries(r.verdicts||{})){
  h+=`<h3 style="margin:10px 0 2px">${USE[k]||k} — ${badge(v.verdict)} <span class="st">(${v.file})</span></h3><table class="ana"><tr><th>항목</th><th>값</th><th>판정</th><th>중요도</th><th>비고</th></tr>`+
   v.items.map(x=>`<tr><td>${x.item}</td><td>${fmtv(x.value)}</td><td>${badge(x.status)}</td><td>${x.need}</td><td>${x.note||''}</td></tr>`).join('')+'</table>';}
 const sec={A:'A 공통',B:'B 기하 무결성',C:'C 렌더링',D:'D 실시간 성능'};
 h+='<h3 style="margin:12px 0 2px">파일별 수치</h3>';
 for(const [f,x] of Object.entries(r.files||{})){
  const rows=[];for(const s of ['A','B','C','D'])for(const [k,v] of Object.entries(x[s]||{})){if(k==='primitives'){(v||[]).forEach((p,i)=>Object.entries(p).forEach(([kk,vv])=>rows.push([sec[s],'UV '+(i+1)+': '+kk,fmtv(vv)])));continue;}rows.push([sec[s],k,fmtv(v)]);}
  h+=`<details><summary>${f}</summary><table class="ana"><tr><th>구분</th><th>항목</th><th>값</th></tr>${rows.map(r_=>`<tr><td>${r_[0]}</td><td>${r_[1]}</td><td>${r_[2]}</td></tr>`).join('')}</table></details>`;}
 h+=`<div class="row" style="margin:8px 0"><a href="/api/job/${j.id}/file/asset_check.json" download><button>asset_check.json</button></a></div>`;
 box.innerHTML=h;}
const f3=a=>a?a.map(x=>(+x).toFixed(3)).join(' × '):'-',fx=(x,d=3)=>x==null?'-':(+x).toFixed(d),sci=x=>x==null?'-':(+x).toPrecision(3);
// the shape analysis tab (10-20 user): one row of buttons above the viewer — each item its own 3D view and only its
// own numbers below
const ANA=[['volume','부피','volume.glb'],['mass','질량','mass.glb'],['com','무게중심','com.glb'],['boundary','경계','boundary.glb'],
 ['difference','차이','difference.glb'],['parts','부품','parts.glb'],['convex','볼록 조각','convex.glb'],['thickness','두께','thickness.glb'],['seen','그림이 본 곳','seen.glb']];
async function analysis(j){const box=$('#ana');
 if(!j||!j.shape_ok){box.innerHTML='<div class="st">형상이 만들어진 작업을 고르면 여기서 분석합니다.</div>';anaShown='';return;}
 if(!j.ana_ok){box.innerHTML='<div class="st">'+(['queued','running'].includes(j.status)?'형상 분석은 생성 파이프라인 안에서 만들어집니다 — 작업이 끝나면 여기 나옵니다.':'이 작업에는 형상 분석이 없습니다 — 작업 목록의 [형상 분석] 버튼으로 만듭니다.')+'</div>';anaShown='';return;}
 const key=j.id+':'+anaView;if(anaShown===key)return;anaShown=key;
 const a=await (await fetch('/api/job/'+j.id+'/analysis/analysis.json?'+Date.now())).json();const t=Date.now();
 if(!a.mass||!a.boundary||!a.files){box.innerHTML='<div class="st">이전 방식의 분석 결과입니다 — 작업 목록의 [형상 분석 다시]로 새 항목을 만듭니다.</div>';return;}
 if(!ANA.find(x=>x[0]===anaView))anaView='volume';
 const it=ANA.find(x=>x[0]===anaView);
 const mm=x=>x==null?'-':(1000*x).toFixed(1)+' mm',pct=x=>(100*x).toFixed(1)+'%';
 const w=a.whole,M=a.mass,B=a.boundary,tp=a.topology,se=a.seen,ve=M.voxel_vs_exact,P=a.parts;
 const how=M.method.startsWith('exact, after')?'정확 계산 (작은 구멍을 메운 뒤)':M.method.startsWith('exact')?'정확 계산 (닫힌 메시)':`복셀 계산 (한 칸 ${mm(w.voxel_m)})`;
 const tv=P.reduce((s,p)=>s+p.volume_m3,0)||1,tm=P.reduce((s,p)=>s+p.mass_kg,0)||1;
 const tbl=(head,rows)=>`<table class="ana"><tr>${head.map(h=>`<th>${h}</th>`).join('')}</tr>${rows.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join('')}</tr>`).join('')}</table>`;
 const note=x=>`<div class="st" style="margin:6px 0">${x}</div>`;
 const D={
  volume:()=>note('빨강(반투명): 보이는 메시 · 파랑: 부피 계산에 쓴 복셀 솔리드')+tbl(['전체','값'],[['계산 방식',how],['부피',sci(w.volume_m3)+' m³'],['크기',f3(w.box_size)+' m']].concat(ve?[['복셀과 정확 계산 차이','부피 '+(100*ve.volume_share).toFixed(2)+'% · 무게중심 '+mm(ve.centre_of_mass_shift_m)]]:[['참고',`메시가 완전히 닫혀 있지 않아(열린 모서리 ${tp.open_edges}, 비다양체 ${tp.non_manifold_edges}, 자기 교차 면 ${tp.self_intersecting_faces}) 복셀로 계산 — 한 칸 ${mm(w.voxel_m)}만큼 어긋날 수 있음`]]))
   +tbl(['부품','부피 m³','비율'],P.map(p=>[p.part,sci(p.volume_m3),pct(p.volume_m3/tv)])),
  mass:()=>note(`부품 색: 파랑 가벼움 → 빨강 무거움 · 밀도 ${a.density_kg_m3} kg/m³ (균일)`)+tbl(['전체','값'],[['질량',sci(w.mass_kg)+' kg'],['계산 방식',how]])
   +tbl(['부품','질량 kg','비율'],P.map(p=>[p.part,sci(p.mass_kg),pct(p.mass_kg/tm)])),
  com:()=>note('빨간 구: 전체 무게중심(바닥까지 빨간 선) · 작은 구: 부품별 무게중심(부품 색)')+tbl(['전체','값'],[['무게중심 (m)',f3(w.centre_of_mass)],
   ['관성 Ixx / Iyy / Izz (kg·m²)',w.inertia_kg_m2?[0,1,2].map(i=>sci(w.inertia_kg_m2[i][i])).join(' / '):'-'],['계산 방식',how]])
   +tbl(['부품','무게중심 (m)','관성 Ixx / Iyy / Izz'],P.map(p=>[p.part,f3(p.centre_of_mass),p.inertia_kg_m2?[0,1,2].map(i=>sci(p.inertia_kg_m2[i][i])).join(' / '):'-'])),
  boundary:()=>note(`빨강(반투명): 보이는 메시 · 파랑 선: 충돌 경계(볼록 분해 ${B.pieces}조각)의 모서리 · 노랑: 꼭짓점`)
   +tbl(['항목','값'],[['메시가 경계 밖',pct(B.mesh_outside_share)+' (상위 5% '+mm(B.mesh_sticks_out_m.p95)+', 최대 '+mm(B.mesh_sticks_out_m.max)+')'],
    ['경계가 메시 밖','상위 5% '+mm(B.boundary_beyond_mesh_m.p95)+', 최대 '+mm(B.boundary_beyond_mesh_m.max)],
    ['경계 면 ↔ 메시','평균 '+mm(B.boundary_surface_off_mesh_m.mean)+', 상위 5% '+mm(B.boundary_surface_off_mesh_m.p95)+', 최대 '+mm(B.boundary_surface_off_mesh_m.max)+' (오목한 곳이 메워진 만큼)']])
   +tbl(['벽 (경계가 닿을 때)','보이는 메시'],['+X','-X','+Y','-Y','+Z','-Z'].map(k=>{const v=B.walls_m[k];return [k,mm(Math.abs(v))+' '+(v>0?'파고듦':'떠 있음')];})),
  difference:()=>note(`메시 표면 색: 빨강 = 메시가 충돌 경계 밖으로 나옴 · 파랑 = 경계가 메시보다 바깥 · 흰색 = 일치 (색 끝 ±${mm(B.difference_range_m)})`)
   +tbl(['항목','값'],[['메시가 경계 밖인 면적',pct(B.mesh_outside_share)],['나온 정도','상위 5% '+mm(B.mesh_sticks_out_m.p95)+', 최대 '+mm(B.mesh_sticks_out_m.max)],['경계가 바깥인 정도','상위 5% '+mm(B.boundary_beyond_mesh_m.p95)+', 최대 '+mm(B.boundary_beyond_mesh_m.max)]]),
  parts:()=>note(`부품 기준: ${a.parts_from} · 부품마다 다른 색`)+tbl(['부품','크기 (m)','표면적 m²','그림이 본 비율'],P.map(p=>[p.part,f3(p.box_size),sci(p.surface_area_m2),pct(p.seen_share)]))
   +note('접촉: '+(a.contacts.slice(0,12).map(c=>c.parts.join('–')+' '+sci(c.area_m2)+' m²').join(' · ')||'없음'))
   +note(`메시 상태: 열린 모서리 ${tp.open_edges} · 비다양체 ${tp.non_manifold_edges} · 자기 교차 면 ${tp.self_intersecting_faces} · 대칭(x=0) ${pct(a.symmetry.share_within_1_voxel)}`),
  convex:()=>note('물리 엔진 충돌용 볼록 조각 — 조각마다 다른 색. convex.glb를 그대로 엔진에 넣을 수 있음')+tbl(['항목','값'],[['조각 수',B.pieces],['꼭짓점',B.hull_vertices],['입력',B.method],['계산 시간',B.seconds+' s']]),
  thickness:()=>note(`색: 얇음 빨강 → 두꺼움 파랑 (${a.thickness_range_m?mm(a.thickness_range_m[0])+' ~ '+mm(a.thickness_range_m[1]):'-'})`)
   +tbl(['부품','최소','하위 5%','중앙'],P.map(p=>[p.part].concat(p.thickness_m?[mm(p.thickness_m.min),mm(p.thickness_m.p5),mm(p.thickness_m.median)]:['-','-','-']))),
  seen:()=>note('초록: 입력 그림이 실제로 본 면 · 주황: 생성기가 추측한 면')+tbl(['항목','값'],[['그림이 본 면적',pct(se.area_share_seen)],['추측한 면적',pct(se.area_share_guessed)]].concat(Object.entries(se.views).map(([k,v])=>[k,v+' 면'])))
 };
 box.innerHTML=`<div class="row" style="margin-bottom:6px;flex-wrap:wrap">${ANA.map(v=>`<button class="${v[0]===anaView?'pri':''}" onclick="anaView='${v[0]}';anaShown='';analysis(J.find(x=>x.id==='${j.id}'))">${v[1]}</button>`).join('')}</div>
 <model-viewer src="/api/job/${j.id}/analysis/${it[2]}?${t}" camera-controls exposure="1.0"></model-viewer>
 <div class="st" style="margin:6px 0">단위: m · glb 좌표(Y 위) · ${a.seconds} s</div>${D[anaView]()}
 <div class="row" style="margin:8px 0"><a href="/api/job/${j.id}/analysis/${it[2]}" download><button>${it[2]}</button></a><a href="/api/job/${j.id}/analysis/analysis.json" download><button>analysis.json</button></a></div>`;}
async function log(){if(!sel)return;const r=await fetch('/api/job/'+sel+'/log');$('#log').textContent=await r.text();}
async function refresh(){const r=await fetch('/api/jobs');const d=await r.json();J=d.jobs;if(!od.value&&d.outdir)od.value=d.outdir;
 if(!$('#p_settings').children.length)drawSettings(d.switches);drawGpu(d.gpus||[],d.gpu);drawJobs();
 // (10-28 user: the plan view's question came up only on a click of the job card — half an hour taken for a run) the
 // selected job's question drawn as it arrives, as that click would, on the view tab; the tab's title marks any waiting
 const now=new Set(J.filter(topWait).map(x=>x.id));document.title=(now.size?'⚠ 선택 필요 · ':'')+'2D → 3D 에셋 생성기';
 if(sel&&now.has(sel)&&!waitTop.has(sel)){pick(sel);show('ctabs','views')}waitTop=now;const j=J.find(x=>x.id===sel);
 if(j){buttons(j);if(j.shape_ok&&!['queued','running'].includes(j.status)&&shown!==shownKey(j))result(j);
  if($('#p_analysis').classList.contains('sel'))analysis(j);
  if($('#p_check').classList.contains('sel'))checkView(j);}
 if($('#p_log').classList.contains('sel'))log();}
function mmss(s){const m=Math.floor(s/60);return m?`${m}분 ${s%60}초`:`${s}초`;}
const g1=x=>x.toFixed(1),pc=(a,b)=>Math.round(100*a/b);
async function hw(){try{const h=await (await fetch('/api/hw')).json();
 $('#hw').textContent=`CPU ${Math.round(h.cpu)}%`+(h.gpu!=null?` · GPU ${Math.round(h.gpu)}% ${Math.round(h.temp)}°C · VRAM ${g1(h.vram)} GB (${pc(h.vram,h.vram_total)}%)`:'')+` · RAM ${g1(h.ram)} GB (${pc(h.ram,h.ram_total)}%)`;}catch(e){}}
refresh();setInterval(refresh,4000);hw();setInterval(hw,2500);
</script></body></html>'''


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    with LOCK:
        st = load()
        for j in st['jobs'].values():      # a job left 'running' by a stopped page server is not running any more
            if j['status'] == 'running':
                j['status'] = 'failed'
                j['error'] = '페이지 서버가 멈춰 중단됨'
        save(st)
    no_worker = False
    if not no_worker:
        threading.Thread(target=worker, daemon=True).start()
    for name in MODEL_SERVERS:                              # (loading while the page opens: the first upload is fast too)
        threading.Thread(target=model_server, args=(name,), daemon=True).start()
    print(f'[webui] http://localhost:{port}', flush=True)
    ThreadingHTTPServer(('0.0.0.0', port), H).serve_forever()


if __name__ == '__main__':
    main()
