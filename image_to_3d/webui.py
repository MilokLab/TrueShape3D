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
import atexit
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

from image_to_3d import ROOT, gpu_smi, paths, serve, step as M, step_env  # noqa: E402

JOBS = os.environ.get('I3D_JOBS', os.path.join(ROOT, 'jobs'))   # (I3D_JOBS: the jobs on another disk)
PY = paths.PY
STATE = os.path.join(JOBS, 'jobs.json')
os.makedirs(JOBS, exist_ok=True)
LOCK = threading.Lock()
RUNNING = {}                      # job id → Popen of its make_asset run
PGID_FILE = 'run.pgid'            # (11-25 user) a running job's process group, in its folder while it runs
STEPS = ['panels', 'views', 'cameras', 'witness', 'struct', 'generate', 'project', 'integrate', 'regen', 'parts', 'relations',
         'repair', 'solidify', 'rails', 'qem', 'shape', 'tubes', 'lines', 'sheet', 'analysis', 'texture', 'bake', 'lod']   # (make_asset's order)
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
    # (11-17 user: only what the settled pipeline needs on the page) gone from it, each at its default and still an
    # argument or an environment variable of make_asset: thin lines (--lines 1), symmetry (--mirror 1: decided from the
    # drawings), straight railings (--rails 0, legacy), LOD2 (the LOD face counts say it), SAM 3 batched queries
    # (SAM3_BATCH: 3 or 2 by the free memory), the projection correction and the seed candidates (not on the default path), model downloads
    # (HF_ONLINE: the weights come at the installation, a run reads them offline)
    # (11-17 user) stage 5 and 6 stay; each of their functions and the thin lines a switch, all on — with the repairs,
    # the face-on cut and the alignment all off the parts and their relations are not made either (~3 min less)
    # (11-22 user) the repairs no switch: always on (make_asset's default; --fix 0 kept for development) — what holds
    # for any object needs no choice. (11-23 user) the alignment and the thin lines likewise always on (every game
    # asset made with them), the carving by the drawings' outlines removed (tested: it only broke shapes — a view's
    # background takes good wing tips off where the views disagree by a few pixels); the face-on cut the one switch
    # (off for some objects: the grab truck)
    'facecut': (True, 'arg --facecut'),
    # (11-23 user, later) the thin lines a switch again (on by default): the line pieces it adds can be what makes
    # thin-lined objects look untidy (the paraglider's lines) — to see with and without
    'lines': (True, 'arg --lines'),
    # (11-28 user) the test switches gone after the 7-object test: the vote's adding by two views made always on, the
    # front camera's angle (PITCH_CAL + CAM_FRONT_ABS) removed — it changed most shapes for the worse
    # (11-18 user) the texture has no switch: the texture flow on the finished shape at 1024, the drawings' detail
    # added on it (the palette repaint and the per-region paints gone with the blended projection)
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
    """The steps this job's run goes through: the shape, the texture, or all (a job from before the two buttons).
    (11-17) Without the railings (legacy: off the page) and the tubes (no Blender there any more, a second's weld)."""
    return [s for s in PARTS.get(j.get('part'), STEPS) if s not in ('rails', 'tubes')]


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


def step_times(quality, vf=None):
    """{step: median seconds} over the finished runs of this quality — every make_asset.json under jobs/ and test/
    that has its total (a job taken off the list still counts: its folder stays). vf: only runs of that path (11-11:
    the skeleton-first path's steps take other times — its 'generate' is the skeleton, its 'regen' the one generation)."""
    import glob
    acc = {}
    for f in glob.glob(os.path.join(JOBS, '*', 'make_asset.json')) + glob.glob(os.path.join(ROOT, 'test', '*', 'make_asset.json')):
        try:
            r = json.load(open(f))
        except (OSError, ValueError):
            continue
        if r.get('quality') != quality or 'total' not in r:
            continue
        if vf is not None and bool(r.get('vote_first')) != vf:
            continue
        for k, v in r.get('steps', {}).items():
            acc.setdefault(k, []).append(v)
    return {k: sorted(v)[len(v) // 2] for k, v in acc.items()}


def vote_first(jd):
    """Whether the job's run is the skeleton-first path (make_asset --vote-first, the default since 11-11)."""
    try:
        return bool(json.load(open(os.path.join(jd, 'make_asset.json'))).get('vote_first'))
    except (OSError, ValueError):
        return True


def skipped(j):
    """The steps of this job's part before the one a resumed run started at (이어서 실행): done in an earlier run, not run
    again — counted as done (11-03 user: a run resumed at the QEM showed 0/21 and never reached the end)."""
    ps, rf = part_steps(j), j.get('resume_from')
    return ps[:ps.index(rf)] if rf in ps else []


def eta(j, cur, steps, ran, skip=()):
    """Seconds left for a running job: the expected times of its part's steps still to come plus what the current one
    still needs (its expected time less the time spent in it so far); None while no finished job of this quality exists.
    `skip`: the steps a resumed run does not run again."""
    vf = vote_first(os.path.join(JOBS, j['id'])) if j.get('id') else True
    est = step_times(j.get('quality'), vf) or step_times(j.get('quality'))
    if not est or not j.get('started'):
        return None
    in_cur = max(time.time() - j['started'] - sum(steps.get(s, 0) for s in ran), 0)
    ps = [s for s in part_steps(j) if not (vf and s == 'project')]
    left = sum(est.get(s, 0) for s in ps if s not in ran and s not in skip and s != cur)
    return round(left + max(est.get(cur, 0) - in_cur, 0))


STALL_MIN = 600          # (s) the least silence called a stall
STALL_UNKNOWN = 1200     # (s) the silence called a stall for a step no finished run of this quality has timed


def stalled(j, jd, cur):
    """Seconds since the running job last wrote to its logs (make_asset.log: every step's output, run.out: the step
    lines) when that silence is past the stall mark — 3× the step's usual time, at least STALL_MIN; STALL_UNKNOWN for a
    step without a usual time — else None. A warning only: the run is not ended (11-03 user: a QEM that ran 91 s sat
    2 h 20 min without a line, only a cancel and 이어서 실행 told it)."""
    last = max((os.path.getmtime(os.path.join(jd, f)) for f in ('make_asset.log', 'run.out')
                if os.path.exists(os.path.join(jd, f))), default=None)
    if last is None:
        return None
    quiet = time.time() - last
    vf = vote_first(jd)
    usual = (step_times(j.get('quality'), vf) or step_times(j.get('quality'))).get(cur)
    mark = max(3 * usual, STALL_MIN) if usual else STALL_UNKNOWN
    return round(quiet) if quiet >= mark else None


_HW = {'t': 0, 'v': None}
_GPU_LOCK = threading.Lock()
_GPUS = {'t': 0, 'v': None}
GPUS_TTL = 300
_SMI = {'s': None, 'asked': 0, 'watch': False}
SMI_IDLE = 120     # s without the page asking before the page's nvidia-smi ends (a closed page leaves none running)


def gpus():
    """The NVIDIA GPUs this machine sees (10-20 user: the compute GPU chosen — several cards, an external one): index,
    memory (MiB) and UUID. A job names its GPU by UUID (nvidia-smi's order and CUDA's can differ). Asked of nvidia-smi at
    most every GPUS_TTL s: the page asks several times a poll, and each launch leaks under WSL2 (gpu_smi.py)."""
    with _GPU_LOCK:
        if _GPUS['v'] and time.time() - _GPUS['t'] < GPUS_TTL:
            return _GPUS['v']
        try:
            o = subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,uuid', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True, timeout=5).stdout
            v = [dict(index=int(i), name=n.strip(), mem=int(float(m)), uuid=u.strip())
                 for i, n, m, u in (ln.split(',') for ln in o.strip().splitlines() if ln.count(',') == 3)]
        except (OSError, ValueError, subprocess.SubprocessError):
            return []
        _GPUS.update(t=time.time(), v=v)
        return v


def chosen_gpu(st=None):
    """The GPU the page has chosen (st['gpu'], a UUID), else the first one; None without nvidia-smi."""
    gs = gpus()
    want = (st or load()).get('gpu')
    return next((g for g in gs if g['uuid'] == want), gs[0] if gs else None)


def gpu_env(g):
    """A job's environment for the GPU chosen on the page: only that card visible (every step uses 'the' CUDA device),
    its memory (GPU_GB — make_asset runs the depth witnesses side by side on 16 GB or more), and the shape's and the
    texture's token caps in proportion to it (TOKEN_CAP 8 000 and TEX_TOKEN_CAP 12 000 were set for 8 GB) unless set
    by hand (11-18: the settings follow the card chosen, nothing to pick)."""
    if not g:
        return {}
    env = {'CUDA_VISIBLE_DEVICES': g['uuid'], 'GPU_GB': f"{g['mem'] / 1024:.1f}"}
    if not os.environ.get('TOKEN_CAP'):
        env['TOKEN_CAP'] = str(int(8000 * g['mem'] / 8192))
    if not os.environ.get('TEX_TOKEN_CAP'):
        env['TEX_TOKEN_CAP'] = str(max(12000, int(12000 * g['mem'] / 8192)))
    return env


def smi_line(uuid):
    """The page's one nvidia-smi for the chosen GPU, started on the page's first question and ended SMI_IDLE s after
    its last: its newest line of use, memory, total, temperature."""
    with _GPU_LOCK:
        _SMI['asked'] = time.time()
        s = _SMI['s']
        if s is None or s.gpu != uuid or not s.alive():
            if s:
                s.stop()
            s = _SMI['s'] = gpu_smi.Stream('utilization.gpu,memory.used,memory.total,temperature.gpu', 2000, uuid)
        if not _SMI['watch']:
            _SMI['watch'] = True
            threading.Thread(target=smi_watch, daemon=True).start()
    return s.latest(wait=1.5)


def smi_watch():
    while True:
        time.sleep(30)
        with _GPU_LOCK:
            if _SMI['s'] and time.time() - _SMI['asked'] > SMI_IDLE:
                _SMI['s'].stop()
                _SMI['s'] = None


def hardware():
    """CPU / GPU use and memory (the WSL machine's RAM; the GPU from nvidia-smi), cached 2 s."""
    if time.time() - _HW['t'] < 2 and _HW['v']:
        return _HW['v']
    import psutil
    vm = psutil.virtual_memory()
    v = {'cpu': psutil.cpu_percent(None), 'ram': vm.used / 2 ** 30, 'ram_total': vm.total / 2 ** 30}
    g_ = chosen_gpu()
    line = smi_line(g_['uuid']) if g_ else None
    try:
        g, used, tot, temp = [float(x) for x in line.split(',')]
        v.update(gpu=g, vram=used / 1024, vram_total=tot / 1024, temp=temp)
    except (AttributeError, ValueError):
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
        if j.get('ref') and os.path.exists(j['ref']):
            cmd += ['--ref', j['ref']]                   # (11-23: the texture from the reference pictures)
        if j.get('part') == 'shape':
            cmd += ['--until', 'analysis']
        if j.get('lods'):
            cmd += ['--lods', j['lods']]
        return cmd, dict(gpu_env(j.get('gpu')), TIME_DETAIL='1')
    cmd = [PY, *M('make_asset'), j['sheet'], jd, '--length', str(j['length']), '--quality', j['quality'],
           '--boxes', os.path.join(jd, 'boxes.json'), '--lines', str(int(sw.get('lines', True))),
           '--top', '1', '--mirror', '1', '--fix', '1', '--facecut', str(int(sw.get('facecut', True))),
           '--align', '1', '--rails', '0',
           '--fuse', 'hull']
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
    # the texture: make_asset's one texture line (the generator's colours on the finished shape, the drawings' detail) — no choice
    env = {'TIME_DETAIL': '1', 'PROJ': '1'}            # (SAM3_BATCH: parts.py picks 3 or 2 by the card's free memory)
    if j.get('mat_rough') is not None:
        env['MAT_ROUGHNESS'] = str(j['mat_rough'])     # (the settings tab's 재질 거칠기: one value for the surface)
    if j.get('mat_metal') is not None:
        env['MAT_METAL_MAX'] = str(j['mat_metal'])     # (10-29: 금속성 강도 — the metallic map's strength)
    if j.get('lod_protect') is not None:
        env['LOD_PROTECT'] = str(j['lod_protect'])     # (12-17: LOD 보호 강도 — empty = make_asset's 1)
    if j.get('pmp_err') is not None:
        env['PMP_ERR'] = str(j['pmp_err'])             # (12-17: 리메시 곡률 오차 in voxels — empty = post_mesh's 0.1)
    if j.get('seed_pick') is not None:
        env['SEED_PICK'] = str(j['seed_pick'])         # (the settings tab's 시드 후보 수; a fixed seed turns the pick off in make_asset)
    # (11-23 user) the switches that set an environment variable (none at present — 11-28)
    for k_, (_, how) in SWITCHES.items():
        if how.startswith('env ') and sw.get(k_, False):
            for a_ in how[4:].split():                  # (one or more NAME=VALUE)
                n_, v_ = a_.split('=')
                env[n_] = v_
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
        j['error'], j['error_args'] = 'err.copy_failed', {'detail': str(e)}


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
            # (11-25 user) the group written down, so that a page server started again ends it when this one stopped
            # without doing so (stop_left_runs)
            open(os.path.join(jd, PGID_FILE), 'w').write(str(p.pid))
            rc = p.wait()
        RUNNING.pop(nxt['id'], None)
        try:
            os.killpg(p.pid, signal.SIGKILL)                    # whatever it left behind
        except (ProcessLookupError, PermissionError):
            pass
        try:
            os.remove(os.path.join(jd, PGID_FILE))
        except OSError:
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


def pmp_err(req):
    """The settings tab's 리메시 곡률 오차 (voxels, 0.02–1) from a request, None when empty or out of range (0.1)."""
    try:
        v = float(req.get('pmp_err'))
    except (TypeError, ValueError):
        return None
    return v if 0.02 <= v <= 1.0 else None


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
    env = step_env(dict(os.environ, DEPTH_CACHE=os.path.join(jd, 'depth_cache'), PANEL_PREVIEW='1',
                        MASK_CACHE=os.path.join(jd, 'mask_cache'),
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
                if vote_first(jd):
                    ps = [s_ for s_ in ps if s_ != 'project']     # (11-11: the default path has no redraw step)
                shape_ok, tex_ok = made(jd)
                skip = skipped(j) if j['status'] == 'running' else []
                running = j['status'] == 'running'
                out.append(dict(j, step=cur, done=len(set(skip) | {s for s in ran if s in ps}), total=len(ps),
                                seconds=round(sum(steps.values())), vram=vmax, vram_own=vown, shape_ok=shape_ok, tex_ok=tex_ok,
                                shape_glb=shape_ok and os.path.exists(os.path.join(jd, 'shape.glb')), lods=lods_of(jd),
                                lods_set=j.get('lods') or '',
                                ana_ok=analysed(jd), chk_ok=os.path.exists(os.path.join(jd, 'asset_check.json')),
                                eta=eta(j, cur, steps, ran, skip) if running else None,
                                stalled=stalled(j, jd, cur) if running else None))
            g_ = chosen_gpu(st)
            return self.send(200, {'jobs': out, 'outdir': st.get('outdir', ''), 'steps': [s_ for s_ in STEPS if s_ not in ('rails', 'tubes')], 'gpus': gpus(),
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
                  or re.fullmatch(r'lod\d+\.glb|panels(_\d+)?_mask\.png', name)) and \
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
                return self.send(400, {'error': 'err.multi_upload'})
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
                    return self.send(400, {'error': 'err.read_picture', 'args': {'name': n, 'detail': str(e)}})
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
            job = {'id': jid, 'name': names[0] if len(names) == 1 else f'{names[0]} +{len(names) - 1}', 'label': label,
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
                    return self.send(400, {'error': 'err.read_glb', 'args': {'detail': str(e)[:200]}})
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
        m = re.match(r'/api/job/([\w.-]+)/(start|cancel|delete|resume|texture|analyze|outdir|ref)$', u.path)
        if not m:
            return self.send(404, {'error': 'no such action'})
        jid, act = m.groups()
        with LOCK:
            st = load()
            j = st['jobs'].get(jid)
            if not j:
                return self.send(404, {'error': 'no such job'})
            if act == 'outdir':
                # (11-22 user: one save folder per job) the folder this job's results are copied to when it ends — set
                # from the page's box while the job is selected, whatever its state (queued and running included: the
                # copy is made at the end); a job already done copies there on its next run
                j['outdir'] = (json.loads(body or b'{}').get('outdir') or '').strip()
                st['outdir'] = j['outdir']
                save(st)
                return self.send(200, {'ok': True, 'outdir': j['outdir']})
            if act == 'ref':
                # (11-23 user) an imported glb's reference pictures (a sheet as for a generation): its texture made from
                # them (make_asset --ref, output/ref_texture.py) instead of the glb's own colours (none: a plain grey)
                if not j.get('imported'):
                    return self.send(409, {'error': 'err.ref_glb_only'})
                if j['status'] in ('queued', 'running'):
                    return self.send(409, {'error': 'err.busy'})
                ext = os.path.splitext(urllib.parse.unquote(self.headers.get('X-Filename', 'ref.png')))[1].lower() or '.png'
                if not body:
                    j.pop('ref', None)
                else:
                    path = os.path.join(JOBS, jid, 'ref' + ext)
                    open(path, 'wb').write(body)
                    j['ref'] = path
                save(st)
                return self.send(200, j)
            if act == 'resume':
                # a failed or cancelled job again from the step it stopped at (make_asset --from; its earlier outputs stay)
                if j['status'] not in ('failed', 'cancelled'):
                    return self.send(409, {'error': 'err.resume_only'})
                cur, _, _, _ = progress(os.path.join(JOBS, jid))
                j['resume_from'] = cur if cur in part_steps(j) else part_steps(j)[0]
                j['status'], j['error'] = 'queued', ''
                save(st)
                return self.send(200, {'ok': True, 'from': j['resume_from']})
            if act == 'texture':
                # the texture on the shape this job made (make_asset --from texture: texture, bake, LOD)
                if j['status'] in ('queued', 'running'):
                    return self.send(409, {'error': 'err.busy'})
                if not made(os.path.join(JOBS, jid))[0]:
                    return self.send(409, {'error': 'err.shape_first'})
                j.pop('resume_from', None)
                j.update(part='texture', status='queued', error='', copied_to='', gpu=chosen_gpu(st),
                         mat_rough=mat_rough(json.loads(body or b'{}')), mat_metal=mat_num(json.loads(body or b'{}'), 'mat_metal'),
                         lods=lods_spec(json.loads(body or b'{}')), lod_protect=mat_num(json.loads(body or b'{}'), 'lod_protect'))
                save(st)
                return self.send(200, j)
            if act == 'analyze':
                # the job list's 형상 분석 (10-25 user): an imported glb, or a job made before the analysis was part of the
                # run — the analysis alone, queued like a run (it uses the GPU); density ANA_DENSITY's default
                if j['status'] in ('queued', 'running'):
                    return self.send(409, {'error': 'err.busy'})
                if not made(os.path.join(JOBS, jid))[0]:
                    return self.send(409, {'error': 'err.analyze_shape'})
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
                    return self.send(409, {'error': 'err.cancel_first'})
                del st['jobs'][jid]
                save(st)
                return self.send(200, {'ok': True})
            req = json.loads(body or b'{}')
            if j.get('imported'):
                # (11-01 user) an imported glb's shape made by this pipeline: closed, reduced, analysed and checked
                # (make_asset --imported: solidify … analysis); its texture is the [텍스처 생성] button's
                if j['status'] in ('queued', 'running'):
                    return self.send(409, {'error': 'err.busy'})
                sw = {k: bool(req.get('switches', {}).get(k, v[0])) for k, v in SWITCHES.items()}
                j.pop('resume_from', None)
                j.update(part='shape', quality=req.get('quality', 'low'), switches=sw, outdir=(req.get('outdir') or '').strip(),
                         status='queued', error='', copied_to='', gpu=chosen_gpu(st), lods=lods_spec(req),
                         lod_protect=mat_num(req, 'lod_protect'), pmp_err=pmp_err(req),
                         label=(req.get('label') or j['label']).strip())
                st['outdir'] = j['outdir']
                save(st)
                return self.send(200, j)
            if j['status'] not in ('check', 'failed', 'cancelled', 'done'):
                return self.send(409, {'error': 'err.busy'})
            if float(req.get('length') or 0) <= 0:
                return self.send(400, {'error': 'err.length'})
            views = {v['index']: v for v in j['views']}
            boxes = {}
            for v in req.get('views', []):
                if v.get('on') and v.get('role') in ROLES and v['index'] in views:
                    if v['role'] in boxes:
                        return self.send(400, {'error': 'err.role_twice', 'args': {'role': v['role']}})
                    boxes[v['role']] = views[v['index']]['box']
                    if views[v['index']].get('file'):
                        boxes.setdefault('files', {})[v['role']] = views[v['index']]['file']   # (one picture per view)
                    if v['role'] == 'side_mirror':
                        b = views[v['index']].get('bow_right')
                        if (views[v['index']].get('nose') or '').startswith('unsure'):
                            b = None                                       # its own read held back: follow the side
                        boxes['mirror_flip'] = (not b) if b is not None else not bool(req.get('flip'))
            if 'front' not in boxes:
                return self.send(400, {'error': 'err.front_on'})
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
                     lods=lods_spec(req), lod_protect=mat_num(req, 'lod_protect'), pmp_err=pmp_err(req))
            st['outdir'] = j['outdir']
            save(st)
            return self.send(200, j)


PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>2D → 3D Asset Maker</title>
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
.maskov{position:absolute;left:0;top:0;pointer-events:none}
.box{position:absolute;border:2px solid #22d3ee;border-radius:2px}.box.off{border-color:#555;border-style:dashed;background:rgba(0,0,0,.45)}
.tag{position:absolute;left:-2px;top:-30px;display:flex;gap:4px;align-items:center;background:#0e7490;padding:2px 4px;border-radius:4px;white-space:nowrap}
.box.off .tag{background:#444}.tag select{padding:1px 4px}.tog{position:relative;width:34px;height:18px;border-radius:9px;background:#555;cursor:pointer;flex:none}
.tog::after{content:'';position:absolute;top:2px;left:2px;width:14px;height:14px;border-radius:50%;background:#fff;transition:.15s}
.tog.on{background:var(--ok)}.tog.on::after{left:18px}#mode button small{display:block;font-size:11px;opacity:.85}#drop.has{padding:6px}#drop .strip{display:flex;gap:4px;flex-wrap:wrap;justify-content:center}
#drop img{max-width:100%;max-height:110px;object-fit:contain;border:1px solid var(--line);border-radius:4px;background:#0f1115;pointer-events:none}#drop.many img{height:52px;max-width:31%}
#stage.multi{display:flex;flex-wrap:wrap;gap:40px 12px;padding-top:34px}#stage .pic{position:relative;max-width:calc(50% - 6px)}
#stage .pic img{display:block}#stage .pic .fn{font-size:11px;color:var(--dim);margin-top:2px}model-viewer{width:100%;height:62vh;background:#0f1115;border-radius:8px}
.card{border:1px solid var(--line);border-radius:8px;padding:8px;margin-bottom:8px;cursor:pointer}.card.sel{border-color:var(--acc)}
.card.need{border:2px solid #f59e0b;background:rgba(245,158,11,.08)}.card.need .st.check{color:#f59e0b;font-weight:bold}
.bar{height:6px;background:#2a2e37;border-radius:3px;overflow:hidden;margin:6px 0}.bar i{display:block;height:100%;background:var(--acc)}
.st{font-size:12px;color:var(--dim)}.done{color:var(--ok)}.failed,.cancelled{color:var(--bad)}pre{white-space:pre-wrap;font-size:11px;margin:0}
label.sw{display:flex;gap:8px;align-items:flex-start;padding:5px 0;border-bottom:1px solid #262a32}label.sw small{color:var(--dim);display:block}
</style></head><body>
<section>
 <div class="blk"><h3 data-i="in.title"></h3><div class="seg" id="mode" style="margin-bottom:8px"><button id="m_single" data-i-title="mode.single_tip"><span data-i="mode.single"></span><small data-i="mode.single_sub"></small></button><button id="m_multi" data-i-title="mode.multi_tip"><span data-i="mode.multi"></span><small data-i="mode.multi_sub"></small></button></div>
  <div id="drop"></div>
  <input type="file" id="file" accept="image/*,.glb" multiple hidden></div>
 <div class="blk"><h3 data-i="name.title"></h3><div class="row"><input id="label" class="w" data-i-ph="name.ph" translate="no"></div>
  <div class="row" style="margin-top:6px"><input id="length" type="number" step="0.01" min="0" style="width:90px" placeholder="m"> m <small class="st" data-i="name.longest"></small></div></div>
 <div class="blk"><h3 data-i="q.title"></h3><div class="seg" id="qseg"><button data-q="low" class="sel" data-i="q.low"></button><button data-q="high" data-i="q.high"></button></div></div>
 <div class="blk"><h3 data-i="seed.title"></h3><div class="row"><label><input type="checkbox" id="seedfix"> <span data-i="seed.fixed"></span></label>
  <input id="seed" type="number" min="0" style="width:140px" disabled data-i-ph="seed.ph"></div></div>
 <div class="blk"><h3 data-i="out.title"></h3><div class="row"><input id="outdir" style="flex:1;min-width:0" data-i-ph="out.ph" translate="no">
  <button id="pickdir" data-i="out.pick"></button></div>
  <h3 style="margin-top:10px" data-i="glb.title"></h3><div class="row"><button id="glbbtn" data-i="glb.btn"></button>
  <small class="st" data-i="glb.sub"></small></div>
  <input type="file" id="glbfile" accept=".glb" multiple hidden></div>
 <div class="blk" style="margin-top:auto"><button id="go" class="pri w" disabled data-i="go.shape"></button>
  <button id="tex" class="pri w" style="margin-top:6px" disabled data-i="go.tex"></button>
  <div class="st" style="margin-top:4px" data-i="go.hint"></div><div id="msg" class="st" style="margin-top:6px"></div></div>
</section>
<section>
 <div class="tabs" id="ctabs"><button data-t="views" class="sel" data-i="tab.views"></button><button data-t="result" data-i="tab.result"></button><button data-t="analysis" data-i="tab.analysis"></button><button data-t="check" data-i="tab.check"></button><span id="hw" class="st" style="margin-left:auto;padding:9px 12px"></span></div>
 <div class="pane sel" id="p_views"><div class="row" style="margin-bottom:34px"><label><input type="checkbox" id="flip"> <span data-i="views.flip"></span></label>
  <small class="st" data-i="views.hint"></small></div>
  <div id="ask"></div><div id="stage"><div class="st" data-i="views.empty"></div></div></div>
 <div class="pane" id="p_result"><div id="res" class="st" data-i="res.empty"></div></div>
 <div class="pane" id="p_analysis"><div id="ana" class="st" data-i="ana.empty"></div></div>
 <div class="pane" id="p_check"><div id="chk" class="st" data-i="chk.empty"></div></div>
</section>
<section>
 <div class="tabs" id="rtabs"><button data-t="jobs" class="sel" data-i="tab.jobs"></button><button data-t="settings" data-i="tab.settings"></button><button data-t="log" data-i="tab.log"></button>
  <select id="lang" translate="no" title="Language / 언어" style="margin:5px 8px 5px auto;padding:2px 6px"><option value="en">English</option><option value="ko">한국어</option></select></div>
 <div class="pane sel" id="p_jobs"></div><div class="pane" id="p_settings"></div><div class="pane" id="p_log"><pre id="log" translate="no"></pre></div>
</section>
<script>
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
// (11-03 user) the page's languages: every string the page shows by its key, English the base table (a key missing in
// another language falls back to it, then to the key). Another language = another table here and an <option> in #lang.
const I18N={
en:{
 'app.title':'2D → 3D Asset Maker','app.need':'⚠ choice needed · ',
 'in.title':'Input images','mode.single':'Single image','mode.single_sub':'(turnaround sheet OK)','mode.single_tip':'One turnaround sheet',
 'mode.multi':'Multiple images','mode.multi_sub':'(one picture per view)','mode.multi_tip':'One picture per view',
 'drop.single':'Drop sheet pictures here or click to choose','drop.single_sub':'Several at once — one job per picture',
 'drop.multi':'Drop all the view pictures at once or click to choose',
 'drop.multi_sub':'front, side, rear, plan … — all one job (in order: front, side, rear, plan)',
 'name.title':'Name · real size','name.ph':'Name','name.longest':'longest side',
 'q.title':'Resolution','q.low':'Low','q.high':'High',
 'seed.title':'Seed','seed.fixed':'Fixed','seed.ph':'random when unchecked',
 'out.title':'Save folder','out.ph':'e.g. F:\\assets\\plane','out.pick':'Browse','out.pick_msg':'Check the Windows folder dialog',
 'glb.title':'Import 3D model','glb.btn':'Import glb','glb.sub':'A glb made elsewhere — clean-up, analysis and texture by this pipeline',
 'glb.loading':'Importing glb: {name}','glb.done':'Imported — analyse it with [Shape analysis] in the job list',
 'glb.ref':'Reference pictures for the texture (a sheet as for a generation):','glb.ref_set':'set — [Generate texture] colours the shape from them','glb.ref_none':'none — the glb\'s own colours (grey if it has none)','err.ref_glb_only':'Reference pictures are for an imported glb.',
 'glb.note':'Imported glb — no view pictures. [Generate shape] = close, reduce and tidy this mesh, then analysis and checks (clean-up); [Generate texture] = bake the original colours onto new UVs and make the LODs (the original shape as it is before a clean-up). See the Result, Shape analysis and Checks tabs.',
 'go.shape':'Generate shape','go.tex':'Generate texture','go.hint':'Make the shape first, check it, then add the texture',
 'go.shape_queued':'Shape generation queued','go.tex_queued':'Texture generation queued',
 'tab.views':'Views','tab.result':'Result','tab.analysis':'Shape analysis','tab.check':'Checks','tab.jobs':'Jobs','tab.settings':'Settings','tab.log':'Log',
 'views.flip':'Flip side view','views.hint':'The side view must face left · each box has a role and an on/off — turn off views the sheet lacks',
 'views.empty':'Add a sheet on the left; the detected views appear here.',
 'res.empty':'Pick a finished job in the list to see its result here.',
 'ana.empty':'Pick a job with a shape to see its shape analysis (geometry metadata) here.',
 'chk.empty':'Pick a job to see its checks per use (3D printing, PC/WebGL, mobile, physics) here.',
 'detect.n':'Detecting views: {n} pictures','detect.one':'Detecting views: {name}',
 'detect.warn':'Detection warning: ',
 'box.toggle':'turn this view on/off',
 'ask.miss':'<b>On hold — could not find: {what}.</b> Choose that view\'s role in the boxes below.',
 'ask.side':'<b>On hold — could not tell the side view\'s front from its back.</b> Click the picture with the front (the side the front view shows) on the <b>left</b>.',
 'ask.front_ref':'Front (reference)','ask.as_drawn':'As drawn','ask.flipped':'Flipped','ask.side_set':'Side direction set: {v} · ','ask.again':'Choose again',
 'ask.top':'<b>On hold — could not tell the top (plan) view\'s direction.</b> <span class="st">Click the picture with the front (the side the front view shows) at the <b>bottom</b> (judgement margin {m}).</span>',
 'ask.auto':'As judged','ask.asis':'As is','ask.left90':'90° left','ask.right90':'90° right',
 'role.front':'Front','role.side':'Side','role.rear':'Rear','role.side_mirror':'Mirrored side','role.top':'Plan','role.off':'(none)',
 'step.analysis':'Shape analysis','step.panels':'Detect views','step.views':'Prepare input','step.cameras':'Cameras','step.witness':'Depth witnesses',
 'step.struct':'Structure','step.generate':'Skeleton','step.project':'Projection','step.integrate':'Ballot (integration)',
 'step.regen':'Shape generation','step.parts':'Parts','step.relations':'Relations','step.texture':'Texture','step.repair':'Stage 5','step.shape':'Stage 6',
 'step.solidify':'Closed surface','step.rails':'Railings','step.qem':'QEM','step.tubes':'Tubes','step.lines':'Thin lines','step.bake':'Bake','step.lod':'LOD','step.sheet':'Summary',
 'status.check':'Waiting for view check','status.queued':'Queued','status.running':'Running','status.done':'Done','status.failed':'Failed','status.cancelled':'Cancelled',
 'part.shape':'Shape','part.texture':'Texture','status.top_wait':'Choose the top view direction',
 'job.progress':'{step} · {done}/{total} steps','job.eta':' · about {t} left','job.saved':'· saved to: ','job.saveto':'save folder: ','job.cancel':'Cancel',
 'job.stalled':'No output for {t} — the step may be stuck. Cancel it and resume from that step.','job.resume':'Resume','job.resume_from':'Resume (from {step})','job.analyze':'Shape analysis','job.analyze_again':'Shape analysis again',
 'job.remove':'Remove from list','job.none':'No jobs.','job.remove_confirm':'Remove from the list? (The job\'s files are kept)',
 'time.ms':'{m} min {s} s','time.s':'{s} s',
 'gpu.title':'GPU','gpu.note':'New jobs run on this GPU. The shape token cap scales with VRAM (8 GB → 8,000).','gpu.none':'No NVIDIA GPU found (nvidia-smi).',
 'set.title':'Switches (the defaults are the settled pipeline)','set.reset':'Reset to defaults',
 
 'sw.facecut':'Face-on cut (stage 5)','sw.facecut_sub':'a plate seen face-on is cut where the drawings show nothing — off: ~30 s less',
 'sw.lines':'Restore thin lines','sw.lines_sub':'wires and struts at their real thickness; a line stands only when both its ends meet the shape',
 
 
 'set.rough':'Material roughness','set.rough_sub':'0 (mirror) – 1 (matte). Empty = the generator\'s value. One value for the whole surface — applies on the next Generate texture',
 'set.metal':'Metallic strength','set.metal_sub':'0 (non-metal) – 1. Empty = default (0.8). Multiplies only where judged metal — then [Generate texture]',
 'set.protect':'LOD protection','set.protect_sub':'0 (a plain reduction) – 1 (on). Empty = 1. How strongly each LOD\'s reduction spares folds, thin walls and boundaries — applies on the next Generate texture',
 'set.pmperr':'Remesh curvature error','set.pmperr_sub':'In voxels, 0.02–1. Empty = 0.1. Larger = wide flat panels get larger triangles (too large can merge neighbouring panels) — applies on the next Generate shape',
 'set.lods':'LOD face counts','set.lods_sub':'From LOD0, comma-separated: full (as is) · a face count (100000) · a share of the original (35%). e.g. game 100000,30000,5000 / mobile 20000,5000,1500. Empty = full,35%. Each level is checked and untangled after reduction — then [Generate texture]',
 'res.not_yet':'not yet','res.shape_only':'Shape only','res.texture':'Texture','res.review':'Review image (full size)',
 'res.shape_only_msg':'Only the shape is made — check it, then press [Generate texture] on the left to add the texture.',
 'vram':'VRAM peak, this job {own} MiB (whole GPU peak {all} MiB — other programs included)',
 'badge.pass':'Pass','badge.warn':'Warn','badge.fail':'Fail','badge.info':'Info','badge.manual':'By eye',
 'use.print':'3D printing','use.pc_webgl':'PC game / WebGL','use.mobile':'Mobile game','use.physics':'Physics simulator',
 'chk.pick':'Pick a job to see its checks here.','chk.pending':'Checks are made at the end of the analysis and LOD steps — they appear here when the job finishes.',
 'chk.missing':'This job has no checks — the [Shape analysis] button in the job list makes the analysis and the checks.',
 'th.item':'Item','th.value':'Value','th.verdict':'Verdict','th.need':'Weight','th.notes':'Notes','th.group':'Group',
 'sec.A':'A Common','sec.B':'B Geometry integrity','sec.C':'C Rendering','sec.D':'D Real-time performance','chk.per_file':'Per file',
 'need.required':'Required','need.recommended':'Recommended','need.optional':'Optional','need.conditional':'Conditional','need.important':'Important','need.required_if':'Required if applicable',
 'chk.summary':'Verdicts follow the tables of the requirements spec (11-01). info = a value without a limit, manual = an item to check in the pictures',
 'chk.no_cross_count':'this file has no intersection count in the run\'s record','chk.no_textured_prim':'no textured primitive',
 'chk.mip_bleed':'mipmap bleeding','chk.by_pictures':'check in the pictures','chk.shell_each':'whether each part is a closed solid: check each shell',
 'chk.wall_by_process':'limits differ by printing process and material (spec)','chk.webgl_2k':'2K or less recommended for WebGL',
 'chk.webgl_size':'especially important for WebGL','chk.before_compression':'before compression (KTX2 etc.)',
 'chk.parts_in_analysis':'parts are in the analysis (parts.glb); the delivered glb is one mesh','chk.origin_box':'origin = box centre',
 'chk.joint_manual':'joint axes set by hand','chk.fluid_volume':'needed for fluid / volume calculations',
 'ana.volume':'Volume','ana.mass':'Mass','ana.com':'Centre of mass','ana.boundary':'Boundary','ana.difference':'Difference','ana.parts':'Parts',
 'ana.convex':'Convex pieces','ana.thickness':'Thickness','ana.seen':'Seen by the pictures',
 'ana.pick':'Pick a job with a shape to analyse it here.','ana.pending':'The shape analysis is made inside the pipeline — it appears here when the job finishes.',
 'ana.missing':'This job has no shape analysis — make it with the [Shape analysis] button in the job list.',
 'ana.old':'An analysis of the old kind — [Shape analysis again] in the job list makes the new items.',
 'how.exact_filled':'exact (after filling small holes)','how.exact':'exact (closed mesh)','how.voxel':'voxels (cell {c})',
 'a.whole':'Whole','a.value':'Value','a.method':'Method','a.volume':'Volume','a.size':'Size','a.part':'Part','a.share':'Share','a.info':'Note',
 'a.vox_vs_exact':'Voxel vs exact','a.vox_vs_exact_v':'volume {v}% · centre of mass {c}',
 'a.not_closed':'The mesh is not fully closed (open edges {o}, non-manifold {n}, self-intersecting faces {s}) — computed on voxels; may be off by a cell, {c}',
 'a.volume_m3':'Volume m³','a.mass':'Mass','a.mass_kg':'Mass kg','a.com':'Centre of mass (m)','a.inertia':'Inertia Ixx / Iyy / Izz (kg·m²)','a.inertia_p':'Inertia Ixx / Iyy / Izz',
 'a.note_volume':'red (translucent): the visible mesh · blue: the voxel solid used for the volume',
 'a.note_mass':'part colour: blue light → red heavy · density {d} kg/m³ (uniform)',
 'a.note_com':'red sphere: the whole centre of mass (red line to the floor) · small spheres: each part\'s (part colour)',
 'a.note_boundary':'red (translucent): the visible mesh · blue lines: the collision boundary\'s edges (convex decomposition, {n} pieces) · yellow: vertices',
 'a.item':'Item','a.mesh_out':'Mesh outside the boundary','a.bound_out':'Boundary outside the mesh','a.bound_face':'Boundary faces ↔ mesh',
 'a.top5':'top 5% {v}','a.max':'max {v}','a.mean':'mean {v}','a.filled':'(as much as the concave places were filled)',
 'a.wall':'Wall (when the boundary touches)','a.visible':'Visible mesh','a.sinks':'sinks in','a.floats':'floats',
 'a.note_diff':'mesh colour: red = the mesh sticks out of the collision boundary · blue = the boundary lies outside the mesh · white = equal (colour ends ±{r})',
 'a.mesh_out_area':'Mesh area outside the boundary','a.how_far_out':'How far out','a.bound_how_far':'How far the boundary is outside',
 'a.note_parts':'parts from: {f} · a colour per part','a.size_m':'Size (m)','a.area':'Area m²','a.seen_share':'Seen share',
 'a.contacts':'contacts (approximate — the voxel boundary between parts, not the touching area): {c}','a.none':'none',
 'a.part_approx':'per-part values are approximate: the voxel solid, each cell given to the part of its nearest surface vertex — parts that touch can take from each other',
 'a.mesh_state':'mesh: open edges {o} · non-manifold {n} · self-intersecting faces {s} · symmetry (x=0) {y}',
 'a.note_convex':'convex pieces for a physics engine\'s collisions — a colour per piece. convex.glb goes into an engine as it is',
 'a.pieces':'Pieces','a.vertices':'Vertices','a.input':'Input','a.time':'Time',
 'a.note_thick':'colour: thin red → thick blue ({r})','a.min':'min','a.p5':'bottom 5%','a.median':'median',
 'a.note_seen':'green: faces the input pictures saw · orange: faces the generator guessed',
 'a.area_seen':'Area seen','a.area_guessed':'Area guessed','a.faces':'{n} faces','a.units':'units: m · glb axes (Y up) · {s} s',
 'err.multi_upload':'The multi-picture upload went wrong','err.read_picture':'Could not read the picture: {name} ({detail})',
 'err.read_glb':'Could not read the glb: {detail}','err.resume_only':'Only failed or cancelled jobs can be resumed',
 'err.busy':'Already queued or running','err.shape_first':'Make the shape first','err.analyze_shape':'Only jobs with a shape can be analysed',
 'err.cancel_first':'Cancel the running job first','err.length':'Enter the real size (longest side, m)',
 'err.role_twice':'Role \'{role}\' is in two boxes','err.front_on':'The front view must be on',
 'err.copy_failed':'Copy failed: {detail}','err.server_stopped':'Stopped — the page server went down',
},
ko:{
 'app.title':'2D → 3D 에셋 생성기','app.need':'⚠ 선택 필요 · ',
 'in.title':'입력 이미지','mode.single':'단일 이미지','mode.single_sub':'(턴어라운드 가능)','mode.single_tip':'턴어라운드 시트 한 장',
 'mode.multi':'멀티 이미지','mode.multi_sub':'(여러 장의 이미지)','mode.multi_tip':'시점마다 그림 한 장',
 'drop.single':'시트 그림을 끌어다 놓거나 눌러서 고르기','drop.single_sub':'여러 장 가능 — 장마다 작업이 하나씩',
 'drop.multi':'시점별 그림을 한꺼번에 끌어다 놓거나 눌러서 고르기',
 'drop.multi_sub':'정면·측면·후면·평면도 등 — 모두 작업 하나 (넣은 순서대로 정면·측면·후면·평면도)',
 'name.title':'이름 · 실제 크기','name.ph':'이름','name.longest':'가장 긴 변',
 'q.title':'해상도','q.low':'저해상도','q.high':'고해상도',
 'seed.title':'난수','seed.fixed':'고정','seed.ph':'체크를 풀면 무작위',
 'out.title':'저장 경로','out.ph':'예: F:\\에셋\\비행기','out.pick':'폴더 선택','out.pick_msg':'Windows 폴더 선택 창을 확인하세요',
 'glb.title':'3D 모델 불러오기','glb.btn':'glb 불러오기','glb.sub':'다른 도구로 만든 glb — 형상 정리·분석과 텍스처를 이 파이프라인으로',
 'glb.loading':'glb 불러오는 중: {name}','glb.done':'불러왔습니다 — 작업 목록의 [형상 분석]으로 분석합니다',
 'glb.ref':'텍스처 참조 이미지(생성 때와 같은 사방도 시트):','glb.ref_set':'지정됨 — [텍스처 생성]이 이 그림으로 색을 입힘','glb.ref_none':'없음 — glb 자체 색(없으면 회색)','err.ref_glb_only':'참조 이미지는 불러온 glb 작업에만 쓸 수 있습니다.',
 'glb.note':'불러온 glb — 시점 그림 없음. [형상 생성] = 이 메시를 닫고 줄이고 다듬어 분석·검증까지(형상 정리), [텍스처 생성] = 원본 색을 새 UV에 다시 굽고 LOD까지(형상 정리 전이면 원본 형상 그대로). 결과·형상 분석·검증 탭에서 봅니다.',
 'go.shape':'형상 생성','go.tex':'텍스처 생성','go.hint':'형상을 먼저 만들고, 확인한 뒤 텍스처를 입힙니다',
 'go.shape_queued':'형상 생성을 대기열에 넣었습니다','go.tex_queued':'텍스처 생성을 대기열에 넣었습니다',
 'tab.views':'시점 선택','tab.result':'결과','tab.analysis':'형상 분석','tab.check':'검증','tab.jobs':'작업','tab.settings':'설정','tab.log':'로그',
 'views.flip':'측면 좌우 뒤집기','views.hint':'측면도는 앞쪽이 왼쪽이어야 합니다 · 상자마다 역할과 켜기/끄기 — 그 시점이 없는 시트는 끄면 됩니다',
 'views.empty':'왼쪽에 시트 그림을 넣으면 판별된 시점이 여기 나옵니다.',
 'res.empty':'작업 목록에서 끝난 작업을 고르면 결과가 여기 나옵니다.',
 'ana.empty':'작업 목록에서 형상이 만들어진 작업을 고르면 형상 분석(지오메트리 메타데이터)이 여기 나옵니다.',
 'chk.empty':'작업 목록에서 작업을 고르면 용도별 검증(3D 프린팅·PC/WebGL·모바일·물리)이 여기 나옵니다.',
 'detect.n':'시점 판별 중: {n}장','detect.one':'시점 판별 중: {name}',
 'detect.warn':'판별 경고: ',
 'box.toggle':'이 시점 켜기/끄기',
 'ask.miss':'<b>판별 보류 — {what}을(를) 찾지 못했습니다.</b> 아래 상자에서 그 시점의 역할을 골라 주세요.',
 'ask.side':'<b>판별 보류 — 측면도의 앞뒤를 정하지 못했습니다.</b> 앞(정면도에 보이는 쪽)이 <b>왼쪽</b>에 오는 그림을 눌러 주세요.',
 'ask.front_ref':'정면 (참고)','ask.as_drawn':'그린 그대로','ask.flipped':'좌우 뒤집기','ask.side_set':'측면 방향 확정: {v} · ','ask.again':'다시 고르기',
 'ask.top':'<b>판별 보류 — 톱뷰(평면도) 방향을 정하지 못했습니다.</b> <span class="st">앞(정면도에 보이는 쪽)이 <b>아래</b>에 오는 그림을 누르세요 (판정 여유 {m}).</span>',
 'ask.auto':'판정대로','ask.asis':'그대로','ask.left90':'왼쪽 90°','ask.right90':'오른쪽 90°',
 'role.front':'정면','role.side':'측면','role.rear':'후면','role.side_mirror':'대칭 측면','role.top':'평면도','role.off':'(없음)',
 'step.analysis':'형상 분석','step.panels':'판별','step.views':'입력 준비','step.cameras':'카메라','step.witness':'깊이 증인',
 'step.struct':'구조','step.generate':'뼈대','step.project':'그림 투영','step.integrate':'투표(통합)',
 'step.regen':'형상 생성','step.parts':'부품','step.relations':'관계','step.texture':'텍스처','step.repair':'5단계','step.shape':'6단계',
 'step.solidify':'닫힌 표면','step.rails':'난간','step.qem':'면 줄이기','step.tubes':'관','step.lines':'가는 선','step.bake':'굽기','step.lod':'LOD','step.sheet':'요약',
 'status.check':'시점 확인 대기','status.queued':'대기','status.running':'실행 중','status.done':'완료','status.failed':'실패','status.cancelled':'취소',
 'part.shape':'형상','part.texture':'텍스처','status.top_wait':'톱뷰 방향 선택 필요',
 'job.progress':'{step} · {done}/{total} 단계','job.eta':' · 남은 시간 약 {t}','job.saved':'· 저장: ','job.saveto':'저장 폴더: ','job.cancel':'취소',
 'job.stalled':'{t}째 출력 없음 — 멈췄을 수 있습니다. 취소한 뒤 이어서 실행해 보세요.','job.resume':'이어서 실행','job.resume_from':'이어서 실행 ({step}부터)','job.analyze':'형상 분석','job.analyze_again':'형상 분석 다시',
 'job.remove':'목록에서 지우기','job.none':'작업이 없습니다.','job.remove_confirm':'목록에서 지울까요? (작업 파일은 남습니다)',
 'time.ms':'{m}분 {s}초','time.s':'{s}초',
 'gpu.title':'연산 GPU','gpu.note':'새로 만드는 작업부터 이 GPU로 계산합니다. 형상 토큰 상한은 VRAM에 비례(8 GB → 8,000)합니다.','gpu.none':'NVIDIA GPU를 찾지 못했습니다(nvidia-smi).',
 'set.title':'선택 스위치 (기본값은 확정 파이프라인)','set.reset':'기본값으로',
 
 'sw.facecut':'정면 자르기 (5단계)','sw.facecut_sub':'정면으로 보이는 판 중 그림이 비었다고 하는 곳을 자름 — 끄면 약 30초 단축',
 'sw.lines':'가는 선 복원','sw.lines_sub':'와이어·지지대를 실제 굵기로. 양 끝이 형상에 닿는 선만 남김',
 
 
 'set.rough':'재질 거칠기','set.rough_sub':'0(거울)~1(무광). 비우면 생성기 값. 표면 전체에 한 값 — 바꾼 뒤 텍스처 생성을 다시 누르면 적용',
 'set.metal':'금속성 강도','set.metal_sub':'0(비금속)~1. 비우면 기본(0.8). 금속으로 판정된 곳에만 곱함 — 바꾼 뒤 [텍스처 생성]',
 'set.protect':'LOD 보호 강도','set.protect_sub':'0(그냥 줄이기)~1(켬). 비우면 1. LOD를 줄일 때 꺾임·얇은 벽·경계를 덜 지우는 정도 — 바꾼 뒤 텍스처 생성을 다시 누르면 적용',
 'set.pmperr':'리메시 곡률 오차','set.pmperr_sub':'칸 단위, 0.02~1. 비우면 0.1. 크게 하면 넓고 평평한 판의 삼각형이 커짐(너무 크면 이웃 판이 합쳐질 수 있음) — 바꾼 뒤 형상 생성을 다시 누르면 적용',
 'set.lods':'LOD 면 수','set.lods_sub':'LOD0부터 쉼표로: full(원본 그대로)·면 수(100000)·원본 대비 비율(35%). 예) 게임 100000,30000,5000 / 모바일 20000,5000,1500. 비우면 full,35%. 단계마다 감축 뒤 무결성 검사·교차 정리 — 바꾼 뒤 [텍스처 생성]',
 'res.not_yet':'아직 없음','res.shape_only':'형상만','res.texture':'텍스처','res.review':'검토 그림 크게',
 'res.shape_only_msg':'형상만 만들어진 상태입니다 — 확인한 뒤 왼쪽의 [텍스처 생성]을 누르면 텍스처가 입혀집니다.',
 'vram':'VRAM 작업 몫 최대 {own} MiB (GPU 전체 최대 {all} MiB — 다른 프로그램 사용량 포함)',
 'badge.pass':'통과','badge.warn':'주의','badge.fail':'불합격','badge.info':'참고','badge.manual':'육안',
 'use.print':'3D 프린팅','use.pc_webgl':'PC 게임 / WebGL','use.mobile':'모바일 게임','use.physics':'물리 시뮬레이터',
 'chk.pick':'작업을 고르면 여기서 검증 결과를 봅니다.','chk.pending':'검증은 형상 분석·LOD 단계 끝에 만들어집니다 — 작업이 끝나면 여기 나옵니다.',
 'chk.missing':'이 작업에는 검증 결과가 없습니다 — 작업 목록의 [형상 분석] 버튼을 누르면 분석과 검증을 함께 만듭니다.',
 'th.item':'항목','th.value':'값','th.verdict':'판정','th.need':'중요도','th.notes':'비고','th.group':'구분',
 'sec.A':'A 공통','sec.B':'B 기하 무결성','sec.C':'C 렌더링','sec.D':'D 실시간 성능','chk.per_file':'파일별 수치',
 'need.required':'필수','need.recommended':'권장','need.optional':'선택','need.conditional':'조건부','need.important':'중요','need.required_if':'해당 시 필수',
 'chk.summary':'판정은 요구 스펙.txt(11-01)의 표 기준. info = 기준값 없는 수치, manual = 그림으로 확인할 항목',
 'chk.no_cross_count':'이 파일은 실행 기록에 교차 수가 없음','chk.no_textured_prim':'텍스처가 있는 프리미티브 없음',
 'chk.mip_bleed':'밉맵 번짐','chk.by_pictures':'그림으로 확인','chk.shell_each':'부품마다 닫힌 솔리드인지는 각 셸 확인',
 'chk.wall_by_process':'출력 방식·재료마다 기준이 다름(스펙)','chk.webgl_2k':'WebGL은 2K 이하 권장',
 'chk.webgl_size':'WebGL은 특히 중요','chk.before_compression':'압축(KTX2 등) 전 기준',
 'chk.parts_in_analysis':'부품은 분석(parts.glb)에 있고 납품 glb는 한 메시','chk.origin_box':'원점 = 상자 중심',
 'chk.joint_manual':'관절축은 수동 지정','chk.fluid_volume':'유체·체적 계산이면 필요',
 'ana.volume':'부피','ana.mass':'질량','ana.com':'무게중심','ana.boundary':'경계','ana.difference':'차이','ana.parts':'부품',
 'ana.convex':'볼록 조각','ana.thickness':'두께','ana.seen':'그림이 본 곳',
 'ana.pick':'형상이 만들어진 작업을 고르면 여기서 분석합니다.','ana.pending':'형상 분석은 생성 파이프라인 안에서 만들어집니다 — 작업이 끝나면 여기 나옵니다.',
 'ana.missing':'이 작업에는 형상 분석이 없습니다 — 작업 목록의 [형상 분석] 버튼으로 만듭니다.',
 'ana.old':'이전 방식의 분석 결과입니다 — 작업 목록의 [형상 분석 다시]로 새 항목을 만듭니다.',
 'how.exact_filled':'정확 계산 (작은 구멍을 메운 뒤)','how.exact':'정확 계산 (닫힌 메시)','how.voxel':'복셀 계산 (한 칸 {c})',
 'a.whole':'전체','a.value':'값','a.method':'계산 방식','a.volume':'부피','a.size':'크기','a.part':'부품','a.share':'비율','a.info':'참고',
 'a.vox_vs_exact':'복셀과 정확 계산 차이','a.vox_vs_exact_v':'부피 {v}% · 무게중심 {c}',
 'a.not_closed':'메시가 완전히 닫혀 있지 않아(열린 모서리 {o}, 비다양체 {n}, 자기 교차 면 {s}) 복셀로 계산 — 한 칸 {c}만큼 어긋날 수 있음',
 'a.volume_m3':'부피 m³','a.mass':'질량','a.mass_kg':'질량 kg','a.com':'무게중심 (m)','a.inertia':'관성 Ixx / Iyy / Izz (kg·m²)','a.inertia_p':'관성 Ixx / Iyy / Izz',
 'a.note_volume':'빨강(반투명): 보이는 메시 · 파랑: 부피 계산에 쓴 복셀 솔리드',
 'a.note_mass':'부품 색: 파랑 가벼움 → 빨강 무거움 · 밀도 {d} kg/m³ (균일)',
 'a.note_com':'빨간 구: 전체 무게중심(바닥까지 빨간 선) · 작은 구: 부품별 무게중심(부품 색)',
 'a.note_boundary':'빨강(반투명): 보이는 메시 · 파랑 선: 충돌 경계(볼록 분해 {n}조각)의 모서리 · 노랑: 꼭짓점',
 'a.item':'항목','a.mesh_out':'메시가 경계 밖','a.bound_out':'경계가 메시 밖','a.bound_face':'경계 면 ↔ 메시',
 'a.top5':'상위 5% {v}','a.max':'최대 {v}','a.mean':'평균 {v}','a.filled':'(오목한 곳이 메워진 만큼)',
 'a.wall':'벽 (경계가 닿을 때)','a.visible':'보이는 메시','a.sinks':'파고듦','a.floats':'떠 있음',
 'a.note_diff':'메시 표면 색: 빨강 = 메시가 충돌 경계 밖으로 나옴 · 파랑 = 경계가 메시보다 바깥 · 흰색 = 일치 (색 끝 ±{r})',
 'a.mesh_out_area':'메시가 경계 밖인 면적','a.how_far_out':'나온 정도','a.bound_how_far':'경계가 바깥인 정도',
 'a.note_parts':'부품 기준: {f} · 부품마다 다른 색','a.size_m':'크기 (m)','a.area':'표면적 m²','a.seen_share':'그림이 본 비율',
 'a.contacts':'접촉 (근사값 — 부품 사이 복셀 경계이며, 맞닿은 면적이 아님): {c}','a.none':'없음',
 'a.part_approx':'부품별 값은 근사값: 복셀 솔리드의 각 칸을 가장 가까운 표면 꼭짓점의 부품에 배정 — 맞닿은 부품끼리 서로 몫이 섞일 수 있음',
 'a.mesh_state':'메시 상태: 열린 모서리 {o} · 비다양체 {n} · 자기 교차 면 {s} · 대칭(x=0) {y}',
 'a.note_convex':'물리 엔진 충돌용 볼록 조각 — 조각마다 다른 색. convex.glb를 그대로 엔진에 넣을 수 있음',
 'a.pieces':'조각 수','a.vertices':'꼭짓점','a.input':'입력','a.time':'계산 시간',
 'a.note_thick':'색: 얇음 빨강 → 두꺼움 파랑 ({r})','a.min':'최소','a.p5':'하위 5%','a.median':'중앙',
 'a.note_seen':'초록: 입력 그림이 실제로 본 면 · 주황: 생성기가 추측한 면',
 'a.area_seen':'그림이 본 면적','a.area_guessed':'추측한 면적','a.faces':'{n} 면','a.units':'단위: m · glb 좌표(Y 위) · {s} s',
 'err.multi_upload':'여러 장 업로드가 어긋났습니다','err.read_picture':'그림을 읽지 못했습니다: {name} ({detail})',
 'err.read_glb':'glb를 읽지 못했습니다: {detail}','err.resume_only':'실패하거나 취소된 작업만 이어서 실행할 수 있습니다',
 'err.busy':'이미 대기 중이거나 실행 중입니다','err.shape_first':'형상을 먼저 만들어 주세요','err.analyze_shape':'형상이 있는 작업만 분석할 수 있습니다',
 'err.cancel_first':'실행 중인 작업은 먼저 취소해 주세요','err.length':'실제 크기(가장 긴 변, m)를 적어 주세요',
 'err.role_twice':'\'{role}\' 역할이 두 상자에 있습니다','err.front_on':'정면은 켜져 있어야 합니다',
 'err.copy_failed':'복사 실패: {detail}','err.server_stopped':'페이지 서버가 멈춰 중단됨',
}};
let LANG='en';try{const l=localStorage.getItem('lang');LANG=I18N[l]?l:((navigator.language||'').startsWith('ko')?'ko':'en')}catch(e){}
const t=(k,a)=>{let s=(I18N[LANG]||{})[k];if(s===undefined)s=I18N.en[k];if(s===undefined)return k;
 return a?s.replace(/\{(\w+)\}/g,(m,n)=>a[n]!==undefined?a[n]:m):s;};
const has=k=>I18N.en[k]!==undefined;
// a server message: a key (with its args) since 11-03, plain text from older jobs and from the pipeline's own failures
const errText=(e,a)=>e&&has(e)?t(e,a||{}):(e||'');
function applyLang(){document.documentElement.lang=LANG;$$('[data-i]').forEach(e=>e.textContent=t(e.dataset.i));
 $$('[data-i-title]').forEach(e=>e.title=t(e.dataset.iTitle));$$('[data-i-ph]').forEach(e=>e.placeholder=t(e.dataset.iPh));
 const l=$('#lang');if(l)l.value=LANG;}
const stepName=s=>s?(has('step.'+s)?t('step.'+s):s):'';
// the plan view's turn asked in the middle of a run (exit 3): the job back at the check, waiting on the person
const topWait=j=>j.status==='check'&&!!j.top_ask&&!j.imported;
const stLabel=j=>topWait(j)?t('status.top_wait'):(has('part.'+j.part)&&['queued','running','done','failed','cancelled'].includes(j.status)?t('part.'+j.part)+' ':'')+(has('status.'+j.status)?t('status.'+j.status):j.status);
const canGo=j=>['check','failed','cancelled','done'].includes(j.status),canTex=j=>j.shape_ok&&!['queued','running'].includes(j.status);
const askTop=j=>!!j.top_ask&&topRot===null;
function buttons(j){$('#go').disabled=j.imported?['queued','running'].includes(j.status):(!canGo(j)||askNose(j)||askTop(j));$('#tex').disabled=j.imported?['queued','running'].includes(j.status):!canTex(j);}
const ROLES=['front','side','rear','side_mirror','top','off'];
// the switches shown in the settings tab (their names and notes: sw.<key>, sw.<key>_sub)
const SW=['facecut','lines'];
// (11-23 user: the repairs and the alignment always on; the carving gone; the thin lines a switch again)
let J=[],waitTop=new Set(),sel=null,q='low',sw={},views=[],edited=null,shown='',sure=false,topRot=null;
const od=$('#outdir');
try{od.value=localStorage.getItem('outdir')||'';sw=JSON.parse(localStorage.getItem('switches')||'{}')}catch(e){}
od.onchange=()=>{try{localStorage.setItem('outdir',od.value)}catch(e){}
 // (11-22 user: one save folder per job) the box is the selected job's folder: a change goes to that job
 if(sel)fetch('/api/job/'+sel+'/outdir',{method:'POST',body:JSON.stringify({outdir:od.value.trim()})}).then(refresh);};
$('#pickdir').onclick=async()=>{$('#msg').textContent=t('out.pick_msg');
 const r=await fetch('/api/pickdir',{method:'POST'});const o=await r.json();if(o.path){od.value=o.path;od.onchange();}$('#msg').textContent='';};
function tabs(id){$$('#'+id+' button').forEach(b=>b.onclick=()=>{$$('#'+id+' button').forEach(x=>x.classList.toggle('sel',x===b));
 const ps=[...b.parentElement.parentElement.querySelectorAll('.pane')];ps.forEach(p=>p.classList.toggle('sel',p.id==='p_'+b.dataset.t));if(b.dataset.t==='log')log();if(b.dataset.t==='views'){const j=J.find(x=>x.id===sel);if(j&&!j.imported)drawViews(j);}if(b.dataset.t==='analysis'){anaShown='';analysis(J.find(x=>x.id===sel));}if(b.dataset.t==='check'){chkShown='';checkView(J.find(x=>x.id===sel));}})}
tabs('ctabs');tabs('rtabs');const show=(t,k)=>$(`#${t} button[data-t=${k}]`).click();
$$('#qseg button').forEach(b=>b.onclick=()=>{q=b.dataset.q;$$('#qseg button').forEach(x=>x.classList.toggle('sel',x===b));try{localStorage.setItem('quality',q)}catch(e){}});
$('#seed').onchange=e=>{try{localStorage.setItem('seed',e.target.value)}catch(x){}};
$('#seedfix').onchange=e=>{$('#seed').disabled=!e.target.checked;if(e.target.checked&&!$('#seed').value)$('#seed').value=Math.floor(Math.random()*2**31)};
// the input (10-21 user): single — one turnaround sheet a job (several files: a job each); multi — one picture per
// view (a front, a side, …), all the files one job, each picture one box chosen the same way
let multi=false,dropPics=[];try{multi=localStorage.getItem('multi')==='1'}catch(e){}
function drawMode(){$('#m_single').classList.toggle('sel',!multi);$('#m_multi').classList.toggle('sel',multi);
 drawDrop();}
// the box itself: its words until a picture is chosen, then the picture in their place (11-04 user)
function drawDrop(){const d=$('#drop'),m=multi?'multi':'single';d.classList.toggle('has',dropPics.length>0);d.classList.toggle('many',dropPics.length>1);
 d.innerHTML=dropPics.length?`<div class="strip">${dropPics.map(s=>`<img src="${s}">`).join('')}</div>`:t('drop.'+m)+'<br><small>'+t('drop.'+m+'_sub')+'</small>';}
function setMode(m){multi=m;try{localStorage.setItem('multi',multi?'1':'0')}catch(e){}drawMode()}
$('#m_single').onclick=()=>setMode(false);$('#m_multi').onclick=()=>setMode(true);drawMode();
const drop=$('#drop');drop.onclick=()=>$('#file').click();$('#file').onchange=e=>up([...e.target.files]);
drop.ondragover=e=>{e.preventDefault();drop.classList.add('on')};drop.ondragleave=()=>drop.classList.remove('on');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('on');up([...e.dataTransfer.files])};
// (11-02 user) a glb's own button: the import was only the picture box taking a .glb, not to be found
$('#glbbtn').onclick=()=>$('#glbfile').click();$('#glbfile').onchange=async e=>{await up([...e.target.files]);e.target.value='';};
const esc=s=>String(s??'').replace(/&/g,'&amp;').replace(/</g,'&lt;'),NT=s=>`<span translate="no">${esc(s)}</span>`;
const thumb=src=>{dropPics=src?[src]:[];drawDrop()},strip=srcs=>{dropPics=srcs;drawDrop()};
async function up(fs){if(!fs.length)return;
 // a .glb: imported as a job to analyse (10-25), whatever the mode; the pictures go on as before
 const gl=fs.filter(f=>/\.glb$/i.test(f.name));fs=fs.filter(f=>!/\.glb$/i.test(f.name));
 for(const f of gl){$('#msg').textContent=t('glb.loading',{name:f.name});const r=await fetch('/api/upload',{method:'POST',headers:{'X-Filename':encodeURIComponent(f.name)},body:f});
  const j=await r.json();$('#msg').textContent=r.ok?t('glb.done'):errText(j.error,j.args);if(r.ok){await refresh();pick(j.id);}}
 if(!fs.length){$('#file').value='';return;}
 if(multi){$('#msg').textContent=t('detect.n',{n:fs.length});strip(fs.map(f=>URL.createObjectURL(f)));
  const r=await fetch('/api/upload',{method:'POST',headers:{'X-Filenames':encodeURIComponent(JSON.stringify(fs.map(f=>f.name))),
   'X-Sizes':fs.map(f=>f.size).join(',')},body:new Blob(fs)});const j=await r.json();
  $('#msg').textContent=r.ok?'':errText(j.error,j.args);if(r.ok){await refresh();pick(j.id);}$('#file').value='';return;}
 for(const f of fs){$('#msg').textContent=t('detect.one',{name:f.name});thumb(URL.createObjectURL(f));
 const r=await fetch('/api/upload',{method:'POST',headers:{'X-Filename':encodeURIComponent(f.name)},body:f});const j=await r.json();
 await refresh();pick(j.id);} $('#msg').textContent='';}
function pick(id){sel=id;const j=J.find(x=>x.id===id);if(!j)return;showSettings(j);edited=null;if(j.imported){thumb('');views=[];$('#stage').className='';$('#stage').innerHTML='<div class="st">'+t('glb.note')+'</div><div class="st">'+t('glb.ref')+' <input type="file" id="refin" accept="image/*"> <span id="refst">'+(j.ref?t('glb.ref_set'):t('glb.ref_none'))+'</span></div>';$('#refin').onchange=e=>{const f=e.target.files[0];if(!f)return;fetch('/api/job/'+j.id+'/ref',{method:'POST',headers:{'X-Filename':encodeURIComponent(f.name)},body:f}).then(r=>r.json()).then(x=>{if(x.error){alert(t(x.error));return;}$('#refst').textContent=t('glb.ref_set');refresh();});};$('#label').value=j.label||'';$('#length').value=j.length||'';drawJobs();buttons(j);result(j);show('ctabs','result');return;}if(j.sources)strip(j.sources.map((_,i)=>`/api/job/${j.id}/pic/${i}`));else thumb('/api/job/'+j.id+'/sheet');views=j.views.map(v=>({...v}));$('#flip').checked=!!j.flip;sure=false;topRot=(j.top_rot??null);
 $('#label').value=j.label||'';$('#length').value=j.length||'';drawViews(j);drawJobs();
 buttons(j);
 if(j.shape_ok){result(j);show('ctabs','result')}else{show('ctabs','views')}}
// the picture scaled up or down to fill the pane (the boxes follow its clientWidth); a hidden pane leaves it as is
function fit(img,w,h){const k=Math.min(w/img.naturalWidth,h/img.naturalHeight);if(!(k>0))return;
 img.style.width=Math.round(img.naturalWidth*k)+'px';img.style.height=Math.round(img.naturalHeight*k)+'px'}
function drawViews(j){const s=$('#stage'),pn=$('#p_views'),pw=pn.clientWidth-20,ph=Math.max(pn.clientHeight-20,300);s.className=j.sources?'multi':'';
 if(j.sources){s.innerHTML='';j.sources.forEach((_,i)=>{const vs=views.filter(v=>(v.pic??v.index)===i),p=document.createElement('div');p.className='pic';
   p.innerHTML=`<img src="/api/job/${j.id}/pic/${i}"><div class="fn" translate="no">${esc((vs[0]||{}).src||'')}</div>`;s.appendChild(p);
   const img=p.querySelector('img');img.onload=()=>{fit(img,(pw-12)/2,(ph-170)/2);maskOver(j,img,`panels_${i+1}_mask.png`);vs.forEach(v=>viewBox(j,v,p,img.clientWidth/img.naturalWidth))}});ask(j);
  if(j.panels_error)$('#msg').textContent=t('detect.warn')+j.panels_error.slice(-120);return;}
 s.innerHTML=`<img id="sheet" src="/api/job/${j.id}/sheet">`;const img=$('#sheet');
 img.onload=()=>{fit(img,pw,ph-90);maskOver(j,img,'panels_mask.png');const k=img.clientWidth/img.naturalWidth;views.forEach(v=>viewBox(j,v,s,k));ask(j)};
 if(j.panels_error)$('#msg').textContent=t('detect.warn')+j.panels_error.slice(-120);}
// what the views step will keep, over the picture (11-04 user: a box does not say): tinted = removed; none for a job read before it
function maskOver(j,img,f){const o=new Image();o.className='maskov';o.onerror=()=>o.remove();o.src=`/api/job/${j.id}/file/${f}`;
 o.style.width=img.clientWidth+'px';o.style.height=img.clientHeight+'px';img.after(o)}
// one view's box on its picture (the sheet, or in multi-image mode the view's own picture): its role and on/off
function viewBox(j,v,s,k){const [x0,y0,x1,y1]=v.box,d=document.createElement('div');
  d.className='box'+(v.on?'':' off');Object.assign(d.style,{left:x0*k+'px',top:y0*k+'px',width:(x1-x0)*k+'px',height:(y1-y0)*k+'px'});
  d.innerHTML=`<div class="tag">#${v.index} <select>${ROLES.map(r=>`<option value="${r}" ${r===v.role?'selected':''}>${t('role.'+r)}</option>`).join('')}</select>
   <span class="tog ${v.on?'on':''}" title="${t('box.toggle')}"></span></div>`;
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
 if(j.side_nose!==undefined){if(!frontView())miss.push(t('role.front'));if(!sideView()&&views.length>1)miss.push(t('role.side'))}   // (one picture: the front alone, 10-29)
 if(miss.length){a.className='ask';a.innerHTML=t('ask.miss',{what:miss.join('·')})}
 if(askNose(j)){const sv=sideView(),fv=frontView();a.className='ask';
  a.insertAdjacentHTML('beforeend',`${miss.length?'<br>':''}${t('ask.side')}<div class="opts"></div>`);
  const o=a.querySelector('.opts');
  if(fv){const f=document.createElement('figure');f.append(crop(fv.box,false));f.insertAdjacentHTML('beforeend','<figcaption class="st">'+t('ask.front_ref')+'</figcaption>');o.append(f)}
  [[false,t('ask.as_drawn')],[true,t('ask.flipped')]].forEach(([m,t])=>{const b=document.createElement('button'),f=document.createElement('figure');
   f.append(crop(sv.box,m));f.insertAdjacentHTML('beforeend',`<figcaption>${t}</figcaption>`);b.append(f);
   b.onclick=()=>{$('#flip').checked=m;sure=true;ask(j)};o.append(b)})}
 else if(sure&&sideView()){if(!miss.length)a.className='ask done';
  a.insertAdjacentHTML('beforeend',`${miss.length?'<br>':''}<span class="st">${t('ask.side_set',{v:$('#flip').checked?t('ask.flipped'):t('ask.as_drawn')})}</span><a href="#" id="reask">${t('ask.again')}</a>`);
  $('#reask').onclick=e=>{e.preventDefault();sure=false;ask(j)}}
 // the plan view's turn (10-27 user: a bear's top photo taken upside down): asked only when the run found the 1:3
 // judgment unsure (j.top_ask, make_asset --ask-plan) — like the side's direction; a picture chosen is turned so and its
 // camera kept at the rig, 판정대로 leaves it to the judgment. The rig's top camera sees the front at the bottom
 const tv=views.find(v=>v.on&&v.role==='top');
 if(tv&&!j.imported&&j.top_ask){a.className='ask';a.insertAdjacentHTML('beforeend',`<div class="toprot">${t('ask.top',{m:(j.ask_info||{}).margin??''})}<div class="opts"></div></div>`);
  const o=a.querySelector('.toprot .opts');
  [['auto',t('ask.auto')],[0,t('ask.asis')],[90,t('ask.left90')],[180,'180°'],[270,t('ask.right90')]].forEach(([k,t])=>{const b=document.createElement('button'),f=document.createElement('figure');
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
  quality:q,seed:$('#seedfix').checked?$('#seed').value:($('#seed').value=String(Math.floor(Math.random()*2**31))),outdir:od.value.trim(),switches:sw,mat_rough:($('#matRough')||{}).value||'',mat_metal:($('#matMetal')||{}).value||'',seed_pick:($('#seedPick')||{}).value||'',lods:($('#lods')||{}).value||'',lod_protect:($('#lodProtect')||{}).value||'',pmp_err:($('#pmpErr')||{}).value||''};
 const r=await fetch('/api/job/'+j.id+'/start',{method:'POST',body:JSON.stringify(body)});const o=await r.json();
 $('#msg').textContent=r.ok?t('go.shape_queued'):errText(o.error,o.args);refresh();};
$('#tex').onclick=async()=>{const j=J.find(x=>x.id===sel);if(!j)return;
 const r=await fetch('/api/job/'+j.id+'/texture',{method:'POST',body:JSON.stringify({mat_rough:($('#matRough')||{}).value||'',mat_metal:($('#matMetal')||{}).value||'',lods:($('#lods')||{}).value||'',lod_protect:($('#lodProtect')||{}).value||''})});const o=await r.json();
 $('#msg').textContent=r.ok?t('go.tex_queued'):errText(o.error,o.args);refresh();};
// the compute GPU (10-20 user): this machine's NVIDIA cards; the jobs made from now on run on the one chosen
function drawGpu(gs,cur){let b=$('#gpusel');if(!b){b=document.createElement('div');b.id='gpusel';b.style.marginBottom='10px';$('#p_settings').prepend(b);}
 const key=gs.map(g=>g.uuid).join()+'|'+cur+'|'+LANG;if(b.dataset.key===key)return;b.dataset.key=key;
 b.innerHTML=`<h3>${t('gpu.title')}</h3>`+(gs.length?`<select id="gpuSel" style="width:100%">${gs.map(g=>`<option value="${g.uuid}" ${g.uuid===cur?'selected':''}>${g.index}: ${g.name} (${(g.mem/1024).toFixed(0)} GB)</option>`).join('')}</select>
 <div class="st" style="margin-top:4px">${t('gpu.note')}</div>`:'<div class="st">'+t('gpu.none')+'</div>');
 const sel=$('#gpuSel');if(sel)sel.onchange=async e=>{await fetch('/api/gpu',{method:'POST',body:JSON.stringify({uuid:e.target.value})});b.dataset.key='';refresh();};}
let swDefaults=null;
// (11-25 user) the settings shown are the selected job's own once it has been started (its record: quality, seed,
// switches, save folder, materials, LODs) — what it runs or ran with; a job not started yet, and no job, show the
// last ones entered (the browser's). What is shown is what a start sends: a change made here is the job's next run.
function lastEntered(){const g=k=>{try{return localStorage.getItem(k)}catch(e){return null}};let s={};try{s=JSON.parse(g('switches')||'{}')}catch(e){}
 return {quality:g('quality')||'low',seed:g('seed')||'',switches:s,outdir:g('outdir')||'',mat_rough:g('mat_rough')||'',mat_metal:g('mat_metal')||'',lods_set:g('lods')||'',lod_protect:g('lod_protect')||'',pmp_err:g('pmp_err')||''}}
function showSettings(j){const m=lastEntered(),own=!!(j&&j.quality&&j.switches),v=own?j:m;
 q=v.quality==='high'?'high':'low';$$('#qseg button').forEach(x=>x.classList.toggle('sel',x.dataset.q===q));
 $('#seed').value=v.seed??'';
 od.value=(j&&j.outdir)||(own?'':m.outdir);
 sw={...(swDefaults||{}),...m.switches,...(own?v.switches:{})};$$('#p_settings input[data-sw]').forEach(e=>{e.checked=!!sw[e.dataset.sw]});
 const set=(id,x)=>{const e=$('#'+id);if(e)e.value=x??''};set('matRough',v.mat_rough);set('matMetal',v.mat_metal);set('lods',v.lods_set);set('lodProtect',v.lod_protect);set('pmpErr',v.pmp_err);}
function drawSettings(d){swDefaults=d;const p=$('#p_settings');p.innerHTML='<h3>'+t('set.title')+'</h3>';
 SW.forEach(k=>{if(!(k in sw))sw[k]=d[k];const l=document.createElement('label');l.className='sw';
  l.innerHTML=`<input type="checkbox" data-sw="${k}" ${sw[k]?'checked':''}><span>${t('sw.'+k)}<small>${t('sw.'+k+'_sub')}</small></span>`;
  l.querySelector('input').onchange=e=>{sw[k]=e.target.checked;try{localStorage.setItem('switches',JSON.stringify(sw))}catch(x){}};p.appendChild(l)});
 const mr=document.createElement('label');mr.className='sw';let mv='';try{mv=localStorage.getItem('mat_rough')||''}catch(x){}
 mr.innerHTML=`<input id="matRough" type="number" min="0" max="1" step="0.05" value="${mv}" style="width:70px"><span>${t('set.rough')}<small>${t('set.rough_sub')}</small></span>`;
 mr.querySelector('input').onchange=e=>{try{localStorage.setItem('mat_rough',e.target.value)}catch(x){}};p.appendChild(mr);
 const mm=document.createElement('label');mm.className='sw';let mmv='';try{mmv=localStorage.getItem('mat_metal')||''}catch(x){}
 mm.innerHTML=`<input id="matMetal" type="number" min="0" max="1" step="0.05" value="${mmv}" style="width:70px"><span>${t('set.metal')}<small>${t('set.metal_sub')}</small></span>`;
 mm.querySelector('input').onchange=e=>{try{localStorage.setItem('mat_metal',e.target.value)}catch(x){}};p.appendChild(mm);
 const ld=document.createElement('label');ld.className='sw';let ldv='';try{ldv=localStorage.getItem('lods')||''}catch(x){}
 ld.innerHTML=`<input id="lods" type="text" value="${ldv}" placeholder="full,35%" style="width:150px"><span>${t('set.lods')}<small>${t('set.lods_sub')}</small></span>`;
 ld.querySelector('input').onchange=e=>{try{localStorage.setItem('lods',e.target.value)}catch(x){}};p.appendChild(ld);
 const lp=document.createElement('label');lp.className='sw';let lpv='';try{lpv=localStorage.getItem('lod_protect')||''}catch(x){}
 lp.innerHTML=`<input id="lodProtect" type="number" min="0" max="1" step="0.1" value="${lpv}" placeholder="1" style="width:70px"><span>${t('set.protect')}<small>${t('set.protect_sub')}</small></span>`;
 lp.querySelector('input').onchange=e=>{try{localStorage.setItem('lod_protect',e.target.value)}catch(x){}};p.appendChild(lp);
 const pe=document.createElement('label');pe.className='sw';let pev='';try{pev=localStorage.getItem('pmp_err')||''}catch(x){}
 pe.innerHTML=`<input id="pmpErr" type="number" min="0.02" max="1" step="0.05" value="${pev}" placeholder="0.1" style="width:70px"><span>${t('set.pmperr')}<small>${t('set.pmperr_sub')}</small></span>`;
 pe.querySelector('input').onchange=e=>{try{localStorage.setItem('pmp_err',e.target.value)}catch(x){}};p.appendChild(pe);
 const b=document.createElement('button');b.textContent=t('set.reset');b.style.marginTop='8px';b.onclick=()=>{sw={...d};try{localStorage.removeItem('switches')}catch(x){};drawSettings(d)};p.appendChild(b);}
function drawJobs(){$('#p_jobs').innerHTML=J.map(j=>{const pct=j.status==='done'?100:Math.round(100*j.done/j.total);
 return `<div class="card ${j.id===sel?'sel':''} ${topWait(j)?'need':''}" onclick="pick('${j.id}')"><b translate="no">${esc(j.label||j.name)}</b> <span class="st ${j.status}">${stLabel(j)}</span>
 ${j.status==='running'?`<div class="st">${t('job.progress',{step:stepName(j.step),done:j.done,total:j.total})}${j.eta!=null?t('job.eta',{t:mmss(j.eta)}):''}</div><div class="bar"><i style="width:${pct}%"></i></div>${j.stalled!=null?`<div class="st failed">${t('job.stalled',{t:mmss(j.stalled)})}</div>`:''}`:''}
 ${j.status==='done'?`<div class="st">${j.seconds} s · ${vramTxt(j)} ${j.copied_to?t('job.saved')+NT(j.copied_to):''}</div>`:''}
 ${j.outdir&&!(j.status==='done'&&j.copied_to)?`<div class="st">${t('job.saveto')}${NT(j.outdir)}</div>`:''}
 ${j.error?`<div class="st failed">${esc(errText(j.error,j.error_args).slice(-160))}</div>`:''}
 <div class="row" style="margin-top:6px">${['queued','running','check'].includes(j.status)?`<button onclick="event.stopPropagation();act('${j.id}','cancel')">${t('job.cancel')}</button>`:''}
 ${['failed','cancelled'].includes(j.status)?`<button onclick="event.stopPropagation();act('${j.id}','resume')">${j.step?t('job.resume_from',{step:stepName(j.step)}):t('job.resume')}</button>`:''}
 ${j.shape_ok&&!['queued','running'].includes(j.status)?`<button onclick="event.stopPropagation();act('${j.id}','analyze')">${j.ana_ok?t('job.analyze_again'):t('job.analyze')}</button>`:''}
 ${j.status!=='running'?`<button onclick="event.stopPropagation();act('${j.id}','delete')">${t('job.remove')}</button>`:''}</div></div>`}).join('')||'<div class="st">'+t('job.none')+'</div>';}
async function act(id,a){if(a==='delete'&&!confirm(t('job.remove_confirm')))return;await fetch('/api/job/'+id+'/'+a,{method:'POST'});refresh();}
// (10-20 user: the viewer reset every 4 s — the refresh compared a key without ':g'; one key for both now)
const shownKey=j=>j.id+(j.tex_ok?':tex':':shape')+(j.shape_glb?':g':'');
// (11-03 user: no result, no analysis — a local `t` (the time) hid the text function t() since the page's two languages)
function result(j){const now=Date.now();shown=shownKey(j);
 // two buttons above the viewer (10-20 user): the shape alone (shape.glb, grey) and the textured asset (lod0.glb)
 const src=f=>`/api/job/${j.id}/file/${f}?${now}`;
 const first=j.tex_ok&&!j.shape_glb?'lod0.glb':j.shape_glb&&(!j.tex_ok||resView==='shape')?'shape.glb':'lod0.glb';
 const vb=(f,label,ok)=>`<button id="vb_${f[0]}" class="${f===first?'pri':''}" ${ok?'':'disabled title="'+t('res.not_yet')+'"'} onclick="resView='${f==='shape.glb'?'shape':'tex'}';$('#mv').src='${src(f)}';$('#vb_s')&&$('#vb_s').classList.toggle('pri',${f==='shape.glb'});$('#vb_l')&&$('#vb_l').classList.toggle('pri',${f!=='shape.glb'})">${label}</button>`;
 const top=(j.shape_glb||j.tex_ok)?`<div class="row" style="margin-bottom:6px">${vb('shape.glb',t('res.shape_only'),j.shape_glb)}${vb('lod0.glb',t('res.texture'),j.tex_ok)}</div>
 <model-viewer id="mv" src="${src(first)}" camera-controls shadow-intensity="0.6" exposure="1.0"></model-viewer>`:'';
 const dl=[['shape.glb',j.shape_glb]].concat((j.tex_ok?(j.lods||[]):[]).map(f=>[f,true])).filter(x=>x[1]).map(x=>`<a href="/api/job/${j.id}/file/${x[0]}" download><button>${x[0]}</button></a>`).join('');
 const msg=!j.tex_ok?`<div class="st" style="margin:8px 0">${t('res.shape_only_msg')}</div>`:'';
 $('#res').innerHTML=top+msg+`<div class="row" style="margin:8px 0">${dl}<a href="/api/job/${j.id}/file/summary.png" target="_blank"><button>${t('res.review')}</button></a><span class="st">${j.seconds} s · ${vramTxt(j)}</span></div>
 <img src="/api/job/${j.id}/file/summary.png?${now}" style="max-width:100%">`;}
let resView='tex';
// (11-01 user) the run's own VRAM apart from the card's whole use (the desktop, a browser, a game in it)
function vramTxt(j){return t('vram',{own:j.vram_own,all:j.vram})}
let anaShown='',anaView='volume';
// (11-01 user) the use-case check: asset_check.json — per use a verdict and its items (요구 스펙.txt), then the glbs' A–D
let chkShown='';
const ST={pass:'#3a3',warn:'#c90',fail:'#d33',info:'#888',manual:'#68c'};
// asset_check.json's need and note: codes and keys since 11-03 (Korean text in older files, shown as it is)
const tk=(p,x)=>x&&has(p+x)?t(p+x):(x||'');
function fmtv(v){if(v==null)return '-';if(Array.isArray(v))return v.map(fmtv).join(' / ');if(typeof v==='object')return Object.entries(v).map(([k,x])=>k+' '+fmtv(x)).join(', ');if(typeof v==='number')return Math.abs(v)>=1000?v.toLocaleString():String(+v.toFixed(4));return String(v)}
async function checkView(j){const box=$('#chk');
 if(!j){box.innerHTML='<div class="st">'+t('chk.pick')+'</div>';chkShown='';return;}
 if(!j.chk_ok){box.innerHTML='<div class="st">'+(['queued','running'].includes(j.status)?t('chk.pending'):t('chk.missing'))+'</div>';chkShown='';return;}
 const key=j.id+':'+(j.ended||'')+':'+LANG;if(chkShown===key)return;chkShown=key;
 const r=await (await fetch('/api/job/'+j.id+'/file/asset_check.json?'+Date.now())).json();
 const badge=s=>`<span style="color:${ST[s]||''};font-weight:600">${tk('badge.',s)}</span>`;
 let h=`<div class="st">${tk('chk.',r.note)}</div>`;
 for(const [k,v] of Object.entries(r.verdicts||{})){
  h+=`<h3 style="margin:10px 0 2px">${tk('use.',k)} — ${badge(v.verdict)} <span class="st">(${v.file})</span></h3><table class="ana"><tr><th>${t('th.item')}</th><th>${t('th.value')}</th><th>${t('th.verdict')}</th><th>${t('th.need')}</th><th>${t('th.notes')}</th></tr>`+
   v.items.map(x=>`<tr><td>${x.item}</td><td>${fmtv(x.value)}</td><td>${badge(x.status)}</td><td>${tk('need.',x.need)}</td><td>${tk('chk.',x.note)}</td></tr>`).join('')+'</table>';}
 const sec={A:t('sec.A'),B:t('sec.B'),C:t('sec.C'),D:t('sec.D')};
 h+='<h3 style="margin:12px 0 2px">'+t('chk.per_file')+'</h3>';
 for(const [f,x] of Object.entries(r.files||{})){
  const rows=[];for(const s of ['A','B','C','D'])for(const [k,v] of Object.entries(x[s]||{})){if(k==='primitives'){(v||[]).forEach((p,i)=>Object.entries(p).forEach(([kk,vv])=>rows.push([sec[s],'UV '+(i+1)+': '+kk,fmtv(vv)])));continue;}rows.push([sec[s],k,fmtv(v)]);}
  h+=`<details><summary>${f}</summary><table class="ana"><tr><th>${t('th.group')}</th><th>${t('th.item')}</th><th>${t('th.value')}</th></tr>${rows.map(r_=>`<tr><td>${r_[0]}</td><td>${r_[1]}</td><td>${r_[2]}</td></tr>`).join('')}</table></details>`;}
 h+=`<div class="row" style="margin:8px 0"><a href="/api/job/${j.id}/file/asset_check.json" download><button>asset_check.json</button></a></div>`;
 box.innerHTML=h;}
const f3=a=>a?a.map(x=>(+x).toFixed(3)).join(' × '):'-',fx=(x,d=3)=>x==null?'-':(+x).toFixed(d),sci=x=>x==null?'-':(+x).toPrecision(3);
// the shape analysis tab (10-20 user): one row of buttons above the viewer — each item its own 3D view and only its
// own numbers below
const ANA=['volume','mass','com','boundary','difference','parts','convex','thickness','seen'].map(k=>[k,'ana.'+k,k+'.glb']);
async function analysis(j){const box=$('#ana');
 if(!j||!j.shape_ok){box.innerHTML='<div class="st">'+t('ana.pick')+'</div>';anaShown='';return;}
 if(!j.ana_ok){box.innerHTML='<div class="st">'+(['queued','running'].includes(j.status)?t('ana.pending'):t('ana.missing'))+'</div>';anaShown='';return;}
 const key=j.id+':'+anaView+':'+LANG;if(anaShown===key)return;anaShown=key;
 const a=await (await fetch('/api/job/'+j.id+'/analysis/analysis.json?'+Date.now())).json();const now=Date.now();
 if(!a.mass||!a.boundary||!a.files){box.innerHTML='<div class="st">'+t('ana.old')+'</div>';return;}
 if(!ANA.find(x=>x[0]===anaView))anaView='volume';
 const it=ANA.find(x=>x[0]===anaView);
 const mm=x=>x==null?'-':(1000*x).toFixed(1)+' mm',pct=x=>(100*x).toFixed(1)+'%';
 const w=a.whole,M=a.mass,B=a.boundary,tp=a.topology,se=a.seen,ve=M.voxel_vs_exact,P=a.parts;
 const how=M.method.startsWith('exact, after')?t('how.exact_filled'):M.method.startsWith('exact')?t('how.exact'):t('how.voxel',{c:mm(w.voxel_m)});
 const tv=P.reduce((s,p)=>s+p.volume_m3,0)||1,tm=P.reduce((s,p)=>s+p.mass_kg,0)||1;
 const tbl=(head,rows)=>`<table class="ana"><tr>${head.map(h=>`<th>${h}</th>`).join('')}</tr>${rows.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join('')}</tr>`).join('')}</table>`;
 const note=x=>`<div class="st" style="margin:6px 0">${x}</div>`;
 const D={
  volume:()=>note(t('a.note_volume'))+tbl([t('a.whole'),t('a.value')],[[t('a.method'),how],[t('a.volume'),sci(w.volume_m3)+' m³'],[t('a.size'),f3(w.box_size)+' m']].concat(ve?[[t('a.vox_vs_exact'),t('a.vox_vs_exact_v',{v:(100*ve.volume_share).toFixed(2),c:mm(ve.centre_of_mass_shift_m)})]]:[[t('a.info'),t('a.not_closed',{o:tp.open_edges,n:tp.non_manifold_edges,s:tp.self_intersecting_faces,c:mm(w.voxel_m)})]]))
   +tbl([t('a.part'),t('a.volume_m3'),t('a.share')],P.map(p=>[p.part,sci(p.volume_m3),pct(p.volume_m3/tv)]))+note(t('a.part_approx')),
  mass:()=>note(t('a.note_mass',{d:a.density_kg_m3}))+tbl([t('a.whole'),t('a.value')],[[t('a.mass'),sci(w.mass_kg)+' kg'],[t('a.method'),how]])
   +tbl([t('a.part'),t('a.mass_kg'),t('a.share')],P.map(p=>[p.part,sci(p.mass_kg),pct(p.mass_kg/tm)]))+note(t('a.part_approx')),
  com:()=>note(t('a.note_com'))+tbl([t('a.whole'),t('a.value')],[[t('a.com'),f3(w.centre_of_mass)],
   [t('a.inertia'),w.inertia_kg_m2?[0,1,2].map(i=>sci(w.inertia_kg_m2[i][i])).join(' / '):'-'],[t('a.method'),how]])
   +tbl([t('a.part'),t('a.com'),t('a.inertia_p')],P.map(p=>[p.part,f3(p.centre_of_mass),p.inertia_kg_m2?[0,1,2].map(i=>sci(p.inertia_kg_m2[i][i])).join(' / '):'-']))+note(t('a.part_approx')),
  boundary:()=>note(t('a.note_boundary',{n:B.pieces}))
   +tbl([t('a.item'),t('a.value')],[[t('a.mesh_out'),pct(B.mesh_outside_share)+' ('+t('a.top5',{v:mm(B.mesh_sticks_out_m.p95)})+', '+t('a.max',{v:mm(B.mesh_sticks_out_m.max)})+')'],
    [t('a.bound_out'),t('a.top5',{v:mm(B.boundary_beyond_mesh_m.p95)})+', '+t('a.max',{v:mm(B.boundary_beyond_mesh_m.max)})],
    [t('a.bound_face'),t('a.mean',{v:mm(B.boundary_surface_off_mesh_m.mean)})+', '+t('a.top5',{v:mm(B.boundary_surface_off_mesh_m.p95)})+', '+t('a.max',{v:mm(B.boundary_surface_off_mesh_m.max)})+' '+t('a.filled')]])
   +tbl([t('a.wall'),t('a.visible')],['+X','-X','+Y','-Y','+Z','-Z'].map(k=>{const v=B.walls_m[k];return [k,mm(Math.abs(v))+' '+(v>0?t('a.sinks'):t('a.floats'))];})),
  difference:()=>note(t('a.note_diff',{r:mm(B.difference_range_m)}))
   +tbl([t('a.item'),t('a.value')],[[t('a.mesh_out_area'),pct(B.mesh_outside_share)],[t('a.how_far_out'),t('a.top5',{v:mm(B.mesh_sticks_out_m.p95)})+', '+t('a.max',{v:mm(B.mesh_sticks_out_m.max)})],[t('a.bound_how_far'),t('a.top5',{v:mm(B.boundary_beyond_mesh_m.p95)})+', '+t('a.max',{v:mm(B.boundary_beyond_mesh_m.max)})]]),
  parts:()=>note(t('a.note_parts',{f:a.parts_from}))+tbl([t('a.part'),t('a.size_m'),t('a.area'),t('a.seen_share')],P.map(p=>[p.part,f3(p.box_size),sci(p.surface_area_m2),pct(p.seen_share)]))
   +note(t('a.contacts',{c:a.contacts.slice(0,12).map(c=>c.parts.join('–')+' '+sci(c.area_m2)+' m²').join(' · ')||t('a.none')}))
   +note(t('a.mesh_state',{o:tp.open_edges,n:tp.non_manifold_edges,s:tp.self_intersecting_faces,y:pct(a.symmetry.share_within_1_voxel)})),
  convex:()=>note(t('a.note_convex'))+tbl([t('a.item'),t('a.value')],[[t('a.pieces'),B.pieces],[t('a.vertices'),B.hull_vertices],[t('a.input'),B.method],[t('a.time'),B.seconds+' s']]),
  thickness:()=>note(t('a.note_thick',{r:a.thickness_range_m?mm(a.thickness_range_m[0])+' ~ '+mm(a.thickness_range_m[1]):'-'}))
   +tbl([t('a.part'),t('a.min'),t('a.p5'),t('a.median')],P.map(p=>[p.part].concat(p.thickness_m?[mm(p.thickness_m.min),mm(p.thickness_m.p5),mm(p.thickness_m.median)]:['-','-','-']))),
  seen:()=>note(t('a.note_seen'))+tbl([t('a.item'),t('a.value')],[[t('a.area_seen'),pct(se.area_share_seen)],[t('a.area_guessed'),pct(se.area_share_guessed)]].concat(Object.entries(se.views).map(([k,v])=>[k,t('a.faces',{n:v})])))
 };
 box.innerHTML=`<div class="row" style="margin-bottom:6px;flex-wrap:wrap">${ANA.map(v=>`<button class="${v[0]===anaView?'pri':''}" onclick="anaView='${v[0]}';anaShown='';analysis(J.find(x=>x.id==='${j.id}'))">${t(v[1])}</button>`).join('')}</div>
 <model-viewer src="/api/job/${j.id}/analysis/${it[2]}?${now}" camera-controls exposure="1.0"></model-viewer>
 <div class="st" style="margin:6px 0">${t('a.units',{s:a.seconds})}</div>${D[anaView]()}
 <div class="row" style="margin:8px 0"><a href="/api/job/${j.id}/analysis/${it[2]}" download><button>${it[2]}</button></a><a href="/api/job/${j.id}/analysis/analysis.json" download><button>analysis.json</button></a></div>`;}
async function log(){if(!sel)return;const r=await fetch('/api/job/'+sel+'/log');$('#log').textContent=await r.text();}
async function refresh(){const r=await fetch('/api/jobs');const d=await r.json();J=d.jobs;if(!od.value&&d.outdir)od.value=d.outdir;
 if(!$('#p_settings').children.length){drawSettings(d.switches);showSettings(J.find(x=>x.id===sel)||null);}drawGpu(d.gpus||[],d.gpu);drawJobs();
 // (10-28 user: the plan view's question came up only on a click of the job card — half an hour taken for a run) the
 // selected job's question drawn as it arrives, as that click would, on the view tab; the tab's title marks any waiting
 const now=new Set(J.filter(topWait).map(x=>x.id));document.title=(now.size?t('app.need'):'')+t('app.title');
 if(sel&&now.has(sel)&&!waitTop.has(sel)){pick(sel);show('ctabs','views')}waitTop=now;const j=J.find(x=>x.id===sel);
 if(j){buttons(j);if(j.shape_ok&&!['queued','running'].includes(j.status)&&shown!==shownKey(j))result(j);
  if($('#p_analysis').classList.contains('sel'))analysis(j);
  if($('#p_check').classList.contains('sel'))checkView(j);}
 if($('#p_log').classList.contains('sel'))log();}
function mmss(s){const m=Math.floor(s/60);return m?t('time.ms',{m,s:s%60}):t('time.s',{s});}
const g1=x=>x.toFixed(1),pc=(a,b)=>Math.round(100*a/b);
async function hw(){try{const h=await (await fetch('/api/hw')).json();
 $('#hw').textContent=`CPU ${Math.round(h.cpu)}%`+(h.gpu!=null?` · GPU ${Math.round(h.gpu)}% ${Math.round(h.temp)}°C · VRAM ${g1(h.vram)} GB (${pc(h.vram,h.vram_total)}%)`:'')+` · RAM ${g1(h.ram)} GB (${pc(h.ram,h.ram_total)}%)`;}catch(e){}}
function setLang(l){LANG=I18N[l]?l:'en';try{localStorage.setItem('lang',LANG)}catch(e){}applyLang();drawMode();
 $('#p_settings').innerHTML='';shown='';anaShown='';chkShown='';const j=J.find(x=>x.id===sel);
 if(j&&!j.imported&&$('#p_views').classList.contains('sel'))drawViews(j);refresh();}
$('#lang').onchange=e=>setLang(e.target.value);applyLang();drawMode();
refresh();setInterval(refresh,4000);hw();setInterval(hw,2500);
</script></body></html>'''


def stop_jobs():
    """(11-25 user) The running jobs' process groups ended with the page server: each job runs in a group of its own
    (start_new_session, so that its cancel ends all of it), which the signal ending the page never reaches — a job
    left running went on using the GPU beside the next page's jobs, unseen."""
    for p in list(RUNNING.values()):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def group_alive(g):
    """Whether a process of group g is one of this project's (its command line names image_to_3d) — a group id
    reused by another program is left alone."""
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            s = open(f'/proc/{d}/stat').read()
            if int(s[s.rfind(')') + 2:].split()[2]) != g:
                continue
            if b'image_to_3d' in open(f'/proc/{d}/cmdline', 'rb').read():
                return True
        except (OSError, ValueError, IndexError):
            continue
    return False


def stop_left_runs():
    """(11-25 user) The groups a page server that stopped without ending them left (killed, WSL stopped, a crash):
    each job folder's run.pgid, its group ended when its processes are still there."""
    if not os.path.isdir(JOBS):
        return
    for d in os.listdir(JOBS):
        f = os.path.join(JOBS, d, PGID_FILE)
        if not os.path.isfile(f):
            continue
        try:
            g = int(open(f).read().strip())
        except (OSError, ValueError):
            g = 0
        if g > 1 and group_alive(g):
            try:
                os.killpg(g, signal.SIGKILL)
                print(f'[webui] {d}: its run left by the page server before ended (process group {g})', flush=True)
            except (ProcessLookupError, PermissionError):
                pass
        try:
            os.remove(f)
        except OSError:
            pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    stop_left_runs()
    atexit.register(stop_jobs)
    for sig_ in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        # (TERM and HUP by default end the process without atexit; INT is ignored in a page started in the background)
        # → SystemExit in the main thread: atexit's stop_jobs runs
        signal.signal(sig_, lambda s, _f: sys.exit(128 + s))
    with LOCK:
        st = load()
        for j in st['jobs'].values():      # a job left 'running' by a stopped page server is not running any more
            if j['status'] == 'running':
                j['status'] = 'failed'
                j['error'] = 'err.server_stopped'
        save(st)
    no_worker = False
    if not no_worker:
        threading.Thread(target=worker, daemon=True).start()
    for name in MODEL_SERVERS:                              # (loading while the page opens: the first upload is fast too)
        threading.Thread(target=model_server, args=(name,), daemon=True).start()
    # (12-02, before the release) this machine only by default: the page has no login and runs jobs, hands out their
    # files and writes to the save folder it is given. I3D_HOST=0.0.0.0 opens it to the network. (WSL2 forwards
    # Windows' localhost to it either way — tried: a server on 127.0.0.1 inside WSL answered Windows' curl)
    host = os.environ.get('I3D_HOST', '127.0.0.1')
    print(f'[webui] http://localhost:{port}' + (f' (listening on {host})' if host != '127.0.0.1' else ''), flush=True)
    ThreadingHTTPServer((host, port), H).serve_forever()


if __name__ == '__main__':
    main()
