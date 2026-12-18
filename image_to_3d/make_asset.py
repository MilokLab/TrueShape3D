"""One turnaround sheet → a 3D asset, start to end (run with runtime/envs/main/bin/python).

usage: python -m image_to_3d.make_asset <sheet.png> <out_dir> --length <m> [--mirror 1|0] [--rails 1|0] [--quality low|high]
                     [--boxes boxes.json] [--from <step>] [--until <step>] [--lods full,35%] [--lod2] [--lines 1|0]
                     [--top 1|0] [--seed n]
  Any object: a vessel, a person, a vehicle, a prop — the options below are what differs.
  --length   the object's real size in metres along its LONGEST side (a vessel's length, a person's height): sets the
             physical sizes (railing tubes, thresholds) through metres-per-unit
  --mirror   1 (default): the post-process's box mirror allowed where the drawings show symmetry and stage 6 has not
             decided it; 0 for anything lopsided
  --rails    0 (default) | 1: find and straighten railings (vessels with rails)
  --boxes    panel boxes by hand ({"front": [x0,y0,x1,y1], "side": [...], "side_flip": true, "top_rot": 180, ...}) where
             panels.py cannot read the sheet's layout; otherwise panels.py decides and its preview is kept to be checked.
             With "files": {"front": "front.jpg", "side": "side.png", ...} each box is on that view's own picture
             (one picture per view instead of a sheet — the web page's multi-image input; <sheet.png> is then the first)
  --lines    1 (default): thin lines (wires, rigging) rebuilt at their real width where the views agree (lines.py)
  --top      1 (default): a plan view on the sheet given to the generator too (its camera fitted)
  --fuse     hull (default, 3 views or more): the views' features fused per voxel by who sees it (generate_mv.py FUSE)
  --quality  low (default) | high — the generator's resolutions: low = Pixal3D's cascade (structure 32³ → shape 512 →
             shape 1536 where the token cap allows, else lower, --res); high = structure 64³ → shape 1024 → texture 1024
  --seed     the generation seed; given, the seed pick is off (default: the pick, SEED_PICK candidates, 5)
  --from / --until   restart at / stop after a step (STEPS)
  --max-views  5 (default) | 2: the front and the side only, even from a turnaround sheet (comparisons)

The flow (docs/OVERVIEW.md, docs/STEPS.md): evidence gathered, decided in one place —
  panels · views · cameras   the views on the sheet, cut out and framed; their cameras (drawn tilt, pitch, the 1:3
            quarter turns; a plan view's turn chosen in the web page is kept)
  witness · struct   depth witnesses (VGGT-1B-Commercial per view, MapAnything, DA3, MoGe-2 — depth only; their
            further ballots on transformed views) and the structure stage (the views' structures matched, recorded)
  generate  the seed picked, then the first pass (Pixal3D, the shape only; the ballot: per voxel each view's features by
            whether it saw the place — seen, hidden, unknown)
  integrate · regen   the integration layer (the one decision: cells added or removed, by the depth witnesses'
            ballots — evidence/ballot_roles.py); the second pass on that structure when it changed anything (same
            seed, voxel-keyed noise)
  parts · relations · repair   parts and relations of the kept shape; stage 5 detail (repairs, plates re-made,
            face-on cut on two views)
  solidify · rails · qem · shape · tubes · lines   one closed surface (dual contouring, the skins' hollows filled);
            railings (--rails); the mesh (post_mesh.py: cut once, even triangles, smoothed, repaired, remeshed
            adaptively); stage 6 check and alignment on that mesh (11-02 user); Blender's finish (merge, mirror, normals,
            railing tubes); thin lines at their real width
  sheet · analysis   summary.png and the shape analysis
  texture · bake · lod   Pixal3D's texture on the kept shape, baked to lod0.glb (the master, or --lods' first target);
                         LOD1 on at --lods' targets (default 35 %; --lod2 adds 8 %) by Blender, each checked (post_mesh --guard)

The WSL file cache is emptied before the heavy steps (cameras, solidify, qem) and at the end: Windows cannot take it
back from WSL, and a game running beside would stutter. Timings, memory peaks and the decisions in out_dir/make_asset.json.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time

from image_to_3d import gpu_smi, paths, step as M, step_env
from image_to_3d.output import glb_name
from image_to_3d.npz_io import fresh_dir, npz_ok, save_npz, set_done

HERE = os.path.dirname(os.path.abspath(__file__))
PY = paths.PY
GEO_PY = paths.GEO_PY       # VGGT / MapAnything (geo_cameras.py)
# the shape first (up to the review sheet), the texture last (user 10-18: two buttons in the web page — --until sheet,
# then --from texture). The texture reads stage 4's kept shape (raw.pt) and stages 5–6 read g2 / s1, s5: no step
# between needs the colour volume, so moving it changes no shape
# the evidence flow (10-26, docs/OVERVIEW.md): generate → integrate → regen, the integration the one decision
# (11-16 user: the step 'splat' — a TripoSplat 3DGS per view — taken out; the witnesses' ballots do its two jobs)
# (10-27: the stage 2–6 path before it — stage4 and its acceptance by score — taken out)
STEPS = ['panels', 'views', 'cameras', 'witness', 'struct', 'generate', 'project', 'integrate', 'regen', 'parts', 'relations',
         'repair', 'solidify', 'rails', 'qem', 'shape', 'tubes', 'lines', 'sheet', 'analysis', 'texture', 'bake', 'lod']
# (11-02 user) stage 6 after solidify and QEM: on the one closed single-layer surface (0.5–0.7 M faces), not the
# generator's 6.6 M double skin; stage 5 stays before solidify (its repairs need the generator's separate pieces)
# an imported glb's steps (--imported, 11-01): no sheet, no views — its shape closed and reduced, its own colours baked
IMPORT_STEPS = ['solidify', 'rails', 'qem', 'tubes', 'analysis', 'texture', 'bake', 'lod']
MONO_PY = paths.MONO_PY     # DA3 / MoGe-2 (geo_witness.py)


winpath = paths.blender_path     # (a file as the Blender process reads it: a Windows path under WSL)


def weight_files():
    """The weight files each step's models read (10-19 optimisation: read into the page cache a step or two ahead —
    the loads were disk-bound after the cache drops, MapAnything 39 s, SAM 3 27 s, VGGT 10–25 s, Pixal3D 13–20 s a run)."""
    import glob
    H = paths.hf_hub_cache()
    # (11-02) the model's fp16 copy when set-up made one (paths.model), else its file in the Hugging Face cache
    hf = lambda m, f: ([os.path.join(paths.native_dir(m.replace('--', '/', 1)), f)]
                       if os.path.exists(os.path.join(paths.native_dir(m.replace('--', '/', 1)), f))
                       else sorted(glob.glob(f'{H}/models--{m}/snapshots/*/{f}'))[:1])
    nat = lambda *n: [f'{paths.P3D_WEIGHTS}/ckpts_native/{x}.safetensors' for x in n]
    dino = glob.glob(f'{paths.DINO}/*.safetensors')
    shape = nat('slat_flow_img2shape_dit_1_3B_512_bf16_mv', 'slat_flow_img2shape_dit_1_3B_1024_bf16_mv', 'shape_dec_next_dc_f16c32_fp16')
    return {
        'witness': hf('facebook--VGGT-1B-Commercial', 'model.safetensors') + hf('facebook--map-anything-apache', 'model.safetensors')
        + hf('depth-anything--DA3-BASE', 'model.safetensors')
        + hf('Ruicheng--moge-2-vitl-normal', 'model.pt'),
        'generate': nat('ss_flow_img_dit_1_3B_64_bf16_mv') + [f'{paths.P3D_WEIGHTS}/ckpts/ss_dec_conv3d_16l8_fp16.safetensors'] + shape + dino,
        'parts': hf('facebook--sam3', 'model.safetensors'),
        'texture': nat('slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv', 'tex_dec_next_dc_f16c32_fp16', 'shape_dec_next_dc_f16c32_fp16') + dino
        + [f'{paths.P3D_WEIGHTS}/ckpts/shape_enc_next_dc_f16c32_fp16.safetensors'],
    }


def gpu_gb():
    """The memory of the GPU this job runs on, GB: GPU_GB (the web page sets it for the card chosen), else the visible
    card's total by nvidia-smi; 0 when it cannot say."""
    if os.environ.get('GPU_GB'):
        return float(os.environ['GPU_GB'])
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits',
                              '-i', gpu_smi.visible_gpu()], capture_output=True, text=True, timeout=20).stdout
        return float(out.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0.0


def hw_parallel_witnesses():
    """(11-18) The depth witnesses' two processes at once: the card WITNESS_PARALLEL_GB (16) or more, RAM 32 GB or more."""
    import psutil
    return (gpu_gb() >= float(os.environ.get('WITNESS_PARALLEL_GB', '16'))
            and psutil.virtual_memory().total >= 32 * 2 ** 30 * 0.97)


_PREFETCHED = set()
PREFETCH_AT = {'cameras': 'witness', 'qem': 'texture'}     # step running → the step whose weights are read meanwhile
PREFETCH_WAIT = {}     # step running → the log line its read-ahead waits for (none now)


def prefetch(files, wait=None):
    """Read the files into the page cache in the background (a sequential read, 16 MB at a time) — each only while the
    memory available exceeds its size by 4 GB, so a 16 GB machine does not push out what is in use. PREFETCH=0: off.
    wait = (log, line): start once the line appears in the log once more than now (at most 10 minutes)."""
    if os.environ.get('PREFETCH', '1') != '1':
        return
    todo = [f for f in files if f not in _PREFETCHED and os.path.exists(f)]
    _PREFETCHED.update(todo)

    def seen():
        try:
            with open(wait[0], encoding='utf-8', errors='ignore') as fh:
                return fh.read().count(wait[1])
        except OSError:
            return 0

    n0 = seen() if wait else 0

    def read():
        import psutil
        t0 = time.time()
        while wait and seen() <= n0 and time.time() - t0 < 600:
            time.sleep(2)
        for f in todo:
            try:
                if psutil.virtual_memory().available < os.path.getsize(f) + (4 << 30):
                    continue
                with open(f, 'rb', buffering=0) as fh:
                    while fh.read(16 << 20):
                        pass
            except OSError:
                pass
    import threading
    threading.Thread(target=read, daemon=True).start()


_SERVER = {}


def start_server(log):
    """The step server for this environment's steps (serve.py: the libraries imported once, a fork per step; 10-19
    optimisation). STEP_SERVER=0: every step its own interpreter, as before."""
    if os.environ.get('STEP_SERVER', '1') != '1' or _SERVER:
        return
    import atexit
    import tempfile
    sock = os.path.join(tempfile.gettempdir(), f'i23d_serve_{os.getpid()}.sock')
    e = paths.ld_path(step_env(dict(os.environ)))
    with open(log, 'a') as f:
        p = subprocess.Popen([PY, '-m', 'image_to_3d.serve', sock], stdout=f, stderr=subprocess.STDOUT, env=e)
    for _ in range(600):
        if os.path.exists(sock) or p.poll() is not None:
            break
        time.sleep(0.1)
    if not os.path.exists(sock):
        return
    _SERVER.update(sock=sock, proc=p)

    def stop():
        try:
            server_send({'quit': True})
        except OSError:
            pass
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
    atexit.register(stop)


_MODEL_SRV = {}
SAM3_SERVER_GB = float(os.environ.get('SAM3_SERVER_GB', '20'))


def start_sam3_server(log):
    """(11-28 optimisation) SAM 3 read onto the CPU by a model server of its own while the generator's steps keep the
    GPU busy (serve.py --models sam3): the part step, forked from it, finds it there — no import, no reading the weights
    (the part step's model load: 21 s a run). Only with SAM3_SERVER_GB (20) GB of RAM or more: it holds ~2.5 GB until
    the part step is done (on a 16 GB machine the generator's steps take 6–8 GB). SAM3_SERVER_GB=0 and STEP_SERVER=0: off."""
    import psutil
    if _MODEL_SRV or os.environ.get('STEP_SERVER', '1') != '1' or SAM3_SERVER_GB <= 0 \
            or psutil.virtual_memory().total < SAM3_SERVER_GB * 2 ** 30 * 0.97:
        return
    import atexit
    import tempfile
    sock = os.path.join(tempfile.gettempdir(), f'i23d_sam3_{os.getpid()}.sock')
    e = paths.ld_path(step_env(dict(os.environ)))
    with open(log, 'a') as f:
        f.write('\n[make_asset] SAM 3 read onto the CPU beside the generator (a model server)\n')
        p = subprocess.Popen(['nice', '-n', '10', PY, '-m', 'image_to_3d.serve', sock, '--models', 'sam3'],
                             stdout=f, stderr=subprocess.STDOUT, env=e)
    _MODEL_SRV.update(sock=sock, proc=p)
    atexit.register(stop_sam3_server)


def stop_sam3_server():
    """The SAM 3 server ended (after the part step, and at exit): its RAM back."""
    if not _MODEL_SRV:
        return
    p = _MODEL_SRV.pop('proc')
    sock = _MODEL_SRV.pop('sock')
    if p.poll() is None:
        try:
            import socket
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
                c.settimeout(5)
                c.connect(sock)
                c.sendall(b'{"quit": true}\n')
                c.recv(64)
        except OSError:
            pass
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()


def sam3_socket(wait=120.0):
    """The SAM 3 server's socket once it is ready (waiting up to `wait` s for it to finish reading), else None."""
    if not _MODEL_SRV:
        return None
    t = time.time()
    while not os.path.exists(_MODEL_SRV['sock']) and _MODEL_SRV['proc'].poll() is None and time.time() - t < wait:
        time.sleep(0.2)
    return _MODEL_SRV['sock'] if os.path.exists(_MODEL_SRV['sock']) and _MODEL_SRV['proc'].poll() is None else None


def server_send(req):
    import socket
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
        c.connect(_SERVER['sock'])
        c.sendall((json.dumps(req) + '\n').encode())
        buf = b''
        while not buf.endswith(b'\n'):
            part = c.recv(4096)
            if not part:
                break
            buf += part
    return json.loads(buf or b'{"code": 1}')


def run(cmd, log, env=None, nice=True, via=None):
    """via: a model server's socket (serve.py) to fork this step from instead of the step server (11-28: SAM 3)"""
    e = paths.ld_path(step_env(dict(os.environ, **(env or {}))))
    full = (['nice', '-n', '10'] if nice else []) + cmd
    e['RUN_T0'] = repr(time.time())
    t_ = time.time()
    is_mod = cmd[0] == PY and len(cmd) > 2 and cmd[1] == '-m'
    served = bool(_SERVER) and is_mod and _SERVER['proc'].poll() is None
    with open(log, 'a') as f:
        f.write('\n$ ' + ('(served, SAM 3 held) ' if via and is_mod else '(served) ' if served else '') + ' '.join(full) + '\n')
        f.flush()
        code = None
        if via and is_mod:
            from image_to_3d import serve
            code = serve.call(via, cmd[2], cmd[3:], e, log, cwd=os.getcwd(), nice=10 if nice else 0, timeout=3600)
        if code is not None:
            r = subprocess.CompletedProcess(full, code)
        elif served:
            # (the step's own process, forked from the step server: same environment, arguments and log)
            code = server_send(dict(module=cmd[2], args=[str(x) for x in cmd[3:]], env=e, cwd=os.getcwd(), log=log,
                                    nice=10 if nice else 0))['code']
            r = subprocess.CompletedProcess(full, code)
        else:
            r = subprocess.run(full, stdout=f, stderr=subprocess.STDOUT, env=e)
        # each process's wall time (measurements, 10-15): which module, how long, start-up included
        mod = next((c for c in cmd if isinstance(c, str) and c.startswith('image_to_3d.')), os.path.basename(str(cmd[0])))
        f.write(f'[run] {mod} {time.time() - t_:.1f} s\n')
    if r.returncode:
        raise SystemExit(f'step failed ({r.returncode}): {" ".join(cmd[:3])} … — see {log}')


class Meter:
    """One step's peaks, sampled every 0.5 s while it runs (measurements for the hardware targets, user 10-15: VRAM
    6 GB or less, 7 at most; RAM 16 / 32 GB): the GPU's memory in use (the device, with its value before the step kept
    as the baseline — the desktop's share) and the RAM of this process and every process it started (psutil; Windows
    Blender's RAM is not seen, its GPU memory is)."""

    def __init__(self):
        import threading
        import psutil
        self.smi = gpu_smi.Stream('memory.used', 500, gpu_smi.visible_gpu())
        self.base = self._gpu_used_mib()
        self.vram, self.ram, self.on = self.base, 0, True
        self.cpu_peak = 0.0                                 # cores busy at once (sum of the processes' shares)
        self.t0, self.c0 = time.time(), self._cpu_s(psutil.Process())
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

    def _gpu_used_mib(self):
        """The GPU's memory in use now, the whole device (the desktop's share in it); -1 if it cannot say."""
        try:
            return int(self.smi.latest())
        except (TypeError, ValueError):
            return -1

    @staticmethod
    def _cpu_s(p):
        """CPU seconds of this process and every child it has waited for (the steps run as children)."""
        c = p.cpu_times()
        return c.user + c.system + c.children_user + c.children_system

    def loop(self):
        import psutil
        me = psutil.Process()
        seen = {}
        while self.on:
            self.vram = max(self.vram, self._gpu_used_mib())
            tot, busy = 0, 0.0
            for p_ in [me] + me.children(recursive=True):
                try:
                    tot += p_.memory_info().rss
                    if p_.pid not in seen:
                        seen[p_.pid] = p_
                        p_.cpu_percent(None)                # (the first call only starts its count)
                    else:
                        busy += seen[p_.pid].cpu_percent(None) / 100
                except psutil.Error:
                    pass
            self.ram = max(self.ram, tot)
            self.cpu_peak = max(self.cpu_peak, busy)
            time.sleep(0.5)

    def stop(self):
        import psutil
        self.on = False
        self.th.join(timeout=10)
        self.smi.stop()
        cpu_s = self._cpu_s(psutil.Process()) - self.c0
        wall = max(time.time() - self.t0, 1e-6)
        # (11-01 user: peaks over 7 GB) the whole card's use is what nvidia-smi says — the desktop's, a browser's, a game's
        # share in it; the run's own is the peak over what was in use when the step began (others may change meanwhile)
        return dict(vramPeakMiB=self.vram, vramBeforeMiB=self.base,
                    vramOwnMiB=self.vram - self.base if self.vram >= 0 and self.base >= 0 else -1, ramPeakGB=round(self.ram / 1e9, 2),
                    cpuSeconds=round(cpu_s, 1), cpuCoresMean=round(cpu_s / wall, 2), cpuCoresPeak=round(self.cpu_peak, 1))


def drop_caches(log):
    """The WSL file cache emptied: Linux reclaims it for its own processes, but Windows cannot — a game running
    beside a heavy step loses that memory to WSL (15 GB after reading the weights once). Before every heavy step and
    at the end."""
    rc = paths.drop_caches()
    _PREFETCHED.clear()                                 # (what was read ahead is gone: read it again when asked)
    with open(log, 'a') as f:
        f.write(f'\n[drop_caches] exit {rc}\n')


def blender(args, log):
    run([paths.blender(), '-b', '--factory-startup', '-t', '4', '--python', winpath(os.path.join(HERE, 'blender', 'blender_fix.py')), '--'] + args, log, nice=False)


# (10-29 user) once the run has made the asset, the intermediates go: a job kept 1.8 GB of which the delivered files
# were 0.4. What stays: the delivered files, the records and pictures, the views (the web page shows them), and what a
# texture made again reads — raw.pt (the latent, the colour volume), final.ply, smooth.ply (the normal map's source),
# s6's shape and parts (the colour follows stage 6; the shape analysis reads the parts), integrate/ (the texture is fused
# with its weights), the thin lines and railings.
# A run started again from an earlier step makes them anew. POST_CLEAN=0: all kept
CLEAN_DIRS = ['s0', 's1', 's3', 'g2', 'g2s3', 's5x', 'witness', 'witness_proj', 'witness_patch', 'mask_cache', 'qem_probes',
              'gen_generate', 'gen_tex', 'views_geo']
CLEAN_FILES = ['dense.ply', 'dense_nr.ply', 'qem.ply', 'hull.ply', 'hull6.ply', 'final_gen.ply', 'final.blend', 'lod1.blend', 'lod2.blend',
               'lod1.ply', 'lod2.ply', 'proxy.ply', 'proxy_cull.ply', 'proxy_nr.ply', 'proxy_nr_removed.ply', 'post_mesh.json']
S6_KEEP = {'shape.pt', 'shape_parts.npz', 'shape.json'}
# (11-02) what a run again from solidify, qem or shape reads of stage 5: its shape (solidify's input) and parts, the
# relations (stage 6's) — the rest of those folders goes
KEEP_IN = {'s6': S6_KEEP, 's5d': {'shape.pt', 'shape_parts.npz', 'shape.json'}, 's5': {'relations.json'}}


def lod_files(o, exts):
    """The pipeline's own lod<i>.<ext> in o — only those names: a copy the user put beside them (11-02: "lod0(1만면).glb")
    is neither removed nor read as a level (its name stopped the LOD step with an IndexError)."""
    return sorted(f for f in os.listdir(o) if re.fullmatch(r'lod\d+\.(%s)' % '|'.join(exts), f))


def clean_intermediate(o):
    """The job folder's intermediates removed (CLEAN_*) → MB freed."""
    freed = 0
    def size(p):
        if os.path.isdir(p):
            return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)
        return os.path.getsize(p) if os.path.exists(p) else 0
    for d in CLEAN_DIRS:
        p = os.path.join(o, d)
        if os.path.isdir(p):
            freed += size(p)
            shutil.rmtree(p, ignore_errors=True)
    for f in CLEAN_FILES + lod_files(o, ('ply', 'blend')):
        p = os.path.join(o, f)
        if os.path.exists(p):
            freed += size(p)
            os.remove(p)
    for d, keep in KEEP_IN.items():
        dd = os.path.join(o, d)
        if os.path.isdir(dd):
            for f in os.listdir(dd):
                if f not in keep:
                    p = os.path.join(dd, f)
                    freed += size(p)
                    shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
    print(f'[make_asset] intermediates removed: {freed / 2 ** 20:.0f} MB (POST_CLEAN=0 keeps them)', flush=True)
    return round(freed / 2 ** 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sheet')
    ap.add_argument('out')
    ap.add_argument('--length', type=float, required=True)
    ap.add_argument('--rails', type=int, default=0)
    ap.add_argument('--mirror', type=int, default=1)
    # (10-20 user: the resolution from the token budget) 1536, lowered by 128 while the HR tokens exceed TOKEN_CAP —
    # Pixal3D's own cascade loop: a slender object (a 277 m ship, 2.6 k tokens at 1024) gets 1536, a chunky one (an owl,
    # 11 k at 1024) stays at 1024 or below as before
    ap.add_argument('--res', type=int, default=1536)
    ap.add_argument('--fuse', default='hull', choices=['none', 'hull'],
                    help='views fused per voxel by who sees it (generate_mv.py FUSE); none = Pixal3D\'s plain mean')
    ap.add_argument('--post-res', dest='post_res', type=int, default=None,
                    help='solidify grid; default 0.75 of the shape\'s own resolution, at least 768 (10-18: 768 for a 1024 '
                         'shape — the green owl\'s solidify + QEM 434 s → 221 s, the user saw no difference; 10-20: a 1536 '
                         'shape gets 1152 — at 768 a 277 m ship\'s cells were 0.41 m and the gaps between its containers '
                         'were filled)')
    ap.add_argument('--tex', type=int, default=4096, help='LOD0 texture size (LOD1 half of it, at most 2048)')
    ap.add_argument('--boxes')
    ap.add_argument('--from', dest='start', default='panels')
    ap.add_argument('--lod2', action='store_true', help='one more level at 8 %% (after --lods)')
    ap.add_argument('--ref', default=None,
                    help='(11-23, with --imported) reference pictures — a sheet as for a generation — for the texture of an '
                         'imported shape without colours of its own (output/ref_texture.py)')
    ap.add_argument('--imported', action='store_true',
                    help='the sheet argument is an imported glb (webui.import_glb made the job: source.glb, source.ply, its '
                         'mpu): only IMPORT_STEPS run — its shape closed, reduced, analysed, checked; its own colours as '
                         'the volume, baked, the LODs (11-01 user)')
    ap.add_argument('--lods', default='full,35%',
                    help='the levels\' face targets, LOD0 first: full (the master, final.ply), a count (100000) or a share '
                         'of the master (35%%) — 11-01 user: a main object under 100 k, a mobile one a few thousand')
    ap.add_argument('--lines', type=int, default=1)
    # (11-17 user: stage 5 and 6 stay, each of their functions a switch of its own — all on by default)
    ap.add_argument('--fix', type=int, default=1, help='stage 5\'s repairs: specks, loose pieces, doubled plates (0: none)')
    ap.add_argument('--facecut', type=int, default=1, help='stage 5\'s face-on cut (0: none)')
    ap.add_argument('--align', type=int, default=1, help='stage 6: pairs and centre parts moved a little (0: none)')
    ap.add_argument('--top', type=int, default=1)
    ap.add_argument('--max-views', dest='max_views', type=int, default=5)
    ap.add_argument('--until', default=None, help='stop after this step')
    ap.add_argument('--vote-first', dest='vote_first', type=int, default=1,
                    help='1 (default, 11-11 user): the skeleton alone first (~11 s), the shape generated on it as it is, the '
                         'ballot / integration on that shape (11-13), then the shape generated again on the voted skeleton '
                         'when the ballot changed it — no redraw (project), no seed pick (the seed fixed: --seed, else 42); '
                         '0: the path before (first shape with the seed pick, project, integrate, regen)')
    ap.add_argument('--quality', default='low', choices=['low', 'high'])
    ap.add_argument('--seed', type=int, default=None)
    ap.add_argument('--ask-plan', dest='ask_plan', type=int, default=0,
                    help='1 (the web page): stop after the cameras step, exit 3, when the plan view\'s turn is unsure')
    a = ap.parse_args()
    o = os.path.abspath(a.out)
    os.makedirs(o, exist_ok=True)
    log = os.path.join(o, 'make_asset.log')
    rec_path = os.path.join(o, 'make_asset.json')
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) and a.start != 'panels' else {'sheet': a.sheet, 'length': a.length, 'steps': {}}
    P = lambda name: os.path.join(o, name)
    todo = STEPS[STEPS.index(a.start):]
    rec['quality'] = a.quality
    # (11-23 user) the functions this run had on — read back from the logs before, now written down
    rec['switches'] = dict(fix=int(a.fix), facecut=int(a.facecut), align=int(a.align), lines=int(a.lines),
                           **({'ref': a.ref} if getattr(a, 'ref', None) else {}))
    if a.imported:
        todo = [s_ for s_ in todo if s_ in IMPORT_STEPS]
        rec['mesh_in'] = 'source.ply'                  # (the box mirror off; solidify's input)

    wf = weight_files()
    start_server(log)

    def step(name, fn):
        if name not in todo:
            return
        # (10-19: no drop before generate any more — its weights are read in ahead, see prefetch)
        if name in ('cameras', 'solidify', 'qem'):
            drop_caches(log)
        # read ahead only where the disk is otherwise idle (10-19, measured on the green owl: the disk is what the
        # loads wait on, so reading ahead beside another step's own loads only moved the wait — the views step 17 →
        # 53 s, the witnesses 168 → 224 s): the witnesses' weights while the cameras step computes (VGGT's load 25 →
        # 10 s, MapAnything's 39 → 25 s), the texture's while Blender decimates (texture 54 → 41 s)
        if name in PREFETCH_AT and PREFETCH_AT[name] in todo and not a.imported:
            prefetch(wf[PREFETCH_AT[name]], (log, PREFETCH_WAIT[name]) if name in PREFETCH_WAIT else None)
        t = time.time()
        print(f'[make_asset] {name} …', flush=True)
        meter = Meter()
        try:
            fn()
        finally:
            pk = rec.setdefault('peaks', {})[name] = meter.stop()
        rec['steps'][name] = round(time.time() - t, 1)
        json.dump(rec, open(rec_path, 'w'), indent=1, ensure_ascii=False)
        print(f'[make_asset] {name} {rec["steps"][name]} s · VRAM peak {pk["vramPeakMiB"]} MiB (before {pk["vramBeforeMiB"]}, '
              f'the run\'s own {pk["vramOwnMiB"]}) · '
              f'RAM peak {pk["ramPeakGB"]} GB · CPU {pk["cpuSeconds"]} s, {pk["cpuCoresMean"]} cores mean / {pk["cpuCoresPeak"]} peak',
              flush=True)

    def panels():
        if a.boxes:
            b = json.load(open(a.boxes))
            # (11-24 user) what the detection found kept beside what the person set — panels.png shows both
            old = json.load(open(P('panels.json'))) if os.path.exists(P('panels.json')) else {}
            auto = old.get('auto') or ({'views': old.get('views', {}), 'side_flip': old.get('side_flip')}
                                       if old and not old.get('by_hand') else None)
            pj_ = {'views': {k: b[k] for k in ('front', 'side', 'rear', 'side_mirror', 'top') if k in b},
                   'side_flip': b.get('side_flip', False), 'mirror_flip': b.get('mirror_flip', False), 'by_hand': True,
                   **({'top_rot': int(b['top_rot'])} if b.get('top_rot') is not None else {}),
                   **({'files': b['files']} if b.get('files') else {}), **({'auto': auto} if auto else {})}
            json.dump(pj_, open(P('panels.json'), 'w'), indent=1)
            run([PY, '-c', f'from image_to_3d.views import panels; panels.draw_choice({a.sheet!r}, {auto!r}, {pj_!r}, {P("panels.png")!r})'], log)
        else:
            run([PY, *M('panels'), a.sheet, P('panels.json'), P('panels.png')], log, env={'DEPTH_CACHE': P('depth_cache')})

    def views(sheet=None, pj_path=None, out=None):
        sheet, pj_path, out_ = sheet or a.sheet, pj_path or P('panels.json'), out or P('views')
        pj = json.load(open(pj_path))
        v = pj['views']
        if pj.get('problem') or 'front' not in v:
            # no silent generation from what is left (2026-10-04: a dropped view gave a canopy without its pilot) — a
            # panel the sheet has but the detection lost stops the run; the front alone is a run of its own (10-16:
            # one picture in, the rest is the generator's; the side was required until then)
            raise SystemExit(f'panels: {pj.get("problem", "front view missing")} — see {os.path.splitext(pj_path)[0]}.png')
        # (a box on a view's own picture: <picture>@x0,y0,x1,y1 — prepare_views cuts it from there)
        box = lambda b, flip, k: (pj['files'][k] + '@' if k in pj.get('files', {}) else '') + ','.join(map(str, b)) + (',flip' if flip else '')
        args = ['front=' + box(v['front'], False, 'front')] + (['right=' + box(v['side'], pj['side_flip'], 'side')] if 'side' in v else [])
        if 'rear' in v and a.max_views > 2:
            args.append('rear=' + box(v['rear'], False, 'rear'))
        if 'side_mirror' in v and a.max_views > 2:
            # the 270° camera wants the nose RIGHT: the mirror panel flipped unless its nose already points right
            mir = next((r for r in pj.get('regions', []) if r.get('kind') == 'side_mirror'), {})
            args.append('left=' + box(v['side_mirror'], pj.get('mirror_flip', not mir.get('bow_right', not pj['side_flip'])), 'side_mirror'))
        if 'top' in v and a.top and a.max_views > 2:
            # (10-27) a turn chosen by the person (top_rot, counter-clockwise; the page shows the plan with the front
            # down, as the rig's top camera sees it): the picture turned, its camera then kept at the rig (CAM_FIXED)
            tr = pj.get('top_rot')
            args.append('top=' + box(v['top'], False, 'top') + (f',rot{tr}' if tr else ''))
        if os.path.isdir(out_):
            shutil.rmtree(out_)
        run([PY, *M('prepare_views'), sheet, out_] + args, log,
            env={'FILL_SCALE': os.environ.get('FILL_SCALE', str(rec.get('fill_scale', 1.0))), 'MASK_CACHE': P('mask_cache')})
        if out is None:
            rec['views_dir'] = 'views'

    def n_real(vdir):
        return len(json.load(open(os.path.join(vdir, 'views.json')))['real'])

    def cameras():
        """Where each drawn view was drawn from (cameras.py coherent): each drawing's own tilt, the 1:3 quarter turns and
        the pitch — no small-angle silhouette fit (the structure first: 10-14), no generated shape involved."""
        rec['views_dir'] = 'views'
        if n_real(P('views')) < 2:
            return
        env = {}
        if json.load(open(P('panels.json'))).get('top_rot') is not None:
            env['CAM_FIXED'] = 'view04_top.png'
        # (10-26 user: VGGT for depth only — its cameras are used nowhere)
        run([PY, *M('cameras'), 'coherent', P('views'), P('views_fit')], log, env=env)
        rec['camera_fit'] = json.load(open(P('views_fit/camera_fit.json')))
        rec['views_dir'] = 'views_fit'
        # (10-27 user) the plan view's quarter turn asked of the person only where its 1:3 judgment is unsure (its
        # margin under the tie — a bear's top photo, 0.014): plan_ask.json, exit 3; the web page then shows the
        # choice and starts again with it (top_rot) — like the side's direction
        pt = rec['camera_fit'].get('plan_turn') or {}
        m_top = (pt.get('margins') or {}).get('톱뷰')
        if a.ask_plan and 'top_rot' not in json.load(open(P('panels.json'))) and pt and m_top is not None and m_top < pt.get('tie', 0.02):
            json.dump(dict(margin=m_top, tie=pt.get('tie', 0.02), judged=(pt.get('chosen') or {}).get('톱뷰')),
                      open(P('plan_ask.json'), 'w'), indent=1)
            json.dump(rec, open(rec_path, 'w'), indent=1, ensure_ascii=False)
            print(f'[make_asset] the plan view\'s turn is unsure (margin {m_top} < {pt.get("tie", 0.02)}) — asked of the person', flush=True)
            raise SystemExit(3)
        # the object's size in frame chosen before generating (user 10-15: decided ahead, not retried on "out of
        # memory"): the generator's memory grows with the surface, the visual hull's share of the cube says how much
        # the object fills. Over FILL_HULL (0.07) the views are framed at (FILL_HULL / share)^(1/3), at most down to
        # 0.6, and made again — 10-15: the owl at full size 0.144 (out of memory at 17.8 k tokens), at 0.75 0.061 (fits),
        # the biplane 0.008 (stays at 1). The retry in gen_raw stays as the fallback. FILL_AUTO=0: off; a FILL_SCALE
        # given (or this step run again after the choice) is kept
        if os.environ.get('FILL_AUTO', '1') == '1' and not os.environ.get('FILL_SCALE') and 'fill_scale' not in rec:
            vd_h = P(rec.get('views_dir', 'views'))
            run([PY, *M('cameras'), 'hull', vd_h, P('hull_share.json')], log, env=env)
            share = json.load(open(P('hull_share.json')))['fraction']
            lim = float(os.environ.get('FILL_HULL', '0.07'))
            fill = round(max(0.6, min(1.0, (lim / max(share, 1e-9)) ** (1 / 3))), 3)
            rec['fill_auto'] = dict(hull_share=round(share, 4), limit=lim, fill=fill)
            print(f'[make_asset] visual hull {share:.3f} of the cube (limit {lim}) → object at {fill:.0%} of the frame', flush=True)
            if fill < 0.999:
                rec['fill_scale'] = fill
                os.environ['FILL_SCALE'] = str(fill)
                was_fit = rec.get('views_dir') == 'views_fit'    # (views() sets it back to 'views')
                views()
                reframed_cameras(was_fit)

    def reframed_cameras(was_fit):
        """The cameras for the views framed again (the size decision): with no small-turn fit each camera is the rig turned by its 1:3 quarter turn and its drawn tilt — rotations the object's size in the
        frame does not change — so the cameras chosen are put on the new pictures as they are (10-18 optimisation: the
        3D vision model and the 1:3 judgement ran again for nothing, ~3 min on the owl). Otherwise the cameras again."""
        fit = P('views_fit')
        if not (was_fit and os.path.exists(os.path.join(fit, 'transforms.json'))):
            cameras()
            return
        old = {f_['file_path']: f_['transform_matrix'] for f_ in json.load(open(os.path.join(fit, 'transforms.json')))['frames']}
        keep = [f_ for f_ in os.listdir(fit) if f_.endswith(('.json', '_1v3.png', 'plan_turn.png')) and f_ not in ('transforms.json', 'views.json')]
        saved = {f_: open(os.path.join(fit, f_), 'rb').read() for f_ in keep}
        shutil.rmtree(fit)
        shutil.copytree(P('views'), fit)
        meta = json.load(open(os.path.join(fit, 'transforms.json')))
        for f_ in meta['frames']:
            if f_['file_path'] in old:
                f_['transform_matrix'] = old[f_['file_path']]
        json.dump(meta, open(os.path.join(fit, 'transforms.json'), 'w'), indent=1)
        for f_, b_ in saved.items():
            open(os.path.join(fit, f_), 'wb').write(b_)
        if 'pitch_fit.json' in saved:
            # (CAM_PITCH=1) the pitched views' framing put on the new pictures again — its shift in frame px scales with
            # the object's size in frame
            from image_to_3d.camera import view_pitch
            pr = json.loads(saved['pitch_fit.json'])
            view_pitch.apply(fit, {f_: r_ for f_, r_ in pr.items() if isinstance(r_, dict)},
                             float(os.environ.get('FILL_SCALE', 1)) / float(pr.get('fill_scale', 1)))
        rec['views_dir'] = 'views_fit'
        rec['camera_fit']['reused_after_reframe'] = True
        print('[make_asset] views framed again — the chosen cameras put on them as they are (rotations only)', flush=True)

    def gen_env():
        e = {}
        # the generator's path: low = Pixal3D's cascade (32³ structure → 512 → 1024 shape), high = 64³ structure → 1024
        e['PIPE'] = 'cascade' if a.quality == 'low' else 'direct'
        if a.seed is not None:
            e.update(SEED=str(a.seed), SEED_PICK='1')
        elif rec.get('seed_used') is not None:
            # (10-27) the seed the first pass picked, for every later run (stage 4's second pass — its voxel-keyed noise
            # must be the first pass's — and the texture): one seed through the pipeline
            e.update(SEED=str(rec['seed_used']), SEED_PICK='1')
        return e

    def gen_raw(vd, n, out_pt, extra=None, reframed=None):
        """One Pixal3D run on the first n frames of views dir vd → out_pt (decoded mesh + colour volume). The decoder's
        memory grows with the surface: a chunky object filling the frame (an owl) runs out of 8 GB at 1024 where a
        long thin one (a vessel) does not — on "out of memory" the views are framed smaller and it runs again."""
        # GEN_RETRY=0: no reframing on "out of memory" — the run stops there (measurements of what fits)
        # (the retries only ever smaller than the size chosen before generating — fill_auto in cameras())
        now = float(rec.get('fill_scale', 1.0))
        fills = (now,) + (tuple(f for f in (0.75, 0.6) if f < now - 1e-6) if os.environ.get('GEN_RETRY', '1') == '1' else ())
        for fill in fills:
            if fill < now - 1e-6:
                rec['fill_scale'] = fill
                drop_caches(log)
                with open(log, 'a') as f:
                    f.write(f'\n[make_asset] out of GPU memory — views framed at {fill:.2f} and generated again\n')
                print(f'[make_asset] out of GPU memory — retrying with the object at {fill:.0%} of the frame', flush=True)
                os.environ['FILL_SCALE'] = str(fill)
                views()
                cameras()
                vd = P(rec.get('views_dir', 'views'))
                if reframed:
                    reframed()              # (11-11 --vote-first: the skeleton and its evidence made again on these views)
            try:
                run([PY, *M('generate_mv'), P('gen'), vd], log,
                    env=dict({'RES': str(a.res), 'NUM_VIEWS': str(n), 'POST': '0', 'SAVE_RAW': out_pt},
                             **({'FUSE': a.fuse} if a.fuse != 'none' and n > 2 else {}), **gen_env(), **(extra or {})), nice=True)
                return vd
            except SystemExit:
                if 'out of memory' not in open(log, encoding='utf-8', errors='replace').read()[-3000:] or fill == fills[-1]:
                    raise

    def generate():
        """The first pass (10-26): Pixal3D on the drawn views, the shape only, no structure-stage weights; the
        integration's evidence is measured on it and decides the second pass. The seed (10-27 user: kept — it had been
        switched off here on 10-26): the candidates' 32³ structures at 12 steps (SEED_PICK, the page's 시드 후보 수,
        default 5; ~75 s), one chosen, recorded and used by every later run (gen_env); a fixed --seed skips the pick."""
        vd = P(rec.get('views_dir', 'views'))
        real = json.load(open(os.path.join(vd, 'views.json')))['real']
        os.makedirs(P('s1'), exist_ok=True)
        if a.vote_first:
            # (11-11) the skeleton only, its 64³ decoder output kept (s0/skel.npz); one seed, no pick
            # (11-18 user) no seed given: a new random one per job, not a fixed 42 — the page showed "random when
            # unchecked" while every run took 42; a job continued from a later step keeps the seed it used
            if a.seed is not None:
                rec['seed_used'] = a.seed
            elif rec.get('seed_used') is None:
                import secrets
                rec['seed_used'] = secrets.randbelow(2 ** 31)
            print(f'[make_asset] seed {rec["seed_used"]}', flush=True)
            os.makedirs(P('s0'), exist_ok=True)
            run([PY, *M('generate_mv'), P('gen'), vd], log,
                env=dict({'RES': str(a.res), 'NUM_VIEWS': str(len(real)), 'POST': '0', 'TEX': '0', 'BALLOT_PNG': P('ballot.png'),
                          'SS_ONLY': P('s0/skel.npz')},
                         **({'FUSE': a.fuse} if a.fuse != 'none' and len(real) > 2 else {}), **gen_env()), nice=True)
            rec['seed_pick'] = {}
            return
        rec.pop('seed_used', None)
        gen_raw(vd, len(real), P('s1/raw.pt'), extra={'TEX': '0', 'BALLOT_PNG': P('ballot.png'), 'SAVE_FEAT': P('s1/feat.npz')})
        pk = json.load(open(P('gen_generate.json'))).get('seed_pick') or {}
        rec['seed_used'] = int(pk.get('chosen', a.seed if a.seed is not None else os.environ.get('SEED', 42)))
        rec['seed_pick'] = {k: pk[k] for k in ('seeds', 'chosen', 'seconds') if k in pk}
        shutil.copy2(P('s1/raw.pt'), P('raw.pt'))

    def VD():
        return P(rec.get('views_dir', 'views'))

    def WD():
        # (11-01) the depth witnesses on the views as the steps after 'project' read them — redrawn with the views
        return P(rec.get('witness_dir', 'witness'))

    def project():
        """The drawn views' own projection judged by the first shape; when clearly a narrow one (orthographic
        drawings), the views and the depth witnesses' maps redrawn for the rig by the first shape's depth — every
        later step reads those (camera/projection.py; 11-01 user)."""
        src = rec.get('views_drawn') if rec.get('views_dir') == 'views_proj' else rec.get('views_dir', 'views')
        rec['views_drawn'] = src
        rec['views_dir'] = src
        rec.pop('witness_dir', None)
        # ('-': the witnesses not moved with the pictures — estimated again on the redrawn ones below. 11-01, the
        # wrecking ball's four views, the witnesses' fit share to the first shape, mean over views: as drawn VGGT 0.862,
        # MapAnything 0.784, DA3 0.865, MoGe-2 0.875; their maps moved 0.810 / 0.695 / 0.808 / 0.837; estimated again
        # 0.855 / 0.738 / 0.857 / 0.876 — and 3DGS 0.744 → 0.784 on the redrawn views. ~3 min more.)
        run([PY, *M('projection'), P(src), P('s1/raw.pt'), '-', o], log)
        pj = json.load(open(P('projection.json')))
        rec['projection'] = {k: pj.get(k) for k in ('verdict_deg', 'why', 'redrawn', 'spread', 'outline_iou_vs_first_shape') if k in pj}
        if pj.get('redrawn'):
            rec['views_dir'] = 'views_proj'
            rec['witness_dir'] = 'witness_proj'
            shutil.rmtree(P('witness_proj'), ignore_errors=True)
            witness(P('witness_proj'))

    def struct():
        """Stage S: the views' structures matched and laid on the shared axes (struct_stage.py) — before generating."""
        # (11-26 user) the relation rule always on (its switch and the structure stage of 11-20 removed)
        run([PY, *M('struct_stage'), VD(), P('witness'), P('s0')], log)
        rec['structure'] = {k: v for k, v in json.load(open(P('s0/structure.json'))).items() if k in ('checks', 'turned_down', 'notes')}

    def parts():
        """Parts as labels on the kept shape (part_split.py; SAM 3's part instances cached per object)."""
        # (10-26) the parts of the shape stage 4 kept — the working units of stage 5
        if not parts_needed():
            return                                       # (11-17: none of stage 5 / 6's functions on — nothing reads them)
        d = P(rec.get('regen_used', 's1'))
        try:
            run([PY, *M('part_split'), os.path.join(d, 'raw.pt'), os.path.join(d, 'feat.npz'), VD(), d, P('sam3_parts.npz')],
                log, env={'HF_HUB_OFFLINE': '1'}, via=sam3_socket())
        finally:
            stop_sam3_server()                           # (its RAM back for the steps after)

    def witness(w=None):
        """Stage 3's depth witnesses on the drawn views (CPU for VGGT — one view at a time; the others on the GPU,
        one model at a time): VGGT-1B-Commercial, MapAnything, DA3, MoGe-2 (10-26: DA3 mono out), and the ballot's
        further ballots — each a real run on transformed views (evidence/ballot_roles.py) →
        <w>/aug/<transform>/w_<model>/. w: their folder (the 'project' step's redrawn views: witness_proj)."""
        from image_to_3d.evidence import ballot_roles as BR
        w = w or P('witness')
        # (11-26 user) an earlier run's witnesses only when they read these same pictures (a setting may have placed
        # them otherwise: the front camera's angle, the boxes)
        fresh_dir(w, VD(), log=lambda m: print(m, flush=True))
        os.makedirs(os.path.join(w, 'single'), exist_ok=True)
        # the transformed views first (pictures only): a model then takes the drawn views and its transformed ones in
        # one process
        aug = {}
        for t, ms in BR.runs().items():
            av = os.path.join(w, 'aug', t)
            if not os.path.exists(os.path.join(av, 'views', 'aug.json')):
                BR.make_views(VD(), os.path.join(av, 'views'), t)
                shutil.copy2(os.path.join(av, 'views', 'aug.json'), os.path.join(av, 'aug.json'))
            for m in ms:
                aug.setdefault(m, []).append((t, os.path.join(av, 'views'), os.path.join(av, 'w_' + m)))
        todo_ = [f for f in json.load(open(os.path.join(VD(), 'views.json')))['real']
                 if not npz_ok(os.path.join(w, 'single', f[:-4] + '_geo.npz'))]   # (11-18) whole files only
        vggt, err = None, []
        if todo_:
            # each view on its own (as before), the model loaded once for all of them
            cmd = [GEO_PY, *M('geo_cameras'), 'vggt', VD(), '--each', os.path.join(w, 'single')] + todo_
            genv = {'DEVICE': os.environ.get('GEO_DEVICE', 'cpu')}   # (10-28: CPU fixed, the GPU 13 s faster only; env for development)
            import psutil
            # (10-27 optimisation) VGGT on the CPU beside the GPU witnesses — only with WITNESS_OVERLAP_GB of RAM or
            # more (VGGT ~5 GB beside a GPU model's process; a 16 GB machine runs them one after another as before).
            # (11-17: 22, was 32 — on the 24 GB machine it ran alone, its four views 63 s of the step's 252)
            if genv['DEVICE'] == 'cpu' and psutil.virtual_memory().total >= float(os.environ.get('WITNESS_OVERLAP_GB', 22)) * 2 ** 30 * 0.97:
                import threading

                def bg():
                    try:
                        run(cmd, os.path.join(w, 'vggt.log'), env=genv)
                    except BaseException as e_:          # (SystemExit from run included)
                        err.append(e_)
                vggt = threading.Thread(target=bg)
                vggt.start()
                print(f'[make_asset] witness: VGGT on the CPU beside the GPU witnesses (its log {os.path.join(w, "vggt.log")})', flush=True)
            else:
                run(cmd, log, env=genv)
        # (10-16, the front alone: DA3's multi-view pose alignment has nothing to align and raised) the multi-view
        # witnesses need two drawn views; one witness failing leaves the others — they vote, they do not decide
        # (10-19: two MODELS in one process saved ~10 s but DA3 mono after DA3 read depths up to 3e-4 apart — the GPU's
        # order of work; one process a model keeps runs reproducible. 11-17: one model's view sets — the drawn views,
        # then its transformed ones — in its one process: every depth equal to the separate runs' (MoGe-2's three sets
        # and MapAnything's two on the pickup, max difference 0), its weights read once instead of two or three times)
        n_v = len(json.load(open(os.path.join(VD(), 'views.json')))['real'])

        def env_group(py, models):
            for m in models:
                if n_v < 2 and m in ('mapanything', 'da3'):
                    continue
                # (11-18) a set is done when every view's file is there whole — not when its folder is (a stop
                # mid-save left w_mapanything with one view whole, one half written, three missing)
                sets = [] if set_done(VD(), os.path.join(w, 'w_' + m)) else [('', VD(), os.path.join(w, 'w_{model}'))]
                sets += [a_ for a_ in aug.get(m, []) if not set_done(a_[1], a_[2])]
                if not sets:
                    continue
                try:
                    run([py, *M('geo_witness'), m] + [x for _, v_, o_ in sets for x in (v_, o_)], log)
                except SystemExit as e:
                    for t, v_, o_ in sets:
                        if not set_done(v_, o_.replace('{model}', m)):
                            rec.setdefault('witness_failed', {})[f'{m}/{t}' if t else m] = str(e)[:200]
                    print(f'[make_asset] witness {m} failed — left out ({str(e)[:100]})', flush=True)
        groups = ((GEO_PY, ('mapanything',)), (MONO_PY, ('da3', 'moge2')))
        if hw_parallel_witnesses():
            # (11-18, the GPU chosen) a card of WITNESS_PARALLEL_GB (16) or more and RAM of 32 GB: MapAnything (7.7 GB
            # peak) and DA3 / MoGe-2 (~3 GB) in their two processes at once — each its own process as before, the
            # results theirs alone; on an 8 GB card one after the other as before
            import threading
            ths = [threading.Thread(target=env_group, args=g_) for g_ in groups]
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            print('[make_asset] witness: MapAnything beside DA3 / MoGe-2 (the GPU has room)', flush=True)
        else:
            for g_ in groups:
                env_group(*g_)
        # VGGT's transformed views on the GPU (~2 s a view set; its original stays the CPU run above)
        for t, av_views, o in aug.get('vggt', []):
            if set_done(av_views, o):
                continue
            try:
                real_ = json.load(open(os.path.join(av_views, 'views.json')))['real']
                run([GEO_PY, *M('geo_cameras'), 'vggt', av_views, '--each', o + '_geo'] + real_, log, env={'DEVICE': 'cuda'})
                os.makedirs(o, exist_ok=True)
                import numpy as np
                for f in real_:
                    save_npz(os.path.join(o, f[:-4] + '.npz'),
                             depth=np.load(os.path.join(o + '_geo', f[:-4] + '_geo.npz'))['pts'][0][..., 2])
            except SystemExit as e:
                rec.setdefault('witness_failed', {})[f'vggt/{t}'] = str(e)[:200]
                print(f'[make_asset] ballot vggt/{t} failed — left out ({str(e)[:100]})', flush=True)
        if vggt is not None:
            vggt.join()
            if err:
                raise err[0]

    def integrate():
        """The one decision: the witnesses' ballots against the first pass in each view's camera, once, into
        the structure and the weights the second pass takes (evidence/integrate.py, ballot_roles.py)."""
        first = P('s1/raw.pt')
        if a.vote_first:
            # (11-13 user) the evidence fitted to the shape generated on the skeleton as it is (the first shape),
            # not to the skeleton's own 64³ blocks (11-11): where the true surface lies inside a block the blocks gave
            # no "agree", and a whole cell went with the empty space beside it — the pickup's bed floor under a wheel
            # cover, and both covers came out open. Fitted to the first shape the ballot is the path before's again
            # (the pickup: the same cells to the cell); the cost is this one generation (~80–95 s)
            import numpy as np

            def coords():
                np.savez(P('s0/skel_coords.npz'), coords32=np.load(P('s0/skel.npz'))['coords'].astype(np.int32))

            def again():
                generate()
                coords()
            coords()
            real = json.load(open(os.path.join(VD(), 'views.json')))['real']
            os.makedirs(P('s1'), exist_ok=True)
            # (11-26 user) the shape flows' states of this pass (SAVE_TRAJ) — the second pass keeps them away from the
            # cells the vote changes; an earlier run's never read
            if os.path.exists(P('s1/traj.pt')):
                os.remove(P('s1/traj.pt'))
            # (its features too: when the ballot changes nothing this shape is kept, and the parts read them)
            gen_raw(VD(), len(real), first, extra={'SS_COORDS': P('s0/skel_coords.npz'), 'TEX': '0', 'SAVE_FEAT': P('s1/feat.npz'),
                                                   'SAVE_TRAJ': P('s1/traj.pt')},
                    reframed=again)
        # (11-26 user) this decision's weights only: integrate.py writes fuse.npz only when it adds cells, and a run
        # again on the same job read the earlier run's (the crane's vote-adding test: the relation test's weights)
        if os.path.exists(P('integrate/fuse.npz')):
            os.remove(P('integrate/fuse.npz'))
        run([PY, *M('integrate'), VD(), WD(), first, P('integrate'), P('s0/structure.json')], log)
        rec['integrate'] = {k: v for k, v in json.load(open(P('integrate/integrate.json'))).items() if k != 'views'}

    def regen():
        """The second pass on the integration's structure and weights — only when it changed
        anything; otherwise the first pass is kept as it is."""
        if not json.load(open(P('integrate/integrate.json'))).get('changed'):
            rec['regen_used'] = 's1'
            if os.path.isdir(P('g2')):
                shutil.rmtree(P('g2'))               # (a second pass from an earlier run would read as this one's)
            shutil.copy2(P('s1/raw.pt'), P('raw.pt'))
            print('[make_asset] integration changed nothing — the first pass kept', flush=True)
            return
        os.makedirs(P('g2'), exist_ok=True)
        real = json.load(open(os.path.join(VD(), 'views.json')))['real']
        extra = {'SS_COORDS': P('integrate/structure.npz'), 'TEX': '0', 'SAVE_FEAT': P('g2/feat.npz')}
        if os.path.exists(P('integrate/fuse.npz')):
            extra['FUSE_PARTS'] = P('integrate/fuse.npz')
        # (11-26 user) the second pass local: the first pass's HR resolution, and its states kept away from the cells
        # the vote changed (generate_mv install_keep_first) — before, the whole object was made anew
        if os.path.exists(P('s1/traj.pt')):
            extra['KEEP_TRAJ'] = P('s1/traj.pt')
        def again():
            generate()
            integrate()
        gen_raw(VD(), len(real), P('g2/raw.pt'), extra=extra, reframed=again if a.vote_first else None)
        shutil.copy2(P('g2/raw.pt'), P('raw.pt'))
        rec['regen_used'] = 'g2'

    def relations():
        """Relations against the drawn views (witness votes, parts re-organised, place checks, frame and
        body line)."""
        if not parts_needed():
            return
        d = rec.get('regen_used', 's1')
        run([PY, *M('relations'), P(d), VD(), WD(), P('sam3_parts.npz'), P('g2s3' if d == 'g2' else 's3')], log,
            env={'REL_STRUCT': P('s0/structure.json')})

    def texture():
        if a.imported and a.ref:
            # (11-23 user) an imported shape textured from reference pictures (output/ref_texture.py): the pictures
            # prepared as for a generation, the shape matched to them by a turn of axes, the texture flow on the turned
            # shape, its colour volume turned back; the bake's detail through the cameras turned to the shape
            os.makedirs(P('ref'), exist_ok=True)
            run([PY, *M('panels'), a.ref, P('ref/panels.json'), P('ref/panels.png')], log, env={'DEPTH_CACHE': P('depth_cache')})
            views(a.ref, P('ref/panels.json'), P('ref/views'))
            run([PY, *M('ref_texture'), 'fit', P('final.ply'), P('ref/views'), P('ref/fit.json')], log)
            run([PY, *M('ref_texture'), 'mesh', P('final.ply'), P('ref/fit.json'), P('ref/final_ref.ply')], log)
            run([PY, *M('ref_texture'), 'raw', P('raw.pt')], log)
            nv = n_real(P('ref/views'))
            env_r = dict({'NUM_VIEWS': str(nv), 'POST': '0', 'SAVE_RAW': P('raw.pt'), 'TEX_FROM': P('raw.pt'),
                          'TEX_MESH': P('ref/final_ref.ply')}, **({'FUSE': a.fuse} if a.fuse != 'none' and nv > 2 else {}),
                         **gen_env())
            run([PY, *M('generate_mv'), P('gen_tex'), P('ref/views')], log, env=env_r, nice=True)
            run([PY, *M('ref_texture'), 'back', P('raw.pt'), P('ref/fit.json')], log)
            run([PY, *M('ref_texture'), 'views', P('ref/views'), P('ref/fit.json'), P('ref/views_mesh')], log)
            rec['ref'] = dict(json.load(open(P('ref/fit.json'))), sheet=a.ref)
            return
        if a.imported:
            # (11-01) an imported glb: its own colours, metallic and roughness as the volume bake.py samples
            run([PY, *M('import_volume'), P('source.glb'), P('raw.pt'), '512' if a.quality == 'low' else '1024'], log)
            return
        """The texture once, on the finished shape (11-18 user): final.ply encoded by TRELLIS.2's shape encoder at 1024
        and Pixal3D's 1024 texture flow run on that latent, the views fused as for the kept shape (generate_mv
        texture_on_mesh) → raw.pt gets the colour / metallic / roughness volume bake.py samples, made where the
        surface now is (stages 5–6 and the post-process already in it). Before 11-18 the flow ran on the generated
        shape's latent, at its resolution (896 for a car under the token cap), and the colour was carried along the
        later moves — the 11-18 test: the edges, handles, grille and tyres sharper and no carried-colour gaps."""
        # the texture fused as the kept shape was: the integration's weights when its second pass is kept
        use = rec.get('regen_used', 's1')
        fz = {'FUSE_PARTS': P('integrate/fuse.npz')} if use == 'g2' and os.path.exists(P('integrate/fuse.npz')) else {}
        real = json.load(open(os.path.join(VD(), 'views.json')))['real']
        # not gen_raw: its out-of-memory retry reframes the views, which a texture on a shape already made cannot follow.
        # On "out of memory" (10-16 owl: the texture decoder started with 6.85 GB reserved — the shape decode's — and the
        # 8 GB card had nothing left) once more with the decoders in pieces (DEC_CHUNK, decoder_chunks.py: a lower peak)
        env_t = dict({'NUM_VIEWS': str(len(real)), 'POST': '0', 'SAVE_RAW': P('raw.pt'), 'TEX_FROM': P('raw.pt'),
                      'TEX_MESH': P('final.ply')},
                     **({'FUSE': a.fuse} if a.fuse != 'none' and len(real) > 2 else {}), **gen_env(), **fz)
        # Still out of memory (12-09: four buildings of 10–12 k tokens, under TEX_TOKEN_CAP, ran out in the pieces'
        # own full-size steps after conv1 — the same shape fails the same way every time): the resolution 128 lower
        # each time, the decoders in pieces, down to 512 (generate_mv's floor) — texture_on_mesh's own rule for a
        # shape over the cap, the texture a little coarser on the shapes that need it only
        def oom():
            return 'out of memory' in open(log, encoding='utf-8', errors='replace').read()[-4000:]

        def res_run():
            m_ = re.findall(r'\[texture\] the finished shape .* encoded at (\d+):', open(log, encoding='utf-8', errors='replace').read())
            return int(m_[-1]) if m_ else int(env_t.get('TEX_RES', os.environ.get('TEX_RES', '1024')))

        try:
            run([PY, *M('generate_mv'), P('gen_tex'), VD()], log, env=env_t, nice=True)
        except SystemExit:
            if not oom() or env_t.get('DEC_CHUNK') == '1':
                raise
            drop_caches(log)
            with open(log, 'a') as f:
                f.write('\n[make_asset] texture out of GPU memory — again with the decoders in pieces (DEC_CHUNK=1)\n')
            print('[make_asset] texture out of GPU memory — again with the decoders in pieces', flush=True)
            rec['texture_dec_chunk'] = True
            env_c = dict(env_t, DEC_CHUNK='1')
            while True:
                try:
                    run([PY, *M('generate_mv'), P('gen_tex'), VD()], log, env=env_c, nice=True)
                    break
                except SystemExit:
                    # (the run's own resolution, or the one asked if it failed before encoding: never the same again)
                    lower = min(res_run(), int(env_c.get('TEX_RES', os.environ.get('TEX_RES', '1024')))) - 128
                    if not oom() or lower < 512:
                        raise
                    drop_caches(log)
                    with open(log, 'a') as f:
                        f.write(f'\n[make_asset] texture out of GPU memory — again at {lower} (TEX_RES)\n')
                    print(f'[make_asset] texture out of GPU memory — again at {lower}', flush=True)
                    rec['texture_res'] = lower
                    env_c = dict(env_c, TEX_RES=str(lower))

    def parts_needed():
        # the parts and their relations: read by stage 5's repairs and face-on cut and by stage 6's moves only
        return bool(a.fix or a.facecut or a.align)

    def repair():
        """Stage 5, the detail: repair candidates (duplicates by geometry + the drawings' votes, loose pieces), the
        repairs (--fix), then the face-on cut (--facecut)."""
        # stage 5 = the detail (10-26): repairs (doubled plates, loose pieces, members) and the face-on cut
        # (stage6_shape) — each kept on its own evidence, the close-up comparison a tool only (the primitives: out 10-29)
        use = rec.get('regen_used', 's1')
        s2_, s3_ = (P('g2'), P('g2s3')) if use == 'g2' else (P('s1'), P('s3'))
        if not parts_needed():
            # (11-17) none of them: the closing takes the generated shape itself (mesh_in set: no box mirror, as on
            # the path with stage 5); what an earlier run of this job left of stage 5 / 6 is not read again
            for d_ in ('s5', 's5d', 's5x', 's6'):
                shutil.rmtree(P(d_), ignore_errors=True)
            rec['mesh_in'] = 'raw.pt'                    # (the kept shape — g2's / s1's copy, there after a clean-up too)
            return
        if a.fix:
            run([PY, *M('candidates'), s2_, s3_, VD(), P('s5')], log)
        # (stage 6 reads stage 5's shape, parts and relations: with the repairs or the cut off they are passed on as
        # they are — RM_OFF, ST_SKIP)
        run([PY, *M('repair_merge'), s2_, s3_, VD(), P('s5/candidates.json'), P('s5')], log,
            env={} if a.fix else {'RM_OFF': '1'})
        run([PY, *M('stage6_shape'), P('s5'), VD(), P('s5d')], log,
            env={'ST_SKIP': 'pair,centre,join' if a.facecut else 'pair,centre,join,face-on'})
        rec['mesh_in'] = 's5d/shape.pt'                  # (11-02: solidify's input; stage 6 comes after the QEM)

    def shape():
        """Stage 6, the check and alignment: pairs and centre parts moved with a smooth falloff, symmetry from the
        drawings (1:3) — the post-process's box mirror off. (11-02 user) On qem's hull.ply — the closed single-layer
        surface, 0.5–0.7 M faces — with stage 5's part labels carried by the nearest stage-5 vertex; its result hull6.ply
        (Blender's input) and smooth6.ply (the normal map's source, moved alike); s6/shape.pt keeps each vertex's place
        before the moves (`source`: the colour volume follows them, bake.py)."""
        for f in ('hull6.ply', 'smooth6.ply'):
            if os.path.exists(P(f)):
                os.remove(P(f))
        if not a.align:
            # (11-17) no moves: the QEM's surface goes on as it is; an earlier run's stage 6 is not read again (the
            # texture's colour volume follows s6/shape.pt when it is there)
            shutil.rmtree(P('s6'), ignore_errors=True)
            shutil.rmtree(P('s5x'), ignore_errors=True)
            rec.pop('stage6', None)
            return
        src = P('s5x')
        run([PY, *M('stage6_shape'), 'prepare', P('hull.ply'), P('s5d/shape.pt'), P('s5d/shape_parts.npz'),
             P('s5/relations.json'), src], log)
        run([PY, *M('stage6_shape'), src, VD(), P('s6')], log, env={'ST_SKIP': 'face-on'})
        rec['stage6'] = json.load(open(P('s6/shape.json')))
        run([PY, *M('stage6_shape'), 'export', P('s6/shape.pt'), P('hull6.ply')], log)
        run([PY, *M('stage6_shape'), 'follow', P('s6/shape.pt'), P('smooth.ply'), P('smooth6.ply')], log)

    def mirror():
        """The post-process's box mirror: off when stage 6 has decided the symmetry; otherwise only on the drawings'
        symmetry evidence (stage 6's test: two views showing the width that agree — user 10-15, symmetry assists and
        never stands on no evidence; one front view alone does not make an object symmetric)."""
        if rec.get('mesh_in') or not a.mirror:
            return 0
        if 'mirror_evidence' not in rec:
            run([PY, *M('cameras'), 'symmetry', P(rec.get('views_dir', 'views')), P('symmetry.json')], log)
            rec['mirror_evidence'] = json.load(open(P('symmetry.json')))
        return 1 if rec['mirror_evidence']['strength'] > 0 else 0

    def mpu():
        if 'mpu' not in rec:
            import torch
            v = torch.load(P('raw.pt'), weights_only=False)['vertices']
            rec['mpu'] = round(a.length / float((v.max(0).values - v.min(0).values).max()), 4)
        return rec['mpu']

    def shape_res():
        # the resolution the shape was made at (the cascade may have lowered --res to fit the token cap); read each time
        # (a run again from 'generate' may have made it at another)
        import torch
        return int(torch.load(P('raw.pt'), weights_only=False, mmap=True).get('shape_res', a.res))

    def solid_grid():
        if a.imported:                                # (no generator: the grid by the quality)
            return a.post_res or (768 if a.quality == 'low' else 1024)
        return a.post_res or max(768, round(0.75 * shape_res()))

    def solidify():
        mpu()
        # the slab thickness 0.75 voxel of the shape's grid, at least of the 1024 one, whatever the solidify grid (in its
        # own voxels 0.75 · grid / ref): at 768 with 0.75 of its own voxels the surface stood 0.26 voxel out all round
        ref = 1024 if a.imported else max(1024, shape_res())
        g = solid_grid()
        # (10-29) the holes a drawn view sees through where its picture has the object, patched at the depth the
        # witnesses agree on for this same shape (11-16: their consensus, ballot_roles.py — the 3DGS's before)
        mi = rec.get('mesh_in', 'raw.pt')
        if mi == 's6/shape.pt' and os.path.exists(P('s5d/shape.pt')):
            mi = 's5d/shape.pt'                          # (a job made before 11-02, run again: stage 6 now comes after)
        patches = P('witness_patch')
        seen_mirror = 0
        if not a.imported:
            shutil.rmtree(patches, ignore_errors=True)
            run([PY, *M('ballot_roles'), 'consensus', P(mi), VD(), WD(), patches], log)
            if a.mirror:
                # (11-16) the drawings themselves mirror symmetric (the views that show the width agreeing): an empty
                # space counts as seen by a drawing when its mirror place is — one side view left the other side's
                # wheel arches filled. Asked of these views each time (they may have been drawn again)
                run([PY, *M('cameras'), 'symmetry', VD(), P('symmetry.json')], log)
                rec['drawn_symmetry'] = json.load(open(P('symmetry.json')))
                seen_mirror = 1 if rec['drawn_symmetry']['strength'] > 0 else 0
        run([PY, *M('solidify'), P(mi), P('dense.ply'), str(g), f'{0.75 * g / ref:.4f}'], log,
            env={'MIRROR': str(mirror())} if a.imported else
            {'MIRROR': str(mirror()), 'SOLID_PATCH_VIEWS': VD(), 'SOLID_PATCH_DEPTH': patches,
             'SOLID_SEEN_MIRROR': str(seen_mirror)})

    def rails():
        if not a.rails:
            # a hard link (Windows Blender cannot follow a WSL symlink), a copy where linking fails
            if os.path.lexists(P('dense_nr.ply')):
                os.remove(P('dense_nr.ply'))
            try:
                os.link(P('dense.ply'), P('dense_nr.ply'))
            except OSError:
                shutil.copy2(P('dense.ply'), P('dense_nr.ply'))
            json.dump({'paths': []}, open(P('rails.json'), 'w'))
            return
        env = {'MPU': str(mpu())}
        run([PY, *M('simplify'), P('dense.ply'), P('proxy.ply'), '300000'], log)
        run([PY, *M('cull_hidden'), P('proxy.ply'), P('proxy_cull.ply')], log)
        run([PY, *M('rails'), P('proxy_cull.ply'), P('proxy_nr.ply'), P('rails.json'), 'solid'], log, env=env)
        run([PY, *M('cut_near'), P('dense.ply'), P('proxy_nr_removed.ply'), P('dense_nr.ply'), str(0.04 / mpu())], log)

    def qem():
        """The closed surface made the delivered mesh (post_mesh.py, 10-29 user — one role per step): reduced to even
        triangles (CuMesh), smoothed over 3 voxels (rolling guidance), repaired, remeshed adaptively (pmp) → hull.ply;
        smooth.ply the normal map's source. The faces no outside view sees are kept (10-18: removing them opened holes in
        concave places once solidify.py made one closed skin)."""
        for f in ('hull6.ply', 'smooth6.ply'):            # (stage 6's of the mesh before: stale now)
            if os.path.exists(P(f)):
                os.remove(P(f))
        # (12-13) the drawings' detail weighting only where there are drawings: an imported glb's job has no views
        # (post_mesh smooths the whole surface then, as before 11-16)
        views = os.path.exists(os.path.join(VD(), 'transforms.json'))
        # (12-19) the reduction halves a mirror-symmetric object and mirrors it (reduce.py), the plane tubes()'s
        run([PY, *M('post_mesh'), P('dense_nr.ply'), o, str(1.0 / solid_grid())], log,
            env=dict({'POST_VIEWS': VD()} if views else {}, POST_SYM=str(mirror())))
        rec['qem'] = json.load(open(P('post_mesh.json')))

    def tubes():
        # a new final.ply is made here: the lines step's copy of the mesh before it (final_gen.ply, kept for a restart
        # AT the lines step) is stale now (10-15: a restart from an earlier step put the first run's mesh back)
        if os.path.exists(P('final_gen.ply')):
            os.remove(P('final_gen.ply'))
        hull = P('hull6.ply') if os.path.exists(P('hull6.ply')) else P('hull.ply')   # (stage 6's, 11-02)
        if not a.rails and not mirror():
            # (11-17 user: the railings are legacy, off the page) without them Blender only welded the vertices closer
            # than 1e-5 and turned the faces one way (7–21 s to start it, read and write the mesh): the weld done
            # here; the faces are the closing's and the QEM's, already one way
            import numpy as np
            import trimesh
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            from scipy.spatial import cKDTree
            m_ = trimesh.load(hull, process=False)
            V_, F_ = np.asarray(m_.vertices), np.asarray(m_.faces)
            pr = cKDTree(V_).query_pairs(1e-5, output_type='ndarray')
            def faults(F):
                # doubled faces + edges not shared by exactly two faces, by index
                _, c = np.unique(np.sort(F, axis=1), axis=0, return_counts=True)
                _, ec = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1),
                                  axis=0, return_counts=True)
                return int((c > 1).sum() + (ec != 2).sum())
            if len(pr):
                _, lab_ = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(V_),) * 2), directed=False)
                first = np.full(lab_.max() + 1, len(V_))
                np.minimum.at(first, lab_, np.arange(len(V_)))
                Fw_ = first[lab_][F_]
                Fw_ = Fw_[(Fw_[:, 0] != Fw_[:, 1]) & (Fw_[:, 1] != Fw_[:, 2]) & (Fw_[:, 0] != Fw_[:, 2])]
                # (12-18) kept only when it breaks nothing: the reduction (12-19) keeps short edges of the dense
                # surface, and merging their ends pinched the closed hull (the triplane: 16 pairs under 1e-5, all the
                # two ends of one edge → 7 non-manifold edges, 4 doubled faces)
                if faults(Fw_) <= faults(F_):
                    F_ = Fw_
                else:
                    print(f'[make_asset] the weld left out: {len(pr)} vertex pairs closer than 1e-5 would have made '
                          f'{faults(Fw_) - faults(F_)} faults', flush=True)
                    pr = pr[:0]
            out_ = trimesh.Trimesh(V_, F_, process=False)
            out_.remove_unreferenced_vertices()
            out_.export(P('final.ply'))
            for f in ('final_rails.ply', 'final.blend'):
                if os.path.exists(P(f)):
                    os.remove(P(f))
            print(f'[make_asset] the final mesh: {len(m_.faces):,} → {len(out_.faces):,} faces '
                  f'({len(pr)} vertex pairs closer than 1e-5 welded), no Blender', flush=True)
        else:
            # (12-19) a hull the reduction already mirrored (post_mesh.json reduce.symmetric) is not symmetrized again:
            # Blender's cut and merge at the plane took faces out of the sedan's and opened it
            done_sym = bool(rec.get('qem', {}).get('reduce', {}).get('symmetric'))
            blender([winpath(hull), winpath(P('final.ply')), winpath(P('final.blend')), '99999999', 'holes=0',
                     'rails=' + winpath(P('rails.json')), f'mpu={mpu()}', f'sym={0 if done_sym else mirror()}'], log)
        if a.imported:
            shape_glb()                                # (the sheet step, which makes it otherwise, needs views)

    def lines():
        """The thin lines rebuilt at their real width where the views agree (lines.py); --lines 0 skips it."""
        for f in ('final_lines.ply', 'seated.npz'):
            if os.path.exists(P(f)):
                os.remove(P(f))
        if os.path.exists(P('final_gen.ply')):
            shutil.copy2(P('final_gen.ply'), P('final.ply'))     # a restart: from the mesh before the lines step
        if a.lines:
            run([PY, *M('lines'), o], log)
        # (11-28) the delivered mesh's crossings undone after the last step that moves it (stage 6, the lines' pulls)
        run([PY, *M('post_mesh'), '--untangle', P('final.ply'), str(1.0 / solid_grid()), P('untangle.json')], log)
        rec['final_untangle'] = json.load(open(P('untangle.json')))

    def lines_env():
        return dict({'LINES': P('final_lines.ply')} if os.path.exists(P('final_lines.ply')) else {},
                    **({'SEATED': P('seated.npz')} if os.path.exists(P('seated.npz')) else {}))

    def lod_levels():
        """[(level, its face target — None: the master itself)] from --lods (and --lod2), LOD0 first."""
        import trimesh
        n = len(trimesh.load(P('final.ply'), process=False).faces)
        out = []
        for i, x in enumerate([x.strip() for x in a.lods.split(',')] + (['8%'] if a.lod2 else [])):
            t = None if x in ('', 'full') else int(n * float(x[:-1]) / 100) if x.endswith('%') else int(float(x))
            out.append((i, t if t is not None and t < n else None))
        return out

    def reduced(i, t):
        """lod<i>.ply: the master reduced to t faces as the master was made (reduce.py, 12-19 user — in place of
        Blender's collapse with lod_weights.py's protection: triangles gathered where it bends, long along the grain
        where it does not, the +X half mirrored when the object is), then kept as the master is (post_mesh --guard:
        flat shells out, crossings untangled; 11-01 user) — its checks in the record, and how far it lies from the
        master (…ply.json 'deviation')."""
        run([PY, *M('reduce'), P('final.ply'), P(f'lod{i}.ply'), str(t), str(1.0 / solid_grid()), f'sym={mirror()}'], log)
        rr = json.load(open(P(f'lod{i}.ply') + '.json'))
        run([PY, *M('post_mesh'), '--guard', P(f'lod{i}.ply'), P(f'lod{i}.ply'), str(1.0 / solid_grid())], log)
        run([PY, *M('lod_weights'), 'deviation', P('final.ply'), P(f'lod{i}.ply'), '-', P(f'lod{i}_deviation.json'),
             str(mpu())], log)
        r_ = json.load(open(P(f'lod{i}.ply') + '.json'))
        r_['reduce'] = rr
        r_['deviation'] = json.load(open(P(f'lod{i}_deviation.json')))
        json.dump(r_, open(P(f'lod{i}.ply') + '.json', 'w'), indent=1)
        os.remove(P(f'lod{i}_deviation.json'))
        rec.setdefault('lods', {})[f'lod{i}'] = r_
        return P(f'lod{i}.ply')

    def bake():
        rails_ply = P('final_rails.ply') if os.path.exists(P('final_rails.ply')) else 'none'
        t0 = lod_levels()[0][1]
        run([PY, *M('bake'), P('raw.pt'), reduced(0, t0) if t0 else P('final.ply'), P('lod0.glb'), str(a.tex), rails_ply, '0'], log,
            env=dict({'MIRROR': str(mirror()), 'MPU': str(mpu()), 'NORMAL_HIGH': normal_high()},
                     **lines_env(), **tex_env(), **shape_env(), **master_env()))
        corrections()

    def corrections():
        """How far each stage moved the drawings to fit its own reading (11-01 user: every stage that reads the pictures
        through a camera — the rig, or a model's own — must read them alike; the moves pile up). With the drawings' projection
        the rig's, each is near none; large and of different directions per view, the projection does not fit. A record."""
        cc = {}
        if os.path.exists(P('integrate/integrate.json')):
            iv = json.load(open(P('integrate/integrate.json'))).get('views', {})
            cc['depth_fit_share'] = {v: {k: x.get('fit_share') for k, x in d.items()} for v, d in iv.items()}
        if os.path.exists(P(rec.get('views_dir', 'views') + '/pitch_fit.json')):
            cc['pitch'] = json.load(open(P(rec.get('views_dir', 'views') + '/pitch_fit.json')))
        if os.path.exists(P('projection.json')):
            # (11-01) the drawings' own projection by the first shape and whether the views were redrawn for the rig
            pj = json.load(open(P('projection.json')))
            cc['projection'] = {k: pj.get(k) for k in ('verdict_deg', 'why', 'redrawn', 'outline_iou_vs_first_shape') if k in pj}
        rec['camera_corrections'] = cc

    def normal_high():
        # the normal map's source: stage 6's moved copy when stage 6 ran after the QEM (11-02), else qem's
        return P('smooth6.ply') if os.path.exists(P('smooth6.ply')) else P('smooth.ply')

    def shape_env():
        # stage 6's moves for the colour volume to follow (bake.py follow; shape.pt's `source`)
        # (11-02: stage 6 after the QEM — its shape.pt is s6's while solidify's input is stage 5's)
        if not a.imported and os.path.exists(P('s6/shape.pt')):
            return {'SHAPE': P('s6/shape.pt')}
        mi = rec.get('mesh_in', '')
        return {'SHAPE': P(mi)} if mi.endswith('shape.pt') else {}

    def tex_env():
        # the drawings' detail on the texture (bake.py → texture_color.project); an imported glb has none — its
        # volume is its own colours
        if a.imported:
            # (11-23) with reference pictures: their cameras turned to the shape (ref_texture views)
            return {'VIEWS_DIR': P('ref/views_mesh')} if a.ref and os.path.isdir(P('ref/views_mesh')) else {}
        return {'VIEWS_DIR': P(rec.get('views_dir', 'views'))}

    def master_env():
        # (11-02 user) every level's texture read on the dense master (final.ply) through each texel's point on it
        # (bake.py HIGH → high_low.py)
        return {'HIGH': P('final.ply')}

    def lod():
        """LOD1 on (--lods): each cut from the master, its texture half the one before (at most 2048, at least 512), the
        railings on LOD1 only; a level the master has no more faces than is the master's."""
        rails_ply = P('final_rails.ply') if os.path.exists(P('final_rails.ply')) else 'none'
        levels = lod_levels()
        for f in lod_files(o, ('glb',)):                  # (a run before with more levels)
            if int(re.match(r'lod(\d+)', f).group(1)) >= len(levels):
                os.remove(P(f))
        for i, t in levels[1:]:
            tx, rl = min(2048, max(512, a.tex >> i)), rails_ply if i == 1 else 'none'
            run([PY, *M('bake'), P('raw.pt'), reduced(i, t) if t else P('final.ply'), P(f'lod{i}.glb'), str(tx), rl, '0'], log,
                env=dict({'MIRROR': str(mirror()), 'MPU': str(mpu()),
                          'NORMAL_HIGH': normal_high()}, **lines_env(), **tex_env(), **shape_env(), **master_env()))
        check()

    def sheet():
        # the shape against every view drawn on the sheet (the dropped ones too): IoU per view
        # (under the cameras the shape was made with; every view drawn on the sheet)
        allv = P(rec.get('views_dir', 'views'))
        drawn_all = json.load(open(os.path.join(P('views'), 'views.json')))['real']
        meta_t = json.load(open(os.path.join(allv, 'transforms.json')))
        files = [f['file_path'] for f in meta_t['frames']]
        drawn = [files.index(f) for f in drawn_all if f in files]
        run([PY, '-c', f'from image_to_3d.camera import cameras; cameras.check({P("dense.ply")!r}, {allv!r}, {P("camera_check.json")!r}, {drawn!r})'], log)
        rec['camera_check'] = json.load(open(P('camera_check.json')))
        # the shape against what the drawings established (10-25, camera/verify.py): structures kept, their
        # reprojection, contacts / mirror / pieces, the silhouette as auxiliary — a report, never a reason to stop
        try:
            sj = P('s0/structure.json') if os.path.exists(P('s0/structure.json')) else '-'
            run([PY, *M('verify'), P('dense.ply'), allv, sj, P('camera_check.json'), P('verify.json')], log)
            rec['verify'] = json.load(open(P('verify.json')))
        except (SystemExit, Exception) as e:
            rec['verify_error'] = str(e)[:300]
        run([PY, *M('review_stages'), o, P('summary.png')], log)
        shape_glb()

    def analysis():
        # the shape analysis (10-25 user: part of the run, not a button) — both groups of geometry metadata from the
        # final mesh, mass (volume, mass, centre of mass, inertia) and boundary (convex pieces, how far they stand from
        # the surface); the web page's 「형상 분석」 tab only shows them. ANA_DENSITY (kg/m³, default 1000)
        # (a failed analysis is recorded, not a failed run — the shape and the texture do not depend on it)
        try:
            run([PY, *M('shape_analysis'), o, '--density', os.environ.get('ANA_DENSITY', '1000')], log)
            rec.pop('analysis_error', None)
        except (SystemExit, Exception) as e:
            rec['analysis_error'] = str(e)[:300]
        check()

    def check():
        """The delivered glbs against each use's requirements (asset_check.py, 11-01 user) — recorded, never a failed run."""
        # (the record on disk first: the check reads the LODs' guard counts from it — inside the step it was the run
        # before's)
        json.dump(rec, open(rec_path, 'w'), indent=1, ensure_ascii=False)
        try:
            run([PY, *M('asset_check'), o], log)
            rec['asset_check'] = {k: v['verdict'] for k, v in json.load(open(P('asset_check.json')))['verdicts'].items()}
            rec.pop('asset_check_error', None)
        except (SystemExit, Exception) as e:
            rec['asset_check_error'] = str(e)[:300]

    def shape_glb():
        # the shape alone, to turn in 3D before the texture (10-20 user: the web page showed nothing until the bake):
        # final.ply with the railings and the thin lines, grey, in lod0.glb's frame — the generator's (−x, y, −z), what
        # o_voxel's to_glb (x, z, −y) and bake.py's ROT make — and in metres
        import numpy as np
        import trimesh
        flip, s = np.diag([-1.0, 1.0, -1.0, 1.0]), mpu()
        scene = trimesh.Scene()
        for name, f, rgba in (('surface', 'final.ply', [200, 200, 200, 255]), ('rails', 'final_rails.ply', [205, 208, 212, 255]),
                              ('lines', 'final_lines.ply', [150, 150, 150, 255])):
            if os.path.exists(P(f)):
                m = trimesh.load(P(f), force='mesh', process=False)
                m.apply_transform(flip)
                m.apply_scale(s)
                m.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
                    name=name, baseColorFactor=rgba, metallicFactor=0.0, roughnessFactor=0.7, doubleSided=True))
                scene.add_geometry(m, geom_name=name)
        scene.export(P('shape.glb'))
        glb_name.stamp(P('shape.glb'))                   # (12-13 user: the header names TrueShape3D)

    if a.vote_first:
        todo = [s_ for s_ in todo if s_ != 'project']
        if rec.get('views_dir') == 'views_proj':
            rec['views_dir'] = rec.get('views_drawn', 'views_fit')
        rec.pop('witness_dir', None)
        rec['vote_first'] = True
    for name in STEPS:
        if rec.get('views_dir') == 'views_proj' and STEPS.index(name) < STEPS.index('project') and name in todo:
            # (a rerun from before 'project': those steps read the views as drawn)
            rec['views_dir'] = rec.get('views_drawn', 'views_fit')
            rec.pop('witness_dir', None)
        if name == 'generate' and name in todo and 'parts' in todo and parts_needed() and not a.imported:
            start_sam3_server(log)                       # (11-28: read while the generator's steps run)
        step(name, locals()[name])
        if a.until and name == a.until:
            json.dump(rec, open(rec_path, 'w'), indent=1, ensure_ascii=False)
            print(f'[make_asset] stopped after {name} (--until)', flush=True)
            return
    drop_caches(log)
    if os.environ.get('POST_CLEAN', '1') == '1':
        rec['cleaned_mb'] = clean_intermediate(o)
    rec['total'] = round(sum(rec['steps'].values()), 1)
    json.dump(rec, open(rec_path, 'w'), indent=1, ensure_ascii=False)
    print(f'[make_asset] done in {rec["total"]} s → {o}', flush=True)


if __name__ == '__main__':
    main()
