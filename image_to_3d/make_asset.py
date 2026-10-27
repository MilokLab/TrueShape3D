"""One turnaround sheet → a game vessel asset, start to end (run with runtime/envs/main/bin/python).

usage: python -m image_to_3d.make_asset <sheet.png> <out_dir> --length <m> [--mirror 1|0] [--rails 1|0] [--quality low|high]
                     [--boxes boxes.json] [--from <step>] [--lod2] [--cameras fit|rig] [--lines 1|0] [--top 1|0]
                     [--flow evidence|stages]
  Any object: a vessel, a person, a vehicle, a prop — the options below are what differs.
  --length   the object's real size in metres along its LONGEST side (a vessel's length, a person's height): sets the
             physical sizes (railing tubes, thresholds) through metres-per-unit
  --mirror   1 (default): mirror-symmetric (vessels, vehicles, people) — the side no view saw copied from the side view;
             0 for anything lopsided
  --rails    0 (default) | 1: find and straighten railings (vessels with rails)
  --boxes    panel boxes by hand ({"front": [x0,y0,x1,y1], "side": [...], "side_flip": true, ...}) where panels.py
             cannot read the sheet's layout; otherwise panels.py decides and its preview is kept to be checked.
             With "files": {"front": "front.jpg", "side": "side.png", ...} each box is on that view's own picture
             (10-21 user: one picture per view instead of a sheet — the web page's multi-image input; <sheet.png>
             is then the first of them)
  --silhouette  0 (default) | 1 — EXPERIMENTAL (2026-10-01: its fill step put a wrong rectangular plate on a daysailer's
             mainsail and left specks): the model checked against the input pictures in the solidify step — carved where it
             leaves the drawn outline, filled in where the pictures show parts it dropped (solidify.py)
  --cameras  coherent (default): the drawn views' cameras fitted to each other (silhouette coherence, cameras.py) |
             shape: fitted to a shape made from the front alone | rig: the assumed rig (front, 90° side, eye level)
  --lines    1 (default): thin lines (wires, rigging) rebuilt at their real width where the views agree (lines.py)
  --top      1 (default): a plan view on the sheet given to the generator too (its camera fitted)
  --max-views  5 (default) | 2: 2 = the front and the side only, even from a turnaround sheet (comparisons)
  --select   0 (default): every drawn view goes to the generator | 1: camera and view hypotheses generated and checked
             against every drawn view by outline IoU, the best kept (2-view sheets: coherent and shape-fitted cameras;
             more views: all / front+side / all-but-worst). Off by default since 2026-10-05: outline IoU cannot judge
             structure (a biplane's occlusion-weighted result read "worse" by IoU, better in the pictures) and a
             view it drops bypasses the fusion's own turning down of a doubtful view
  --fuse     hull (default, 3 views or more): the views' features fused per voxel by who sees it (generate_mv.py
             FUSE=hull — the hull's occlusion weighting only, stage 1 since 10-14) | none: Pixal3D's plain mean
  --view-geo vggt (default) | mapanything | none: a 3D vision model reads the drawn views too — its cameras seed
             the fit and its own cross-view consistency is the second witness before a view is left out. Commercial-
             use weights only: VGGT-1B-Commercial (gated; until granted the step is skipped), MapAnything Apache
  --line-geo none (default) | vggt | mapanything: the lines' depth read from that 3D vision model's
             point maps (fitted to the shape) before the shape's own hits and the depth search (licences: geo_cameras.py)
  --flow     evidence (default, 10-26, docs/DESIGN_FLOW_1026.md): first pass → TripoSplat face patches per view (splat)
             → the integration layer, the one decision (integrate) → second pass on its structure and weights (regen);
             stages 2–6 and the structure stage skip themselves | stages: the path below as before
  --stages   1 (default): the structure first (DESIGN_structure_first.md, 10-14) — stage 0 without the small-angle
             silhouette fit (CAM_FIT=0: each view's own drawn tilt and its 1:3 quarter turn only), the depth witnesses
             (VGGT-1B-Commercial one view at a time, MapAnything, DA3, MoGe-2), the structure stage
             (struct_stage.py: the views' structures matched and placed on the shared axes, a view that disagrees with
             the others turned down in that place — FUSE_PARTS for every generation), then stages 2–6 between the
             generation and the post-process — parts (part_split.py), relations
             (relations.py, with the structure stage's frame and body line), the structure fixed and generated again (stage4_prep.py + generate_mv.py SS_COORDS /
             FUSE_PARTS), repairs (candidates.py + repair_merge.py), symmetry and primitives (stage6_shape.py — it
             decides the mirror from the drawings, 1:3, and replaces --mirror's box mirror downstream) | 0: off.
             Needs a turnaround sheet (3 drawn views or more); otherwise skipped with a note. Both qualities.
  --quality  low (default) | high — the generator's resolutions, every step the same at both (user, 10-15):
             low   Pixal3D's cascade: structure 32³ → shape 512 → shape 1536 where the token cap allows, else lower (--res)
             high  structure 64³ → shape 1024 on it at once → texture 1024
             Stages 1 and 4 make the shape only; the texture step textures the shape stage 4 kept, once.
  --seed     the generation seed (default: the generator's, with its 5-seed pick); given, the pick is off
  --from     restart at a step (panels, views, cameras, witness, struct, generate, parts, relations, stage4, texture,
             repair, shape, solidify, rails, qem, tubes, lines, bake, lod, sheet)

The WSL file cache is emptied before the heavy steps (generate, solidify, qem) and at the end: Windows cannot take
it back from WSL, and a game running beside would stutter.

Steps (each output in out_dir, timings in out_dir/make_asset.json):
  panels    panels.py: the views on the sheet (front, side with the nose LEFT for the 90° camera, rear, mirror side,
            plan); a sheet where the front or the side is not found stops here (no silent generation from the rest)
  views     image_to_3d/views/prepare_views.py: cut out (mask.py: alpha, else BiRefNet general), lines widened for the
            generator (recorded), framed for Pixal3D's cameras
  cameras   generate_mv.py on the front view alone (raw_front.pt) → cameras.py fits every other drawn view's camera
            to that shape → views_fit/ (used when it beats the rig)
  generate  image_to_3d/generation/generate_mv.py: Pixal3D on every drawn view (2 for a front + side sheet, 4–5 for a turnaround)
            at --quality (low: cascade, high: direct) — with stages 2–6 the shape only (s1/raw.pt, its latent kept),
            without them the decoded mesh + colour volume (raw.pt)
  parts · relations · stage4   stages 2–4 (part_split.py, relations.py, stage4_prep.py + generate_mv.py SS_COORDS)
  repair · shape   stages 5–6 (candidates.py + repair_merge.py, stage6_shape.py)
  solidify  solidify.py: the double skin made one closed surface from its distance field, +X half mirrored
  rails     simplify.py (GPU QEM proxy) → cull_hidden.py → rails.py (tube / slab test, straight paths) →
            cut_near.py: the railings found on the proxy taken out of the dense surface
  qem       Blender QEM to 400k faces, the closed surface kept closed (no hidden-face removal after it since 10-18: it
            opened holes in concave places once solidify.py made one closed skin)
  tubes     Blender: the straight railings built as tubes at physical size
  lines     lines.py: thin lines found in the pictures, placed in 3D where the views agree, the generator's swollen
            copies taken out (their attached ends kept), tubes at the pictures' width → final_lines.ply
  sheet     the drawn views, then each stage's shape (1, 4's regeneration, 5–6) and the final shape (lod0.glb, or
            final.ply before the texture) under the views' fitted cameras plus two oblique angles
            (output/review_stages.py) → summary.png
  texture   generate_mv.py TEX_FROM: the texture on the shape stage 4 kept → raw.pt with its colour volume
  bake      bake.py: texture 4096 from the colour volume (carried along stage 6's moves, widened) → lod0.glb
  lod       Blender QEM to 35 % → bake 2048 → lod1.glb (--lod2: 8 %, 1024, no railings → lod2.glb)
"""
import argparse
import json
import os
import shutil
import subprocess
import time

from image_to_3d import paths, step as M, step_env

HERE = os.path.dirname(os.path.abspath(__file__))
PY = paths.PY
GEO_PY = paths.GEO_PY       # VGGT / MapAnything (geo_cameras.py)
# the shape first (up to the review sheet), the texture last (user 10-18: two buttons in the web page — --until sheet,
# then --from texture). The texture reads stage 4's kept shape (raw.pt) and stages 5–6 read g2 / s1, s5: no step
# between needs the colour volume, so moving it changes no shape
# --flow evidence (default since 10-26, docs/DESIGN_FLOW_1026.md): generate → splat → integrate → regen, the integration
# the one decision; struct, parts, relations, stage4, repair and shape are the --flow stages path's and skip themselves
STEPS = ['panels', 'views', 'cameras', 'witness', 'struct', 'generate', 'splat', 'integrate', 'regen', 'parts', 'relations',
         'stage4', 'repair', 'shape', 'solidify', 'rails', 'qem', 'tubes', 'lines', 'sheet', 'analysis', 'texture', 'bake', 'lod']
MONO_PY = paths.MONO_PY     # DA3 / MoGe-2 (geo_witness.py)


winpath = paths.blender_path     # (a file as the Blender process reads it: a Windows path under WSL)


def weight_files():
    """The weight files each step's models read (10-19 optimisation: read into the page cache a step or two ahead —
    the loads were disk-bound after the cache drops, MapAnything 39 s, SAM 3 27 s, VGGT 10–25 s, Pixal3D 13–20 s a run)."""
    import glob
    H = paths.hf_hub_cache()
    hf = lambda m, f: sorted(glob.glob(f'{H}/models--{m}/snapshots/*/{f}'))[:1]
    nat = lambda *n: [f'{paths.P3D_WEIGHTS}/ckpts_native/{x}.safetensors' for x in n]
    dino = glob.glob(f'{paths.DINO}/*.safetensors')
    shape = nat('slat_flow_img2shape_dit_1_3B_512_bf16_mv', 'slat_flow_img2shape_dit_1_3B_1024_bf16_mv', 'shape_dec_next_dc_f16c32_fp16')
    return {
        'witness': hf('facebook--VGGT-1B-Commercial', 'model.safetensors') + hf('facebook--map-anything-apache', 'model.safetensors')
        + hf('depth-anything--DA3-BASE', 'model.safetensors')
        + hf('Ruicheng--moge-2-vitl-normal', 'model.pt'),
        'generate': nat('ss_flow_img_dit_1_3B_64_bf16_mv') + [f'{paths.P3D_WEIGHTS}/ckpts/ss_dec_conv3d_16l8_fp16.safetensors'] + shape + dino,
        'parts': hf('facebook--sam3', 'model.safetensors'),
        'stage4': shape + dino,
        'texture': nat('slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv', 'tex_dec_next_dc_f16c32_fp16', 'shape_dec_next_dc_f16c32_fp16') + dino,
        'splat': sorted(f for f in glob.glob(f'{paths.TRIPOSPLAT}/ckpts/*/*') if os.path.isfile(f)),
    }


_PREFETCHED = set()
PREFETCH_AT = {'cameras': 'witness', 'qem': 'texture', 'generate': 'splat'}     # step running → the step whose weights are read meanwhile
# (10-27) the read waits for this line in the log: TripoSplat's weights only once the first pass has loaded its last model,
# so the read falls in its sampling, not beside its own loads (the TripoSplat load was 24–30 s from the disk)
PREFETCH_WAIT = {'generate': '[load] slat_flow_img2shape_dit_1_3B_1024'}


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


def run(cmd, log, env=None, nice=True):
    e = paths.ld_path(step_env(dict(os.environ, **(env or {}))))
    full = (['nice', '-n', '10'] if nice else []) + cmd
    e['RUN_T0'] = repr(time.time())
    t_ = time.time()
    served = bool(_SERVER) and cmd[0] == PY and len(cmd) > 2 and cmd[1] == '-m' and _SERVER['proc'].poll() is None
    with open(log, 'a') as f:
        f.write('\n$ ' + ('(served) ' if served else '') + ' '.join(full) + '\n')
        f.flush()
        if served:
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


def gpu_used_mib():
    """The GPU's memory in use now, the whole device (the desktop's share in it) — nvidia-smi; -1 if it cannot say."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out.split()[0])
    except Exception:
        return -1


class Meter:
    """One step's peaks, sampled every 0.5 s while it runs (measurements for the hardware targets, user 10-15: VRAM
    6 GB or less, 7 at most; RAM 16 / 32 GB): the GPU's memory in use (the device, with its value before the step kept
    as the baseline — the desktop's share) and the RAM of this process and every process it started (psutil; Windows
    Blender's RAM is not seen, its GPU memory is)."""

    def __init__(self):
        import threading
        import psutil
        self.base = gpu_used_mib()
        self.vram, self.ram, self.on = self.base, 0, True
        self.cpu_peak = 0.0                                 # cores busy at once (sum of the processes' shares)
        self.t0, self.c0 = time.time(), self._cpu_s(psutil.Process())
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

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
            self.vram = max(self.vram, gpu_used_mib())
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
        cpu_s = self._cpu_s(psutil.Process()) - self.c0
        wall = max(time.time() - self.t0, 1e-6)
        return dict(vramPeakMiB=self.vram, vramBeforeMiB=self.base, ramPeakGB=round(self.ram / 1e9, 2),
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
    ap.add_argument('--lod2', action='store_true')
    ap.add_argument('--silhouette', type=int, default=0)
    ap.add_argument('--cameras', default='coherent', choices=['coherent', 'shape', 'rig'])
    ap.add_argument('--lines', type=int, default=1)
    ap.add_argument('--top', type=int, default=1)
    ap.add_argument('--max-views', dest='max_views', type=int, default=5)
    ap.add_argument('--select', type=int, default=0)
    ap.add_argument('--until', default=None, help='stop after this step')
    ap.add_argument('--view-geo', dest='view_geo', default='vggt', choices=['none', 'vggt', 'mapanything'])
    ap.add_argument('--line-geo', dest='line_geo', default='none', choices=['none', 'vggt', 'mapanything'])
    ap.add_argument('--stages', type=int, default=1)
    ap.add_argument('--flow', default='evidence', choices=['evidence', 'stages'],
                    help='evidence (10-26): TripoSplat face patches weighed once by the integration layer; stages: the '
                         'stage 2–6 path before it')
    ap.add_argument('--quality', default='low', choices=['low', 'high'])
    ap.add_argument('--seed', type=int, default=None)
    a = ap.parse_args()
    o = os.path.abspath(a.out)
    os.makedirs(o, exist_ok=True)
    log = os.path.join(o, 'make_asset.log')
    rec_path = os.path.join(o, 'make_asset.json')
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) and a.start != 'panels' else {'sheet': a.sheet, 'length': a.length, 'steps': {}}
    P = lambda name: os.path.join(o, name)
    todo = STEPS[STEPS.index(a.start):]
    rec['quality'] = a.quality

    wf = weight_files()
    start_server(log)

    def step(name, fn):
        if name not in todo:
            return
        # (10-19: no drop before generate / stage4 any more — their weights are read in ahead, see prefetch)
        # (10-27: none before splat any more — the first pass's weights stay for stage 4's second pass, TripoSplat's
        # are read in during the first pass)
        if name in ('cameras', 'solidify', 'qem'):
            drop_caches(log)
        # read ahead only where the disk is otherwise idle (10-19, measured on the green owl: the disk is what the
        # loads wait on, so reading ahead beside another step's own loads only moved the wait — the views step 17 →
        # 53 s, the witnesses 168 → 224 s): the witnesses' weights while the cameras step computes (VGGT's load 25 →
        # 10 s, MapAnything's 39 → 25 s), the texture's while Blender decimates (texture 54 → 41 s)
        if name in PREFETCH_AT and PREFETCH_AT[name] in todo:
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
        print(f'[make_asset] {name} {rec["steps"][name]} s · VRAM peak {pk["vramPeakMiB"]} MiB (before {pk["vramBeforeMiB"]}) · '
              f'RAM peak {pk["ramPeakGB"]} GB · CPU {pk["cpuSeconds"]} s, {pk["cpuCoresMean"]} cores mean / {pk["cpuCoresPeak"]} peak',
              flush=True)

    def panels():
        if a.boxes:
            b = json.load(open(a.boxes))
            json.dump({'views': {k: b[k] for k in ('front', 'side', 'rear', 'side_mirror', 'top') if k in b},
                       'side_flip': b.get('side_flip', False), 'mirror_flip': b.get('mirror_flip', False), 'by_hand': True,
                       **({'top_rot': int(b['top_rot'])} if b.get('top_rot') is not None else {}),
                       **({'files': b['files']} if b.get('files') else {})},
                      open(P('panels.json'), 'w'), indent=1)
        else:
            run([PY, *M('panels'), a.sheet, P('panels.json'), P('panels.png')], log, env={'DEPTH_CACHE': P('depth_cache')})

    def views():
        pj = json.load(open(P('panels.json')))
        v = pj['views']
        if pj.get('problem') or 'front' not in v:
            # no silent generation from what is left (2026-10-04: a dropped view gave a canopy without its pilot) — a
            # panel the sheet has but the detection lost stops the run; the front alone is a run of its own (10-16:
            # one picture in, the rest is the generator's; the side was required until then)
            raise SystemExit(f'panels: {pj.get("problem", "front view missing")} — see {P("panels.png")}')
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
        if os.path.isdir(P('views')):
            shutil.rmtree(P('views'))
        run([PY, *M('prepare_views'), a.sheet, P('views')] + args, log,
            env={'FILL_SCALE': os.environ.get('FILL_SCALE', str(rec.get('fill_scale', 1.0))), 'MASK_CACHE': P('mask_cache')})
        rec['views_dir'] = 'views'

    def n_real(vdir):
        return len(json.load(open(os.path.join(vdir, 'views.json')))['real'])

    def cameras():
        """Where each drawn view was drawn from (cameras.py). coherent (default): the views fitted to each other by
        silhouette coherence — no generated shape involved; a 3D vision model (--view-geo) seeds the angles and is
        the second witness before a view is left out. shape: fitted to a shape made from the front alone (its depth
        is the generator's guess — a da Vinci glider's side view was left out against it). rig: the assumed rig."""
        rec['views_dir'] = 'views'
        if a.cameras == 'rig' or n_real(P('views')) < 2:
            return
        env = {}
        if json.load(open(P('panels.json'))).get('top_rot') is not None:
            env['CAM_FIXED'] = 'view04_top.png'
        # (10-26 user: VGGT for depth only — its cameras are used nowhere) the 3D vision model's camera reading that
        # seeded the small-turn fit (--stages 0) was taken out; --view-geo is kept as an argument and ignored
        if a.cameras == 'shape':
            if not os.path.exists(P('raw_front.pt')) or a.start == 'cameras':
                run([PY, *M('generate_mv'), P('gen_front'), P('views')], log,
                    env={'RES': str(a.res), 'NUM_VIEWS': '1', 'POST': '0', 'TEX': '0', 'SAVE_RAW': P('raw_front.pt')}, nice=True)
            run([PY, *M('cameras'), 'fit', P('raw_front.pt'), P('views'), P('views_fit')], log, env=env)
            fitd = json.load(open(P('views_fit/camera_fit.json')))
            changed = any(r['iou_fit'] - r['iou_rig'] > 0.005 or not r['agrees'] for r in fitd.values())
        else:
            if a.stages:
                env['CAM_FIT'] = '0'                     # structure first: no small-angle silhouette fit
            run([PY, *M('cameras'), 'coherent', P('views'), P('views_fit')], log, env=env)
            fitd = json.load(open(P('views_fit/camera_fit.json')))
            changed = (a.stages or fitd['coherence_fit'] - fitd['coherence_rig'] > 0.002
                       or not all(r['agrees'] for r in fitd['views'].values()))
        rec['camera_fit'] = fitd
        if changed:
            rec['views_dir'] = 'views_fit'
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
        """The cameras for the views framed again (the size decision): with no small-turn fit (stages on, CAM_FIT=0)
        each camera is the rig turned by its 1:3 quarter turn and its drawn tilt — rotations the object's size in the
        frame does not change — so the cameras chosen are put on the new pictures as they are (10-18 optimisation: the
        3D vision model and the 1:3 judgement ran again for nothing, ~3 min on the owl). Otherwise the cameras again."""
        fit = P('views_fit')
        if not (a.stages and a.cameras == 'coherent' and was_fit and os.path.exists(os.path.join(fit, 'transforms.json'))):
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
        return e

    def stages_on():
        """Stages 2–6 run when asked for, whatever the number of drawn views (10-15, 1–4 view inputs: before, 3 or more).
        Each judgment abstains where its views are missing — the structure stage without the side or an end view, the
        1:3 votes without two other views — so fewer views mean fewer corrections, not wrong ones."""
        if not a.stages:
            return False
        vd = P(rec.get('views_dir', 'views'))
        n = len(json.load(open(os.path.join(vd, 'views.json')))['real'])
        if n < 1:
            rec['stages_note'] = f'stages 2–6 skipped: {n} drawn views'
            return False
        return True

    def gen_raw(vd, n, out_pt, extra=None):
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
            try:
                run([PY, *M('generate_mv'), P('gen'), vd], log,
                    env=dict({'RES': str(a.res), 'NUM_VIEWS': str(n), 'POST': '0', 'SAVE_RAW': out_pt},
                             **({'FUSE': a.fuse} if a.fuse != 'none' and n > 2 else {}), **gen_env(), **(extra or {})), nice=True)
                return vd
            except SystemExit:
                if 'out of memory' not in open(log, encoding='utf-8', errors='replace').read()[-3000:] or fill == fills[-1]:
                    raise

    def subset_dir(vd, keep, name):
        """A copy of views dir vd whose generator list is `keep` (front first), the others left after it."""
        d = P(name)
        if os.path.isdir(d):
            shutil.rmtree(d)
        shutil.copytree(vd, d)
        meta_t = json.load(open(os.path.join(d, 'transforms.json')))
        meta_t['frames'] = sorted(meta_t['frames'], key=lambda f: (keep.index(f['file_path']) if f['file_path'] in keep else 99))
        json.dump(meta_t, open(os.path.join(d, 'transforms.json'), 'w'), indent=1)
        vj = json.load(open(os.path.join(d, 'views.json')))
        vj['real'] = list(keep)
        json.dump(vj, open(os.path.join(d, 'views.json'), 'w'), indent=1)
        return d

    def generate():
        """Pixal3D on the drawn views. Which cameras the pictures were drawn from, and which pictures to give it, are
        hypotheses: each candidate (cameras, views) is generated and checked against EVERY drawn view under its own
        cameras (silhouette IoU, the main view counted twice); the (cameras, shape) pair that explains the pictures
        best is kept — analysis by synthesis. Candidates (--select 1, default):
          coherent/all          the views' cameras fitted to each other (cameras step)
          shape/all             cameras fitted to a shape from the front alone (2 drawn views only: 2 more runs)
          coherent/front_side   only the front and the side (more than 2 drawn views)
          coherent/without_X    all but the view that carves the front's outline most (more than 3 drawn views)
        (2026-10-04: a paraglider fitted best with the shape-fitted cameras, a da Vinci glider lost its side view with
        them; a shuttle's rear view cut its front fit from 0.79 to 0.45 while a biplane gained with all four views.)"""
        vd = P(rec.get('views_dir', 'views'))
        real = json.load(open(os.path.join(vd, 'views.json')))['real']
        if stages_on() and a.flow == 'evidence':
            # the first pass (10-26): the shape only, one seed (no pick — a decision of its own), no structure-stage
            # weights; the integration's evidence is measured on it and decides the second pass
            os.makedirs(P('s1'), exist_ok=True)
            gen_raw(vd, len(real), P('s1/raw.pt'), extra={'TEX': '0', 'SEED_PICK': '1', 'FUSE_VIS': '1',
                                                          'BALLOT_PNG': P('ballot.png'), 'SAVE_FEAT': P('s1/feat.npz')})
            shutil.copy2(P('s1/raw.pt'), P('raw.pt'))
            return
        if stages_on():
            # stage 1: the shape and its fused features for stage 2
            os.makedirs(P('s1'), exist_ok=True)
            gen_raw(vd, len(real), P('s1/raw.pt'), extra=dict({'SAVE_FEAT': P('s1/feat.npz'), 'TEX': '0'}, **s_fuse()))
            shutil.copy2(P('s1/raw.pt'), P('raw.pt'))
            return
        if not a.select or a.cameras == 'rig':
            gen_raw(vd, len(real), P('raw.pt'))
            return
        import importlib.util
        import numpy as np
        spec = importlib.util.spec_from_file_location('cameras_mod', os.path.join(HERE, 'camera', 'cameras.py'))
        C = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(C)
        drawn_all = json.load(open(os.path.join(P('views'), 'views.json')))['real']
        cands = [('coherent_all', vd, real)]
        if len(drawn_all) == 2:
            # the shape-fitted cameras: a shape from the front alone, the side fitted to it
            gen_raw(P('views'), 1, P('raw_front.pt'))
            run([PY, *M('cameras'), 'fit', P('raw_front.pt'), P('views'), P('views_shape')], log)
            cands.append(('shape_all', P('views_shape'), json.load(open(P('views_shape/views.json')))['real']))
        # the front and the side by their rig files (prepare_views: view00 front, view01 the 90° side), not by their
        # place in the list (10-18: real[:2] was a front + rear on a sheet without a side)
        pair = [f for f in ('view00_azim000.png', 'view01_azim090.png') if f in real]
        if len(real) > 2:
            if len(pair) == 2:
                cands.append(('coherent_front_side', subset_dir(vd, pair, 'views_front_side'), pair))
            if len(real) > 3 and pair and pair[0] == 'view00_azim000.png':
                try:
                    meta_c, views_c = C.load_views(vd)
                    files_c = [f['file_path'] for f in meta_c['frames']]
                    Hh = C.Hull(views_c)
                    cams_c = {i: np.array(v['frame']['transform_matrix']) for i, v in enumerate(views_c)}
                    base_ids = [files_c.index(f) for f in pair]
                    base = Hh.coherence(cams_c, base_ids)[1][0]
                    drops = {f: base - Hh.coherence(cams_c, base_ids + [files_c.index(f)])[1][0] for f in real if f not in pair}
                    worst = max(drops, key=drops.get)
                    rec['view_drops'] = {k: round(float(v), 4) for k, v in drops.items()}
                    keep = [f for f in real if f != worst]
                    cands.append(('coherent_without_' + worst[:-4], subset_dir(vd, keep, 'views_without_worst'), keep))
                except Exception as e:
                    rec['view_drops_error'] = str(e)[:200]
                import torch
                Hh = None
                torch.cuda.empty_cache()
        scores = {}
        for name, d, keep in cands:
            raw = P(f'raw_{name}.pt')
            gen_raw(d, len(keep), raw)
            meta_d = json.load(open(os.path.join(d, 'transforms.json')))
            files_d = [f['file_path'] for f in meta_d['frames']]
            ids = [files_d.index(f) for f in drawn_all if f in files_d]
            res = C.check(raw, d, None, ids)
            ious = [r['iou'] for r in res]
            scores[name] = dict(views=keep, cameras=os.path.basename(d), iou={r['view']: r['iou'] for r in res},
                                score=round(float((2 * ious[0] + sum(ious[1:])) / (len(ious) + 1)), 4))
            print(f'[make_asset] candidate {name}: IoU per drawn view {scores[name]["iou"]} → {scores[name]["score"]}', flush=True)
        best = max(scores, key=lambda k: scores[k]['score'])
        rec['view_selection'] = dict(candidates=scores, chosen=best)
        shutil.copy2(P(f'raw_{best}.pt'), P('raw.pt'))
        rec['views_dir'] = scores[best]['cameras']
        print(f'[make_asset] chosen: {best} (cameras {scores[best]["cameras"]}, views {scores[best]["views"]})', flush=True)

    def VD():
        return P(rec.get('views_dir', 'views'))

    def s_fuse(*extra):
        """FUSE_PARTS: the structure stage's turned-down places (+ stage 4's part weights and the close-up comparison's
        view trust when given)."""
        fs = [f for f in list(extra) + [P('s0/s_fuse.npz')] if f and os.path.exists(f)]
        return {'FUSE_PARTS': ','.join(fs)} if fs else {}

    def struct():
        """Stage S: the views' structures matched and laid on the shared axes (struct_stage.py) — before generating."""
        if not stages_on():
            return
        run([PY, *M('struct_stage'), VD(), P('witness'), P('s0')], log)
        rec['structure'] = {k: v for k, v in json.load(open(P('s0/structure.json'))).items() if k in ('checks', 'turned_down', 'notes')}

    def parts():
        """Stage 2: parts as labels on the stage-1 shape (part_split.py; SAM 3's part instances cached per object)."""
        if not stages_on():
            return
        if a.flow == 'evidence':
            # (10-26) the parts of the shape stage 4 kept — the working units of stage 5
            d = P(rec.get('regen_used', 's1'))
            run([PY, *M('part_split'), os.path.join(d, 'raw.pt'), os.path.join(d, 'feat.npz'), VD(), d, P('sam3_parts.npz')],
                log, env={'HF_HUB_OFFLINE': '1'})
            return
        run([PY, *M('part_split'), P('s1/raw.pt'), P('s1/feat.npz'), VD(), P('s1'), P('sam3_parts.npz')], log,
            env={'HF_HUB_OFFLINE': '1'})

    def witness():
        """Stage 3's depth witnesses on the drawn views (CPU for VGGT — one view at a time; the others on the GPU,
        one model at a time): VGGT-1B-Commercial, MapAnything, DA3, MoGe-2 (10-26: DA3 mono out)."""
        if not stages_on():
            return
        w = P('witness')
        os.makedirs(os.path.join(w, 'single'), exist_ok=True)
        todo_ = [f for f in json.load(open(os.path.join(VD(), 'views.json')))['real']
                 if not os.path.exists(os.path.join(w, 'single', f[:-4] + '_geo.npz'))]
        vggt, err = None, []
        if todo_:
            # each view on its own (as before), the model loaded once for all of them
            cmd = [GEO_PY, *M('geo_cameras'), 'vggt', VD(), '--each', os.path.join(w, 'single')] + todo_
            genv = {'DEVICE': os.environ.get('GEO_DEVICE', 'cpu')}
            import psutil
            # (10-27 optimisation) VGGT on the CPU beside the GPU witnesses — only with WITNESS_OVERLAP_GB (32) of RAM
            # or more (VGGT ~5 GB beside a GPU model's process; a 16 GB machine runs them one after another as before)
            if genv['DEVICE'] == 'cpu' and psutil.virtual_memory().total >= float(os.environ.get('WITNESS_OVERLAP_GB', 32)) * 2 ** 30 * 0.97:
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
        # the models of one environment in one process, one after another (one on the GPU at a time)
        # (10-16, the front alone: DA3's multi-view pose alignment has nothing to align and raised) the multi-view
        # witnesses need two drawn views; one witness failing leaves the others — they vote, they do not decide
        n_v = len(json.load(open(os.path.join(VD(), 'views.json')))['real'])
        for py, models in ((GEO_PY, ('mapanything',)), (MONO_PY, ('da3', 'moge2'))):
            todo_ = [m for m in models if not os.path.isdir(os.path.join(w, 'w_' + m)) and (n_v >= 2 or m not in ('mapanything', 'da3'))]
            # (10-19: the models of one environment in one process saved ~10 s but DA3 mono after DA3 in the same
            # process read depths up to 3e-4 apart — the GPU's order of work; one process each keeps runs reproducible)
            for m in todo_:
                try:
                    run([py, *M('geo_witness'), m, VD(), os.path.join(w, 'w_{model}')], log)
                except SystemExit as e:
                    rec.setdefault('witness_failed', {})[m] = str(e)[:200]
                    print(f'[make_asset] witness {m} failed — left out ({str(e)[:100]})', flush=True)
        if vggt is not None:
            vggt.join()
            if err:
                raise err[0]

    def splat():
        """(--flow evidence) One TripoSplat 3DGS per drawn view, its view-facing patch as a depth map on that view's
        picture (evidence/splat.py) — evidence only."""
        if not stages_on() or a.flow != 'evidence':
            return
        run([PY, *M('splat'), VD(), P('splat')], log)

    def integrate():
        """(--flow evidence) The one decision: each view's patch against the first pass in that view's camera, weighed
        once into the structure and the weights the second pass takes (evidence/integrate.py)."""
        if not stages_on() or a.flow != 'evidence':
            return
        run([PY, *M('integrate'), VD(), P('splat'), P('witness'), P('s1/raw.pt'), P('integrate'), P('s0/s_fuse.npz')], log)
        rec['integrate'] = {k: v for k, v in json.load(open(P('integrate/integrate.json'))).items() if k != 'views'}

    def regen():
        """(--flow evidence) The second pass on the integration's structure and weights — only when it changed
        anything; otherwise the first pass is kept as it is."""
        if not stages_on() or a.flow != 'evidence':
            return
        if not json.load(open(P('integrate/integrate.json'))).get('changed'):
            rec['regen_used'] = 's1'
            if os.path.isdir(P('g2')):
                shutil.rmtree(P('g2'))               # (a second pass from an earlier run would read as this one's)
            shutil.copy2(P('s1/raw.pt'), P('raw.pt'))
            print('[make_asset] integration changed nothing — the first pass kept', flush=True)
            return
        os.makedirs(P('g2'), exist_ok=True)
        real = json.load(open(os.path.join(VD(), 'views.json')))['real']
        extra = {'SS_COORDS': P('integrate/structure.npz'), 'TEX': '0', 'FUSE_VIS': '1', 'SAVE_FEAT': P('g2/feat.npz')}
        if os.path.exists(P('integrate/fuse.npz')):
            extra['FUSE_PARTS'] = P('integrate/fuse.npz')
        gen_raw(VD(), len(real), P('g2/raw.pt'), extra=extra)
        shutil.copy2(P('g2/raw.pt'), P('raw.pt'))
        rec['regen_used'] = 'g2'

    def relations():
        """Stage 3: relations against the drawn views (witness votes, parts re-organised, place checks, frame and
        body line)."""
        if not stages_on():
            return
        if a.flow == 'evidence':
            d = rec.get('regen_used', 's1')
            run([PY, *M('relations'), P(d), VD(), P('witness'), P('sam3_parts.npz'), P('g2s3' if d == 'g2' else 's3')], log,
                env={'REL_STRUCT': P('s0/structure.json')})
            return
        run([PY, *M('relations'), P('s1'), VD(), P('witness'), P('sam3_parts.npz'), P('s3')], log,
            env={'REL_STRUCT': P('s0/structure.json')})

    def stage4():
        """Stage 4: the 32³ structure fixed from the relations and the shape generated again on it, each part's
        cells conditioned by the views that see it; then stages 2 and 3 again on the new shape."""
        if not stages_on() or a.flow == 'evidence':
            return
        run([PY, *M('stage4_prep'), P('s1'), P('s3'), VD(), P('sam3_parts.npz'), P('s4')], log)
        # the close-up comparison's view trust per place (one view alone not holding what two others hold)
        run([PY, *M('zoom_check'), 'fuse', P('s1/raw.pt'), VD(), P('s4/z_fuse.npz')], log)
        os.makedirs(P('g2'), exist_ok=True)
        real = json.load(open(os.path.join(VD(), 'views.json')))['real']
        gen_raw(VD(), len(real), P('g2/raw.pt'), extra=dict({'SS_COORDS': P('s4/structure_fixed.npz'), 'SAVE_FEAT': P('g2/feat.npz'), 'TEX': '0'},
                                                             **s_fuse(P('s4/parts_fuse.npz'), P('s4/z_fuse.npz'))))
        run([PY, *M('part_split'), P('g2/raw.pt'), P('g2/feat.npz'), VD(), P('g2'), P('sam3_parts.npz')], log,
            env={'HF_HUB_OFFLINE': '1'})
        run([PY, *M('relations'), P('g2'), VD(), P('witness'), P('sam3_parts.npz'), P('g2s3')], log,
            env={'REL_STRUCT': P('s0/structure.json')})
        # (10-06 plan 4-3, audit #14) the new shape is kept only when the close-up comparison does not get worse
        sc = {}
        for k_ in ('s1', 'g2'):
            run([PY, *M('zoom_check'), 'score', P(f'{k_}/raw.pt'), VD(), P(f'{k_}/zoom_score.json')], log)
            sc[k_] = json.load(open(P(f'{k_}/zoom_score.json')))['total']
        rec['stage4_accept'] = dict(score=sc, used='g2' if sc['g2'] >= sc['s1'] - 0.005 else 's1')
        print(f'[make_asset] stage 4 re-measured: stage 1 {sc["s1"]}, regenerated {sc["g2"]} → {rec["stage4_accept"]["used"]}', flush=True)
        shutil.copy2(P(f'{rec["stage4_accept"]["used"]}/raw.pt'), P('raw.pt'))

    def texture():
        """The texture once, on the shape stage 4 kept (stages 1 and 4 make the shape only): Pixal3D's 1024 texture flow
        on that shape's saved latent, the views fused as for that shape → raw.pt gets the colour / metallic / roughness
        volume bake.py samples onto the finished mesh (stages 5–6 and the post-process change the mesh, not the volume)."""
        if not stages_on():
            return
        if a.flow == 'evidence':
            # the texture fused as the kept shape was: the integration's weights when its second pass is kept
            use = rec.get('regen_used', 's1')
            fz = {'FUSE_PARTS': P('integrate/fuse.npz')} if use == 'g2' and os.path.exists(P('integrate/fuse.npz')) else {}
        else:
            use = (rec.get('stage4_accept') or {}).get('used', 'g2')
            fz = s_fuse(P('s4/parts_fuse.npz'), P('s4/z_fuse.npz')) if use == 'g2' else s_fuse()
        real = json.load(open(os.path.join(VD(), 'views.json')))['real']
        # not gen_raw: its out-of-memory retry reframes the views, which a texture on a shape already made cannot follow.
        # On "out of memory" (10-16 owl: the texture decoder started with 6.85 GB reserved — the shape decode's — and the
        # 8 GB card had nothing left) once more with the decoders in pieces (DEC_CHUNK, decoder_chunks.py: a lower peak)
        env_t = dict({'NUM_VIEWS': str(len(real)), 'POST': '0', 'SAVE_RAW': P('raw.pt'), 'TEX_FROM': P('raw.pt')},
                     **({'FUSE': a.fuse} if a.fuse != 'none' and len(real) > 2 else {}), **gen_env(), **fz)
        try:
            run([PY, *M('generate_mv'), P('gen_tex'), VD()], log, env=env_t, nice=True)
        except SystemExit:
            if 'out of memory' not in open(log, encoding='utf-8', errors='replace').read()[-4000:] or env_t.get('DEC_CHUNK') == '1':
                raise
            drop_caches(log)
            with open(log, 'a') as f:
                f.write('\n[make_asset] texture out of GPU memory — again with the decoders in pieces (DEC_CHUNK=1)\n')
            print('[make_asset] texture out of GPU memory — again with the decoders in pieces', flush=True)
            rec['texture_dec_chunk'] = True
            run([PY, *M('generate_mv'), P('gen_tex'), VD()], log, env=dict(env_t, DEC_CHUNK='1'), nice=True)

    def repair():
        """Stage 5: repair candidates (duplicates by geometry + the drawings' votes, loose pieces) and the repairs."""
        if not stages_on():
            return
        if a.flow == 'evidence':
            # stage 5 = the detail (10-26, docs/DESIGN_PLAN_1026.md §4): repairs (doubled plates, loose pieces, members) and
            # plates re-made (stage6_shape's primitives, face-on cut, hidden plates) — each kept on its own evidence, the
            # close-up comparison a tool only (ZC_ACCEPT=evidence)
            use = rec.get('regen_used', 's1')
            s2_, s3_ = (P('g2'), P('g2s3')) if use == 'g2' else (P('s1'), P('s3'))
            ev = {'ZC_ACCEPT': 'evidence'}
            run([PY, *M('candidates'), s2_, s3_, VD(), P('s5')], log, env=ev)
            run([PY, *M('repair_merge'), s2_, s3_, VD(), P('s5/candidates.json'), P('s5')], log, env=ev)
            # (10-26) 'hidden plate' left out: it took away plates no view sees — not seen is not absent; it left the
            # shuttle's underside ragged
            run([PY, *M('stage6_shape'), P('s5'), VD(), P('s5d')], log, env=dict(ev, ST_SKIP='pair,centre,height,whole,hidden'))
            return
        use = (rec.get('stage4_accept') or {}).get('used', 'g2')
        s2_, s3_ = (P('g2'), P('g2s3')) if use == 'g2' else (P('s1'), P('s3'))
        run([PY, *M('candidates'), s2_, s3_, VD(), P('s5')], log)
        run([PY, *M('repair_merge'), s2_, s3_, VD(), P('s5/candidates.json'), P('s5')], log)

    def shape():
        """Stage 6: symmetry from the drawings (1:3), primitives, the mirror — the post-process's box mirror off."""
        if not stages_on():
            return
        if a.flow == 'evidence':
            # stage 6 = the check and alignment: pairs, centre parts, structure heights, mirror — on stage 5's shape
            src = P('s5x')
            os.makedirs(src, exist_ok=True)
            for a_, b_ in (('s5d/shape.pt', 'merged.pt'), ('s5d/shape_parts.npz', 'merged_parts.npz'), ('s5/relations.json', 'relations.json')):
                shutil.copy2(P(a_), os.path.join(src, b_))
            run([PY, *M('stage6_shape'), src, VD(), P('s6')], log,
                env={'ZC_ACCEPT': 'evidence', 'ST_SKIP': 'primitive,face-on,hidden'})
            rec['stage6'] = json.load(open(P('s6/shape.json')))
            rec['mesh_in'] = 's6/shape.pt'
            return
        run([PY, *M('stage6_shape'), P('s5'), VD(), P('s6')], log)
        rec['stage6'] = json.load(open(P('s6/shape.json')))
        rec['mesh_in'] = 's6/shape.pt'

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
        return a.post_res or max(768, round(0.75 * shape_res()))

    def solidify():
        mpu()
        # the slab thickness 0.75 voxel of the shape's grid, at least of the 1024 one, whatever the solidify grid (in its
        # own voxels 0.75 · grid / ref): at 768 with 0.75 of its own voxels the surface stood 0.26 voxel out all round
        ref = max(1024, shape_res())
        g = solid_grid()
        run([PY, *M('solidify'), P(rec.get('mesh_in', 'raw.pt')), P('dense.ply'), str(g), f'{0.75 * g / ref:.4f}'], log,
            env=dict({'VIEWS': P(rec.get('views_dir', 'views'))} if a.silhouette else {}, MIRROR=str(mirror())))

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
        # the faces no outside view sees are kept (10-18). cull_hidden.py was made for the generator's double skin (an
        # inner sheet behind every wall); solidify.py makes one closed surface first, so what it took away were real
        # outer faces in concave places (between a wing and the body) — 66,910 open edges on the green owl, the holes
        # the user saw on owls and shuttles. 400k (the old 600k less what the culling took) keeps the final size
        # (10-20) the face budget with the shape's resolution — the surface's faces grow with its square — never under 400k
        # the target from the error it leaves (10-21 user; qem_search.py): the smallest that keeps the surface within
        # the tolerances, Blender probes on dense_nr.ply — the chosen probe's mesh is qem.ply (QEM_PROBE=gpu: GPU
        # probes, then Blender's result measured and the target raised ×1.25, at most 3 times, where it fails).
        # QEM_FACES=<n>: the fixed target as before (it was 400k × (res / 1024)²)
        dynamic = not os.environ.get('QEM_FACES')
        voxel = 1.0 / solid_grid()
        sr = None
        if dynamic:
            run([PY, *M('qem_search'), 'search', P('dense_nr.ply'), P('qem_search.json'), str(voxel)], log,
                env={'QEM_SYM': str(mirror()), 'QEM_DIR': P('qem_probes')})
            sr = json.load(open(P('qem_search.json')))
            target = str(sr['target'])
        else:
            target = os.environ['QEM_FACES']
        src = P('dense_nr.ply')
        if os.environ.get('QEM_PRE'):
            # QEM_PRE=<faces> (the page's 'GPU 면 줄이기', off by default; user 10-19 — it replaced the all-GPU QEM_GPU):
            # the GPU collapse first to that many faces (≈ 2 s), Blender's from there, its symmetry and closing kept
            # (green owl, 1.6M: qem 191 s → 43 s, distance to the dense surface mean 0.036 → 0.040 voxel, p99 0.19 →
            # 0.17; open edges 35 → 102 in final.ply — Blender's collapse opens them at the GPU's non-manifold joints;
            # hole filling does not close them). test/qem_hybrid_check
            run([PY, *M('simplify'), src, P('qem_pre.ply'), os.environ['QEM_PRE'], 'plain'], log)
            src = P('qem_pre.ply')
        # (10-27 user: fast-simplification's cut is the result, Blender out of the reduction) its collapse checks no
        # topology (the car's 32 non-manifold edges became 193, the tubes step then left 308 open edges against 12) —
        # accepted; QEM_FINAL=blender cuts once with Blender to the count found instead
        reuse = bool(sr and sr.get('mesh') and (sr.get('probe') != 'fs' or os.environ.get('QEM_FINAL', 'fs') == 'fs'))
        if reuse:
            # (Blender probes: the chosen one is already the collapse of dense_nr.ply to that count, measured)
            shutil.copy2(sr['mesh'], P('qem.ply'))
            if os.path.exists(sr['mesh'][:-4] + '.blend'):
                shutil.copy2(sr['mesh'][:-4] + '.blend', P('qem.blend'))
            chk, k = sr['chosen'], -1
        for k in range(0 if reuse else 4):
            blender([winpath(src), winpath(P('qem.ply')), winpath(P('qem.blend')), target, 'holes=0', f'sym={mirror()}'], log)
            if not dynamic:
                break
            run([PY, *M('qem_search'), 'check', P('dense_nr.ply'), P('qem.ply'), P('qem_check.json'), str(voxel)], log)
            chk = json.load(open(P('qem_check.json')))
            if chk['pass'] or k == 3:
                break
            target = str(int(int(target) * 1.25))
        if dynamic:
            rec['qem'] = {'target': int(target), 'searched': sr['target'], 'met': sr['met'] and chk['pass'],
                          'probe': sr.get('probe', 'gpu'), 'probes': len(sr['probes']), 'non_monotonic': sr['non_monotonic'],
                          'voxel': voxel, 'tolerance': sr['tolerance'], 'result': {k: chk[k] for k in
                          ('faces', 'p95', 'p99', 'p999', 'local', 'local_regions_over', 'pass')}, 'blender_runs': k + 1}
        shutil.copy2(P('qem.ply'), P('hull.ply'))

    def tubes():
        # a new final.ply is made here: the lines step's copy of the mesh before it (final_gen.ply, kept for a restart
        # AT the lines step) is stale now (10-15: a restart from an earlier step put the first run's mesh back)
        if os.path.exists(P('final_gen.ply')):
            os.remove(P('final_gen.ply'))
        blender([winpath(P('hull.ply')), winpath(P('final.ply')), winpath(P('final.blend')), '99999999', 'holes=0',
                 'rails=' + winpath(P('rails.json')), f'mpu={mpu()}', f'sym={mirror()}'], log)

    def lines():
        """The thin lines rebuilt at their real width where the views agree (lines.py); --lines 0 skips it."""
        if os.path.exists(P('final_lines.ply')):
            os.remove(P('final_lines.ply'))
        if os.path.exists(P('final_gen.ply')):
            shutil.copy2(P('final_gen.ply'), P('final.ply'))     # a restart: from the mesh before the lines step
        if not a.lines:
            return
        env = {}
        if a.line_geo != 'none':
            # the 3D vision model on the views the generator was given (GPU: the generator is done by now)
            vd = P(rec.get('views_dir', 'views'))
            real = json.load(open(os.path.join(vd, 'views.json')))['real']
            gj = P(f'geo_{a.line_geo}.json')
            run([GEO_PY, *M('geo_cameras'), a.line_geo, vd, gj] + real, log,
                env={'DEVICE': os.environ.get('GEO_DEVICE', 'cpu')})
            env['LINE_GEO'] = gj
        run([PY, *M('lines'), o], log, env=env)

    def lines_env():
        return {'LINES': P('final_lines.ply')} if os.path.exists(P('final_lines.ply')) else {}

    def bake():
        rails_ply = P('final_rails.ply') if os.path.exists(P('final_rails.ply')) else 'none'
        run([PY, *M('bake'), P('raw.pt'), P('final.ply'), P('lod0.glb'), str(a.tex), rails_ply, '0'], log,
            env=dict({'ADDED': P('dense_added.npz'), 'MIRROR': str(mirror()), 'MPU': str(mpu()), 'NORMAL_HIGH': P('dense_nr.ply')},
                     **lines_env(), **tex_env(), **shape_env()))

    def shape_env():
        # stage 6's moves for the colour volume to follow (bake.py follow; shape.pt's `source`)
        mi = rec.get('mesh_in', '')
        return {'SHAPE': P(mi)} if mi.endswith('shape.pt') else {}

    def tex_env():
        # the texture's colours from the drawn views (bake.py → texture_color.py)
        return {'VIEWS_DIR': P(rec.get('views_dir', 'views'))}

    def lod():
        import numpy as np
        import trimesh
        n = len(trimesh.load(P('final.ply'), process=False).faces)
        rails_ply = P('final_rails.ply') if os.path.exists(P('final_rails.ply')) else 'none'
        levels = [(1, 0.35, min(2048, a.tex // 2), rails_ply)] + ([(2, 0.08, 1024, 'none')] if a.lod2 else [])
        for i, r, tx, rl in levels:
            if os.environ.get('LOD_CUT', 'blender') == 'fs':
                # (10-27, off: its collapse made 260 non-manifold edges on the car's LOD1 and CuMesh's hole filling in the
                # bake failed on it — Blender's 10–20 s kept)
                import fast_simplification
                m_ = trimesh.load(P('final.ply'), process=False, force='mesh')
                V_, F_ = fast_simplification.simplify(np.asarray(m_.vertices, np.float32), np.asarray(m_.faces, np.int32),
                                                      target_count=int(n * r))
                trimesh.Trimesh(V_, F_, process=False).export(P(f'lod{i}.ply'))
                print(f'[make_asset] lod{i}: {len(F_):,} faces (fast-simplification, {r:.0%} of {n:,})', flush=True)
            else:
                blender([winpath(P('final.ply')), winpath(P(f'lod{i}.ply')), winpath(P(f'lod{i}.blend')), str(int(n * r)), 'holes=0', f'sym={mirror()}'], log)
            run([PY, *M('bake'), P('raw.pt'), P(f'lod{i}.ply'), P(f'lod{i}.glb'), str(tx), rl, '0'], log,
                env=dict({'ADDED': P('dense_added.npz'), 'MIRROR': str(mirror()), 'MPU': str(mpu()),
                          'NORMAL_HIGH': P('dense_nr.ply')}, **lines_env(), **tex_env(), **shape_env()))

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

    for name in STEPS:
        step(name, locals()[name])
        if a.until and name == a.until:
            json.dump(rec, open(rec_path, 'w'), indent=1, ensure_ascii=False)
            print(f'[make_asset] stopped after {name} (--until)', flush=True)
            return
    drop_caches(log)
    rec['total'] = round(sum(rec['steps'].values()), 1)
    json.dump(rec, open(rec_path, 'w'), indent=1, ensure_ascii=False)
    print(f'[make_asset] done in {rec["total"]} s → {o}', flush=True)


if __name__ == '__main__':
    main()
