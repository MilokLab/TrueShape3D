"""Step server (10-19 optimisation, 'resident daemon'): one process per Python environment that has the heavy libraries
imported once and forks itself for each step. Each step still runs in its own process (it ends with the step: no
memory carried over, a crash ends only that step), but without the interpreter start and the imports it paid before —
2–10 s a step, some twenty steps a run. The server itself never touches CUDA (a forked child cannot use a parent's
CUDA context), so it holds no GPU memory: each step makes its own context as before.

usage: python -m image_to_3d.serve <socket path> [--models a,b] [--idle <s>]   (make_asset.py starts and stops it;
       STEP_SERVER=0: off)
  --models  also load these models' weights on the CPU first (MODEL_LOADERS; image_to_3d.MODELS): the web page's
            sheet reading (10-20 user) — BiRefNet and DINOv3 in the main environment, MoGe-2 in the mono one; the part
            step's SAM 3 (make_asset, 11-28). A forked
            step moves them to its own GPU context and frees it when it ends, so the server still holds no GPU memory
  --idle    end after this many seconds without a request (the web page starts it again when it needs it)
A request (one JSON line): {"module": "image_to_3d.x.y", "args": [...], "env": {...}, "cwd": "...", "log": "...",
"nice": 10} → the reply: {"code": <exit code>}. {"quit": true} ends the server.
Only third-party libraries are imported ahead: the pipeline's own modules run fresh in each child (runpy), so whatever
they read from the environment at import they read from that step's environment.
"""
import json
import os
import runpy
import socket
import sys
import time
import traceback

PRELOAD = ('numpy', 'scipy.ndimage', 'scipy.spatial', 'torch', 'torch.nn.functional', 'safetensors.torch', 'PIL.Image',
           'cv2', 'trimesh', 'psutil', 'transformers')


def _birefnet():
    from transformers import AutoModelForImageSegmentation
    from image_to_3d import paths
    return paths.built(lambda: AutoModelForImageSegmentation.from_pretrained(paths.BIREFNET, trust_remote_code=True)).eval()


def _dinov3():
    import torch
    from transformers import AutoModel
    from image_to_3d import paths
    return paths.built(lambda: AutoModel.from_pretrained(paths.DINO, dtype=torch.float32)).eval()


def _moge2():
    # (importing moge brings xformers, whose import asks the GPU's compute capability for Triton — CUDA initialised,
    # and no forked child could use CUDA after that; XFORMERS_ENABLE_TRITON=1, set in main, gives its answer for the
    # GPUs this project runs on (8.0+, Triton installed) without asking. Checked: a forked child's depth equal to 0.0)
    from moge.model.v2 import MoGeModel
    from image_to_3d import paths
    return paths.built(lambda: MoGeModel.from_pretrained(paths.model('Ruicheng/moge-2-vitl-normal', 'model.pt'))).eval()


def _sam3():
    # (11-28) the part step's SAM 3 held as stored: its copy is fp16 but for a few tensors kept fp32 (15) — read as fp16
    # and those put back from the file as they are (read as fp16 alone, two of them changed). The forked step makes it
    # fp32 on the GPU: the same values to the bit as its own fp32 read. No arithmetic here — a server that ran torch's
    # threaded ops before forking crashed its child (SIGSEGV: the OpenMP pool does not survive a fork)
    import glob
    import torch
    from safetensors import safe_open
    from transformers import Sam3Model
    from image_to_3d import paths
    d = paths.model('facebook/sam3')
    m = paths.built(lambda: Sam3Model.from_pretrained(d, dtype=torch.float16)).eval()
    own = dict(m.named_parameters())
    own.update(dict(m.named_buffers()))
    for f in glob.glob(os.path.join(d, '*.safetensors')):
        with safe_open(f, 'pt') as h:
            for k in h.keys():
                name = k[len('detector_model.'):] if k.startswith('detector_model.') else k
                if name in own and h.get_slice(k).get_dtype() != 'F16':
                    own[name].data = h.get_tensor(k)
    return m


MODEL_LOADERS = {'birefnet': _birefnet, 'dinov3': _dinov3, 'moge2': _moge2, 'sam3': _sam3}


def call(path, module, args, env, log, cwd=None, nice=0, timeout=900):
    """Run one step through the server at `path` → its exit code; None when no server answers there (the caller then
    starts the step itself)."""
    if not path or not os.path.exists(path):
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(path)
            s.sendall((json.dumps(dict(module=module, args=[str(a) for a in args], env=env, log=log,
                                       cwd=cwd or os.getcwd(), nice=nice)) + '\n').encode())
            buf = b''
            while not buf.endswith(b'\n'):
                part = s.recv(65536)
                if not part:
                    return None
                buf += part
        return json.loads(buf)['code']
    except (OSError, ValueError, KeyError):
        return None


def child(req):
    os.chdir(req.get('cwd') or os.getcwd())
    os.environ.clear()
    os.environ.update(req['env'])
    fd = os.open(req['log'], os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    sys.stdout = os.fdopen(1, 'w', buffering=1)
    sys.stderr = os.fdopen(2, 'w', buffering=1)
    if req.get('nice'):
        os.nice(int(req['nice']))
    sys.argv = [req['module']] + list(req['args'])
    code = 0
    try:
        runpy.run_module(req['module'], run_name='__main__', alter_sys=True)
    except SystemExit as e:
        if isinstance(e.code, int):
            code = e.code
        elif e.code is not None:
            print(e.code, file=sys.stderr)
            code = 1
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def main():
    path = sys.argv[1]
    opt = dict(zip(sys.argv[2::2], sys.argv[3::2]))
    t = time.time()
    for m in PRELOAD:
        try:
            __import__(m)
        except Exception:  # noqa: BLE001
            pass
    models = [m for m in opt.get('--models', '').split(',') if m]
    # torch.cuda.is_available() (transformers asks it while loading) through NVML, not the CUDA runtime: the runtime's
    # answer leaves the process unable to hand CUDA to a forked child
    os.environ.setdefault('PYTORCH_NVML_BASED_CUDA_CHECK', '1')
    os.environ.setdefault('XFORMERS_ENABLE_TRITON', '1')
    if models:
        import image_to_3d
        for m in models:
            t_ = time.time()
            image_to_3d.MODELS[m] = MODEL_LOADERS[m]()
            print(f'[serve] {m} on the CPU ({time.time() - t_:.1f} s)', flush=True)
    if os.path.exists(path):
        os.remove(path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(1)
    if opt.get('--idle'):
        srv.settimeout(float(opt['--idle']))
    print(f'[serve] ready ({time.time() - t:.1f} s of imports{" and models" if models else ""}) on {path}', flush=True)
    while True:
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            print(f'[serve] idle {opt["--idle"]} s — ending', flush=True)
            break
        with conn:
            buf = b''
            while not buf.endswith(b'\n'):
                part = conn.recv(65536)
                if not part:
                    break
                buf += part
            req = json.loads(buf or b'{}')
            if req.get('quit') or not req:
                conn.sendall(b'{"code": 0}\n')
                break
            pid = os.fork()
            if pid == 0:
                srv.close()
                conn.close()
                child(req)
            _, status = os.waitpid(pid, 0)
            code = os.waitstatus_to_exitcode(status)
            conn.sendall((json.dumps({'code': code}) + '\n').encode())
    srv.close()
    os.remove(path)


if __name__ == '__main__':
    main()
