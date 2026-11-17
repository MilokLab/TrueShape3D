"""Where the environments, the outside sources and the weights live — one place (10-19, for a release others install).

Everything sits under one folder, I3D_HOME (default: runtime/ beside the package, made by setup/install.sh):

    runtime/envs/main   the generator's venv (Pixal3D, SAM 3, DINOv3, BiRefNet, the CUDA extensions)
    runtime/envs/geo    VGGT-1B-Commercial and MapAnything (camera step)
    runtime/envs/mono   Depth Anything 3 and MoGe-2 (depth witnesses, side direction)
    runtime/src/        the outside repositories (Pixal3D, vggt, map-anything, …)
    runtime/weights/    Pixal3D (pipeline_mv.json, ckpts/, ckpts_native/), DINOv3, BiRefNet
    runtime/syslib/     OpenGL libraries unpacked without root (only when the system has none)

The Hugging Face models (SAM 3, VGGT, MapAnything, DA3, MoGe-2) come through the usual Hugging Face cache (HF_HOME);
set-up keeps fp16 copies of them in runtime/weights/native/ and drops the fp32 originals (model(), tools/native_hf.py).
Each path can be moved alone by its environment variable. Standard library only: every environment imports this.
"""
import glob
import os
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME = os.path.abspath(os.path.expanduser(os.environ.get('I3D_HOME', os.path.join(ROOT, 'runtime'))))
SRC = os.path.join(HOME, 'src')
WEIGHTS = os.path.join(HOME, 'weights')

PY = os.environ.get('I3D_PY', os.path.join(HOME, 'envs', 'main', 'bin', 'python'))
GEO_PY = os.environ.get('I3D_GEO_PY', os.path.join(HOME, 'envs', 'geo', 'bin', 'python'))
MONO_PY = os.environ.get('MONO_PY', os.environ.get('I3D_MONO_PY', os.path.join(HOME, 'envs', 'mono', 'bin', 'python')))

PIXAL3D = os.environ.get('I3D_PIXAL3D', os.path.join(SRC, 'Pixal3D'))
P3D_WEIGHTS = os.environ.get('P3D_WEIGHTS', os.path.join(WEIGHTS, 'Pixal3D'))
# (11-02) its fp16 copy (tools/native_hf.py) when set-up made one — the loaders ask for fp32 parameters
_DINO_NATIVE = os.path.join(os.environ.get('I3D_NATIVE', os.path.join(WEIGHTS, 'native')), 'facebook--dinov3-vitl16-pretrain-lvd1689m')
DINO = os.environ.get('DINO_WEIGHTS', _DINO_NATIVE if os.path.exists(os.path.join(_DINO_NATIVE, 'model.safetensors'))
                      else os.path.join(WEIGHTS, 'dinov3-vitl16-pretrain-lvd1689m'))
BIREFNET = os.environ.get('BIREFNET_DIR', os.path.join(WEIGHTS, 'birefnet_general'))
SYSLIB = os.environ.get('I3D_SYSLIB', os.path.join(HOME, 'syslib', 'root', 'usr', 'lib', 'x86_64-linux-gnu'))

WSL = shutil.which('wsl.exe') is not None and os.path.exists('/proc/sys/fs/binfmt_misc/WSLInterop')


NATIVE = os.environ.get('I3D_NATIVE', os.path.join(WEIGHTS, 'native'))


def native_dir(repo):
    """Where tools/native_hf.py puts a Hugging Face model's fp16 copy (11-02 user: the install's size)."""
    return os.path.join(NATIVE, repo.replace('/', '--'))


def model(repo, file=None):
    """What a loader's from_pretrained takes for `repo`: its fp16 copy's folder (or `file` in it) when the copy is
    there, else the repo id — the Hugging Face cache, as before. The models build their parameters in fp32 and cast
    the stored tensors into them, so they compute as before."""
    d = native_dir(repo)
    if os.path.isdir(d) and any(f.endswith(('.safetensors', '.pt')) for f in os.listdir(d)):
        return os.path.join(d, file) if file else d
    return repo


def hf_hub_cache():
    """The Hugging Face hub cache, the way huggingface_hub resolves it."""
    if os.environ.get('HF_HUB_CACHE'):
        return os.path.expanduser(os.environ['HF_HUB_CACHE'])
    home = os.environ.get('HF_HOME') or os.path.join(os.environ.get('XDG_CACHE_HOME', '~/.cache'), 'huggingface')
    return os.path.join(os.path.expanduser(home), 'hub')


def ld_path(env):
    """The bundled OpenGL libraries ahead on LD_LIBRARY_PATH — only when they were unpacked (setup/install.sh)."""
    if os.path.isdir(SYSLIB):
        env['LD_LIBRARY_PATH'] = SYSLIB + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    return env


def blender():
    """Blender (5.0 tested): $BLENDER, then `blender` on PATH, then (WSL) the newest Windows install."""
    if os.environ.get('BLENDER'):
        return os.environ['BLENDER']
    if shutil.which('blender'):
        return shutil.which('blender')
    found = sorted(glob.glob('/mnt/c/Program Files/Blender Foundation/Blender */blender.exe'),
                   key=lambda p: [int(x) for x in os.path.basename(os.path.dirname(p)).split()[-1].split('.') if x.isdigit()])
    if found:
        return found[-1]
    raise FileNotFoundError('Blender not found: install Blender (5.0 tested) or set BLENDER=/path/to/blender')


def blender_path(p):
    """A file path as the Blender process reads it: Windows Blender (WSL) takes a Windows path of the real file (it
    cannot follow a WSL symlink), a Linux Blender the path itself."""
    p = os.path.realpath(p)
    if not blender().lower().endswith('.exe'):
        return p
    d, f = os.path.split(p)
    return subprocess.run(['wslpath', '-w', d], capture_output=True, text=True).stdout.strip() + '\\' + f


def local_path(p):
    """A folder the user typed or picked: a Windows path (C:\\…) becomes its WSL path under WSL."""
    p = (p or '').strip()
    if WSL and len(p) > 1 and p[1] == ':':
        return subprocess.run(['wslpath', '-u', p], capture_output=True, text=True).stdout.strip()
    return os.path.expanduser(p)


def drop_caches():
    """The page cache emptied (WSL: Windows cannot take back what the WSL cache holds). The exit code; nonzero where
    it is not allowed (Linux without root) — harmless, only memory is not handed back early."""
    cmd = 'sync; echo 3 > /proc/sys/vm/drop_caches'
    if WSL:
        return subprocess.run(['wsl.exe', '-u', 'root', '-e', 'sh', '-c', cmd], capture_output=True).returncode
    if os.geteuid() == 0:
        return subprocess.run(['sh', '-c', cmd], capture_output=True).returncode
    return subprocess.run(['sudo', '-n', 'sh', '-c', cmd], capture_output=True).returncode


def pick_dir():
    """A folder chosen in the desktop's own dialog (Windows under WSL, zenity or kdialog on Linux); '' when none."""
    if WSL:
        ps = ('[Console]::OutputEncoding=[Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms;'
              '$f=New-Object System.Windows.Forms.Form -Property @{TopMost=$true};'
              '$d=New-Object System.Windows.Forms.FolderBrowserDialog; $d.Description="Save folder";'
              'if($d.ShowDialog($f) -eq "OK"){$d.SelectedPath}')
        cmd = ['powershell.exe', '-NoProfile', '-STA', '-Command', ps]
    elif shutil.which('zenity'):
        cmd = ['zenity', '--file-selection', '--directory']
    elif shutil.which('kdialog'):
        cmd = ['kdialog', '--getexistingdirectory']
    else:
        return ''
    return subprocess.run(cmd, capture_output=True).stdout.decode('utf-8', 'replace').strip()


_FONT = []


def label_font(size):
    """The font the review pictures are labelled with (Korean and Latin): $I3D_FONT, Malgun Gothic (Windows), Noto
    Sans CJK (apt install fonts-noto-cjk), then Pillow's own (Latin only)."""
    from PIL import ImageFont
    if not _FONT:
        cands = [os.environ.get('I3D_FONT', ''), '/mnt/c/Windows/Fonts/malgun.ttf',
                 '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',
                 '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
        _FONT.append(next((c for c in cands if c and os.path.exists(c)), None))
    return ImageFont.truetype(_FONT[0], size) if _FONT[0] else ImageFont.load_default(size)


def no_init():
    """A context in which a model is built without drawing its starting weights: the initialisers (torch.nn.init's and
    Tensor.uniform_ / normal_) leave the tensor as allocated. Only for a model whose every weight is then loaded from
    its file (strict) — 11-18 optimisation: MapAnything spent 13 of its 33 s load drawing random numbers it then
    overwrote. Checked bit for bit against the usual load where it is used."""
    import contextlib
    import torch

    @contextlib.contextmanager
    def ctx():
        names = [n for n in ('uniform_', 'normal_', 'trunc_normal_', 'kaiming_uniform_', 'kaiming_normal_', 'xavier_uniform_',
                             'xavier_normal_', 'constant_', 'zeros_', 'ones_', 'orthogonal_', 'eye_') if hasattr(torch.nn.init, n)]
        saved = {n: getattr(torch.nn.init, n) for n in names}
        tsaved = {n: getattr(torch.Tensor, n) for n in ('uniform_', 'normal_')}
        try:
            for n in names:
                setattr(torch.nn.init, n, lambda t, *a, **k: t)
            for n in tsaved:
                setattr(torch.Tensor, n, lambda self, *a, **k: self)
            yield
        finally:
            for n, f in saved.items():
                setattr(torch.nn.init, n, f)
            for n, f in tsaved.items():
                setattr(torch.Tensor, n, f)
    return ctx()


def built(make):
    """make() under no_init() — for a loader passed as a function (the resident models' held())."""
    with no_init():
        return make()
