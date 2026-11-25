"""TrueShape3D (package image_to_3d) — drawings of an object → a 3D asset with its shape intact (stages: docs/OVERVIEW.md).

Every step runs as its own process, `python -m image_to_3d.<group>.<module>`, with the project root on PYTHONPATH;
`step()` and `step_env()` are what make_asset.py and webui.py start them with.
"""
import importlib.abc
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _Absent:
    """What an import of a GPL package left out gets (below): any use raises — so a finished run shows it was not used."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        if attr.startswith('__'):               # (Python's own probes — inspect, pickle, copy — find nothing)
            raise AttributeError(attr)
        return _Absent(f'{self._name}.{attr}')

    def __call__(self, *a, **k):
        raise RuntimeError(f'{self._name} is not installed (GPL-3.0, left out of this project) and this path needs it')

    def __mro_entries__(self, bases):           # (a class deriving from one of its classes)
        raise RuntimeError(f'{self._name} is not installed (GPL-3.0, left out of this project)')


class _ImportAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports of code we do not own, answered by this project (10-16, 10-19 — the licences, THIRD_PARTY_NOTICES.md):
      nvdiffrast, nvdiffrast.torch  → image_to_3d.raster (o_voxel's to_glb bake, Pixal3D's renderers; NVIDIA
                                      non-commercial licence)
      evo.core.trajectory           → image_to_3d.camera.umeyama (Depth Anything 3's camera alignment; GPL-3.0)
      plyfile, pymeshlab, evo.*     → empty modules whose every use raises: imported by o_voxel, Pixal3D and Depth
                                      Anything 3 at load time, never used on this pipeline's path (GPL-3.0)
    None of these packages is installed. Loaded on first import only."""

    SERVED = {'nvdiffrast.torch': 'image_to_3d.raster', 'evo.core.trajectory': 'image_to_3d.camera.umeyama'}
    PACKAGES = ('nvdiffrast', 'evo', 'evo.core')
    ABSENT = ('plyfile', 'pymeshlab', 'evo')

    def find_spec(self, name, path=None, target=None):
        if name in self.SERVED or name in self.PACKAGES or name.split('.')[0] in self.ABSENT:
            return importlib.util.spec_from_loader(name, self, is_package=name in self.PACKAGES)
        return None

    def create_module(self, spec):
        if spec.name in self.SERVED:
            return importlib.import_module(self.SERVED[spec.name])
        return None

    def exec_module(self, module):
        if module.__name__ not in self.SERVED and module.__name__ not in self.PACKAGES:
            module.__getattr__ = lambda attr, _n=module.__name__: _Absent(_n).__getattr__(attr)


if not any(isinstance(f, _ImportAlias) for f in sys.meta_path):
    sys.meta_path.insert(0, _ImportAlias())

# models a model server loaded on the CPU before it forks (serve.py --models, 10-20: the web page's sheet reading): a
# step forked from it moves the weights to the GPU instead of reading the files again; elsewhere empty
MODELS = {}


def held(name, load):
    """The model `name` from MODELS when a model server put it there, else load() — on the CPU either way."""
    return MODELS[name] if name in MODELS else load()


GROUPS = {
    'views': ['panels', 'mask', 'thin', 'prepare_views', 'view_depth'],
    'camera': ['cameras', 'geo_cameras', 'geo_witness', 'verify', 'view_pitch', 'rig', 'projection'],
    'structure': ['struct_stage', 'struct_stage_1120', 'structure_map'],
    'generation': ['generate_mv', 'diag', 'decoder_chunks'],
    'parts': ['parts', 'part_split', 'relations'],
    'repair': ['candidates', 'repair_merge', 'stage6_shape', 'zoom_check'],
    'mesh': ['solidify', 'simplify', 'post_mesh', 'surface_denoise', 'cull_hidden', 'cut_near', 'rails', 'lines', 'bvh',
             'lod_weights'],
    'blender': ['blender_fix'],
    'output': ['bake', 'texture_color', 'review_render', 'review_stages', 'shape_analysis', 'asset_check', 'import_volume', 'ref_texture',
               'high_low'],
    'evidence': ['integrate', 'ballot_roles', 'relation'],
}
GROUP = {m: g for g, ms in GROUPS.items() for m in ms}


def step(name):
    """The `-m` arguments that start one module as its own process (make_asset and webui themselves sit at the top)."""
    return ['-m', 'image_to_3d.' + (GROUP[name] + '.' if name in GROUP else '') + name]


def step_env(env=None):
    """The environment for a step: the project root on PYTHONPATH, so `-m image_to_3d...` resolves from anywhere."""
    e = dict(os.environ if env is None else env)
    e['PYTHONPATH'] = ROOT + (':' + e['PYTHONPATH'] if e.get('PYTHONPATH') else '')
    # the models from the local Hugging Face cache only (10-15: a witness model's load took 42–53 s in a run, 4–7 s
    # when timed alone — the hub's online checks); HF_ONLINE=1 (a first run on a new machine) lets them download
    # PyTorch's allocator in expandable segments (10-15: VGGT on the GPU reserved 6.8 GB for a 4.7 GB peak — fragments)
    e.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    if e.get('HF_ONLINE') != '1':
        e.setdefault('HF_HUB_OFFLINE', '1')
        e.setdefault('TRANSFORMERS_OFFLINE', '1')
    return e


_TICK = {}


def tick(tag, key='main', sync=False):
    """TIME_DETAIL=1 (measurements, 10-15): seconds since this key's previous tick, printed '[time] <tag> <s>'. A key's
    first tick counts from RUN_T0 — the moment make_asset started this process — so the first one a module makes at the
    top of its main() is its start-up (interpreter, imports). sync: wait for the GPU first."""
    if os.environ.get('TIME_DETAIL') != '1':
        return
    import time
    if sync:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass
    now = time.time()
    last = _TICK.get(key, float(os.environ.get('RUN_T0', now)))
    _TICK[key] = now
    print(f'[time] {tag} {now - last:.2f} s', flush=True)


_ACC = {}


def acc(tag, seconds):
    """TIME_DETAIL=1: seconds added up under tag (a step repeated many times — SAM 3's queries); acc_report() prints them."""
    if os.environ.get('TIME_DETAIL') == '1':
        n, s = _ACC.get(tag, (0, 0.0))
        _ACC[tag] = (n + 1, s + seconds)


def acc_report(prefix=''):
    for tag, (n, s) in sorted(_ACC.items()):
        print(f'[time] {prefix}{tag}: {s:.2f} s over {n} calls', flush=True)
    _ACC.clear()
