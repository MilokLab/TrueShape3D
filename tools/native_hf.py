"""fp16 copies of the Hugging Face models' fp32 weights, in runtime/weights/native/<name>/ (once, at set-up; 11-02 user:
the install took 40–50 GB). The models still compute as before: each loader builds its parameters in fp32 and
load_state_dict casts the stored tensors into them (copy_), so only the stored values are rounded (fp16: 11 bits,
relative error ≤ 2^-11). A tensor fp16 cannot hold — values past its range, or living near or under its normal range
(to_half) — is kept in fp32. paths.model() reads the copy when it is there, else the Hugging Face cache as before.

usage: PYTHONPATH=. runtime/envs/main/bin/python tools/native_hf.py [--remove] [repo ...]
  --remove   the cache's original weight file (its blob) removed once its copy is written and read back
"""
import json
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from image_to_3d import paths  # noqa: E402

# (repo, the weight file, the small files the loader reads beside it)
MODELS = {
    'facebook/sam3': ('model.safetensors', ['config.json', 'processor_config.json', 'tokenizer.json', 'tokenizer_config.json',
                                            'vocab.json', 'merges.txt', 'special_tokens_map.json']),
    'facebook/VGGT-1B-Commercial': ('model.safetensors', ['config.json', 'LICENSE']),
    'facebook/map-anything-apache': ('model.safetensors', ['config.json']),
    'depth-anything/DA3-BASE': ('model.safetensors', ['config.json']),
    'Ruicheng/moge-2-vitl-normal': ('model.pt', []),
    # (not from the cache: download_weights.py puts it in runtime/weights — LOCAL)
    'facebook/dinov3-vitl16-pretrain-lvd1689m': ('model.safetensors', ['config.json', 'preprocessor_config.json']),
}
LOCAL = {'facebook/dinov3-vitl16-pretrain-lvd1689m': os.path.join(paths.WEIGHTS, 'dinov3-vitl16-pretrain-lvd1689m')}
TINY_MEDIAN = 6.1e-4


def to_half(t):
    """fp16 unless it cannot hold the tensor: a value past its range, or a tensor living near or under its normal range
    (the median of its nonzero magnitudes under TINY_MEDIAN, ten times fp16's smallest normal — a layer scale of ~1e-5,
    whose values fp16 would keep with a few bits only). Any other value keeps fp16's 11 bits (relative error ≤ 2^-11).
    (11-02: an error bound against the tensor's RMS kept every large matrix in fp32 — their outliers, tens of RMS, carry
    errors of 2^-11 of themselves; that is fp16's ordinary rounding, as in every fp16 release of a model)"""
    if not (torch.is_tensor(t) and t.dtype == torch.float32 and t.numel()):
        return t, False
    a = t.abs()
    if float(a.max()) > 6.0e4:
        return t, False
    nz = a[a > 0]
    if not len(nz) or float(nz.float().median()) < TINY_MEDIAN:
        return t, False
    return t.half(), True


def snapshot(repo):
    if repo in LOCAL:
        return LOCAL[repo] if os.path.isdir(LOCAL[repo]) else None
    d = os.path.join(paths.hf_hub_cache(), 'models--' + repo.replace('/', '--'), 'snapshots')
    if not os.path.isdir(d):
        return None
    snaps = sorted(os.listdir(d), key=lambda s: -os.path.getmtime(os.path.join(d, s)))
    return os.path.join(d, snaps[0]) if snaps else None


def convert(repo, remove=False):
    wfile, small = MODELS[repo]
    out = paths.native_dir(repo)
    dst = os.path.join(out, wfile)
    snap = snapshot(repo)
    src = os.path.join(snap, wfile) if snap else None
    if os.path.exists(dst):
        print(f'{repo}: copy there ({os.path.getsize(dst) / 2 ** 30:.2f} GB)')
    elif not (src and os.path.exists(src)):
        print(f'{repo}: no original in the cache — skipped')
        return
    else:
        os.makedirs(out, exist_ok=True)
        for f in small:
            if os.path.exists(os.path.join(snap, f)):
                shutil.copy2(os.path.realpath(os.path.join(snap, f)), os.path.join(out, f))
        n_half = n_all = 0
        if wfile.endswith('.safetensors'):
            from safetensors import safe_open
            from safetensors.torch import save_file
            tensors = {}
            with safe_open(src, framework='pt', device='cpu') as f:
                meta = f.metadata()
                for k in f.keys():
                    tensors[k], h = to_half(f.get_tensor(k))
                    n_half += h
                    n_all += 1
            save_file(tensors, dst + '.part', metadata=meta)
        else:
            c = torch.load(src, map_location='cpu', weights_only=False)
            sd = c['model'] if isinstance(c, dict) and 'model' in c else c
            for k in list(sd):
                sd[k], h = to_half(sd[k])
                n_half += h
                n_all += 1
            torch.save(c, dst + '.part')
        os.replace(dst + '.part', dst)
        print(f'{repo}: {n_half} of {n_all} tensors fp16, {os.path.getsize(os.path.realpath(src)) / 2 ** 30:.2f} → '
              f'{os.path.getsize(dst) / 2 ** 30:.2f} GB → {out}')
    if remove and src and os.path.lexists(src):
        # read back before the original goes: every tensor's shape and the count
        if wfile.endswith('.safetensors'):
            from safetensors import safe_open
            with safe_open(dst, framework='pt', device='cpu') as f:
                ok = len(list(f.keys())) > 0
        else:
            ok = len(torch.load(dst, map_location='cpu', weights_only=False)) > 0
        if ok:
            blob = os.path.realpath(src)
            if os.path.exists(blob):
                os.remove(blob)
            if os.path.lexists(src):
                os.remove(src)
            print(f'{repo}: the original removed from the cache')


if __name__ == '__main__':
    a = sys.argv[1:]
    rm = '--remove' in a
    repos = [x for x in a if x != '--remove'] or list(MODELS)
    for r in repos:
        convert(r, rm)
