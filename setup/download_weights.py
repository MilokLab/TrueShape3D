"""The model weights, at the revisions the pipeline was tested with (setup/install.sh runs it; again after a failure:
what is there is kept). About 26 GB when done (TripoSplat's 3.6 GB included; 11-02: the Hugging Face models and DINOv3
as fp16 copies, −8.6 GB). The Pixal3D fp32 originals (24 GB) come one file at a time: each is
turned into the native-dtype copy the generator reads (tools/native_weights.py) and removed before the next one.

usage: PYTHONPATH=. runtime/envs/main/bin/python setup/download_weights.py
  I3D_KEEP_ORIGINALS=1   the fp32 originals of the fp16 copies kept (a Hugging Face cache other setups share)

Gated models — request access on each page with the account you log in with (`hf auth login`) before running:
  facebook/sam3, facebook/VGGT-1B-Commercial, facebook/dinov3-vitl16-pretrain-lvd1689m
DINOv3 can come from Meta instead (https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/): put
dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth into runtime/weights/ and run this again — it is converted
(tools/convert_dinov3.py, checked against the official reference values).
"""
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from image_to_3d import paths  # noqa: E402

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402
from huggingface_hub.errors import GatedRepoError  # noqa: E402

os.environ.pop('HF_HUB_OFFLINE', None)

# (repo, revision, files) into the Hugging Face cache — the models load them by name (from_pretrained)
HF_CACHE = [
    ('facebook/sam3', '3c879f39826c281e95690f02c7821c4de09afae7',
     ['config.json', 'model.safetensors', 'processor_config.json', 'tokenizer.json', 'tokenizer_config.json',
      'vocab.json', 'merges.txt', 'special_tokens_map.json']),
    ('facebook/VGGT-1B-Commercial', 'ebb29a532abe92960eeb6903a5530f16990ef4ab', ['config.json', 'model.safetensors', 'LICENSE']),
    ('facebook/map-anything-apache', '00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a', ['config.json', 'model.safetensors']),
    ('depth-anything/DA3-BASE', 'f4a6c9b3c95e41c82048423d3493a81ec3fa810e', ['config.json', 'model.safetensors']),
    ('Ruicheng/moge-2-vitl-normal', 'cb0e8bbd6b1e243589717c78e750b1ba4c093acf', ['model.pt']),
]
PIXAL3D = ('TencentARC/Pixal3D', 'b0cb2e1b794cab9aa0ac38a95d794a4d9337437f')
BIREFNET = ('ZhengPeng7/BiRefNet', 'e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4')
# TripoSplat (MIT; 10-26 stage 4's evidence): its ckpts/ beside its code (install.sh clones it into runtime/src/TripoSplat)
TRIPOSPLAT = ('VAST-AI/TripoSplat', '56a96e603204ec410c4da60c13ea4fa09a2169a9')
DINO = 'facebook/dinov3-vitl16-pretrain-lvd1689m'
DINO_PTH = 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'
# (url) into torch's hub cache — Pixal3D's NAF upsampler and MapAnything's DINOv2 encoder fetch them on first use
TORCH_HUB = ['https://github.com/valeoai/NAF/releases/download/model/naf_release.pth',
             'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth']

missing = []


def gated(repo, err):
    missing.append(repo)
    print(f'!! {repo}: no access ({type(err).__name__}). Request it at https://huggingface.co/{repo} and log in '
          f'with that account (hf auth login), then run this again.')


def hf_cache():
    for repo, rev, files in HF_CACHE:
        print(f'-- {repo}')
        if paths.model(repo) != repo:
            print('   its fp16 copy there (runtime/weights/native) — not downloaded again')
            continue
        try:
            for f in files:
                hf_hub_download(repo, f, revision=rev)
        except GatedRepoError as e:
            gated(repo, e)


def pixal3d():
    W = paths.P3D_WEIGHTS
    flows = ['ss_flow_img_dit_1_3B_64_bf16_mv', 'slat_flow_img2shape_dit_1_3B_512_bf16_mv',
             'slat_flow_img2shape_dit_1_3B_1024_bf16_mv', 'slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv']
    decs = ['shape_dec_next_dc_f16c32_fp16', 'tex_dec_next_dc_f16c32_fp16']
    native = os.path.join(W, 'ckpts_native')
    print(f'-- {PIXAL3D[0]}')
    want = ['LICENSE', 'NOTICE', 'pipeline_mv.json', 'ckpts/ss_dec_conv3d_16l8_fp16.*'] + [f'ckpts/{n}.json' for n in flows + decs]
    snapshot_download(PIXAL3D[0], revision=PIXAL3D[1], allow_patterns=want, local_dir=W)
    for n in flows + decs:
        if os.path.exists(os.path.join(native, n + '.safetensors')):
            continue
        print(f'   {n}: fp32 original → native copy')
        f = hf_hub_download(PIXAL3D[0], f'ckpts/{n}.safetensors', revision=PIXAL3D[1], local_dir=W)
        subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'native_weights.py'), W], check=True,
                       env=dict(os.environ, PYTHONPATH=ROOT))
        if os.path.exists(os.path.join(native, n + '.safetensors')):
            os.remove(f)            # (the generator reads the native copy; the original only takes space)


def triposplat():
    print(f'-- {TRIPOSPLAT[0]}')
    snapshot_download(TRIPOSPLAT[0], revision=TRIPOSPLAT[1], local_dir=os.path.join(paths.TRIPOSPLAT, 'ckpts'),
                      allow_patterns=['README.md', 'background_removal/birefnet.safetensors', 'clip_vision/dino_v3_vit_h.safetensors',
                                      'diffusion_models/triposplat_fp16.safetensors', 'vae/flux2-vae.safetensors',
                                      'vae/triposplat_vae_decoder_fp16.safetensors'])   # (the encoder: not on our path)


def birefnet():
    print(f'-- {BIREFNET[0]}')
    snapshot_download(BIREFNET[0], revision=BIREFNET[1], local_dir=paths.BIREFNET,
                      allow_patterns=['BiRefNet_config.py', 'birefnet.py', 'config.json', 'model.safetensors', 'README.md'])


def dinov3():
    print(f'-- {DINO}')
    if os.path.exists(os.path.join(paths.DINO, 'model.safetensors')):   # (the original or, after native(), its copy)
        return
    pth = os.path.join(paths.WEIGHTS, DINO_PTH)
    if os.path.exists(pth):
        subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'convert_dinov3.py'), pth, paths.DINO], check=True,
                       env=dict(os.environ, PYTHONPATH=ROOT))
        return
    try:
        snapshot_download(DINO, local_dir=paths.DINO, allow_patterns=['config.json', 'model.safetensors', 'preprocessor_config.json'])
    except GatedRepoError as e:
        gated(DINO, e)
        print(f'   or get {DINO_PTH} from Meta (see the top of this file) into {paths.WEIGHTS}/')


def torch_hub():
    import torch
    for url in TORCH_HUB:
        print(f'-- {url.rsplit("/", 1)[1]}')
        dst = os.path.join(torch.hub.get_dir(), 'checkpoints', url.rsplit('/', 1)[1])
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            torch.hub.download_url_to_file(url, dst)
    torch.hub.load('valeoai/NAF', 'naf', pretrained=False, device='cpu', trust_repo=True)   # (its code, once)


if __name__ == '__main__':
    os.makedirs(paths.WEIGHTS, exist_ok=True)
    hf_cache()
    pixal3d()
    triposplat()
    birefnet()
    dinov3()
    torch_hub()
    # (11-02 user: the install's size) the fp32 Hugging Face models and DINOv3 kept as fp16 copies, the originals
    # removed (tools/native_hf.py: the models still build fp32 parameters — checked against the originals' outputs)
    # I3D_KEEP_ORIGINALS=1: the originals stay — a machine whose Hugging Face cache other setups share (a development
    # one: removing them there takes them from those too)
    keep = os.environ.get('I3D_KEEP_ORIGINALS') == '1'
    subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'native_hf.py')] + ([] if keep else ['--remove']),
                   check=True, env=dict(os.environ, PYTHONPATH=ROOT))
    sizes = sum(os.path.getsize(f) for f in glob.glob(os.path.join(paths.WEIGHTS, '**'), recursive=True) if os.path.isfile(f))
    print(f'\nweights in {paths.WEIGHTS}: {sizes / 1e9:.1f} GB (+ the Hugging Face cache, {paths.hf_hub_cache()})')
    if missing:
        print('!! still missing (gated): ' + ', '.join(missing))
        sys.exit(1)
    print('all weights there')
