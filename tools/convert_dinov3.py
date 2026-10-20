"""DINOv3 ViT-L/16 (LVD-1689M) — Meta 공식 홈에서 받은 원본 .pth → Hugging Face 형식 폴더.

TRELLIS.2는 이미지 조건을 `DINOv3ViTModel.from_pretrained(이름)`으로 읽는데, HF의 facebook/dinov3-* 저장소는 수동 승인
게이트입니다. 같은 가중치를 Meta 공식 홈에서 받았으므로(파일명 해시 8aa4cbdd = sha256 앞자리, 확인함) transformers에 들어 있는
공식 변환 스크립트를 그대로 쓰고, 그 스크립트가 HF에서 원본을 받는 한 곳(hf_hub_download)만 로컬 파일로 바꿉니다.
변환 스크립트는 끝에서 공식 기대값(CLS·패치 토큰 앞 5개, 허용오차 1e-3)과 대조해 틀리면 예외를 냅니다 — 그게 검증입니다.

usage: runtime/envs/main/bin/python tools/convert_dinov3.py [원본.pth] [출력 폴더]
  기본: runtime/weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth → runtime/weights/dinov3-vitl16-pretrain-lvd1689m
CPU만 씁니다(1~2분, RAM ≈ 3 GB). 기대값 비교용 표본 이미지 한 장을 인터넷에서 받습니다(스크립트의 prepare_img).
"""
import os, sys, shutil, argparse, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from image_to_3d import paths  # noqa: E402
src = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else os.path.join(paths.WEIGHTS, 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth'))
dst = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else paths.DINO)
MODEL = 'vitl16_lvd1689m'
torch_threads = int(os.environ.get('THREADS', '2'))

h = hashlib.sha256()
with open(src, 'rb') as f:
    for block in iter(lambda: f.read(1 << 24), b''): h.update(block)
assert h.hexdigest().startswith('8aa4cbdd'), f'해시가 파일명과 다릅니다: {h.hexdigest()[:16]}'
print('원본 확인', os.path.basename(src), h.hexdigest()[:16])

import torch
torch.set_num_threads(torch_threads)
try:
    from transformers.models.dinov3_vit import convert_dinov3_vit_to_hf as conv
except ImportError:
    # the pip wheel leaves the conversion scripts out: the repository's own file (only absolute imports), fetched once
    import importlib.util, urllib.request
    path = os.path.join(paths.SRC, 'hf', 'convert_dinov3_vit_to_hf.py')
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve('https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/dinov3_vit/convert_dinov3_vit_to_hf.py', path)
    spec = importlib.util.spec_from_file_location('convert_dinov3_vit_to_hf', path)
    conv = importlib.util.module_from_spec(spec); spec.loader.exec_module(conv)
assert conv.HUB_CHECKPOINTS[MODEL] == os.path.basename(src), (conv.HUB_CHECKPOINTS[MODEL], os.path.basename(src))
conv.hf_hub_download = lambda repo_id, filename, **k: src          # 원본을 HF 대신 로컬에서
work = dst + '.tmp'
conv.convert_and_test_dinov3_checkpoint(argparse.Namespace(model_name=MODEL, save_dir=work, push_to_hub=False))
if os.path.exists(dst): shutil.rmtree(dst)
shutil.move(os.path.join(work, MODEL), dst); shutil.rmtree(work)
print('저장', dst, sorted(os.listdir(dst)))
