# Third-party notices / 제3자 라이선스 고지

The code in this repository is licensed under the PolyForm Noncommercial License 1.0.0 (`LICENSE`; commercial use:
`COMMERCIAL.md`). **It contains no model weights**, and no third-party code except the MIT-licensed portions listed at
the end.
`setup/install.sh` and `setup/download_weights.py` fetch the components below from their own sources onto your machine,
under their own licenses — read them and accept them yourself (the gated models ask you to on their pages).
This list is a summary, not legal advice: check the original license texts before any commercial use.

이 저장소의 코드는 PolyForm Noncommercial 1.0.0입니다(상업 이용은 `COMMERCIAL.md`). 모델 가중치는 들어 있지 않고,
제3자 코드는 맨 아래에 적은 MIT 코드 일부만 들어 있습니다. 설치 스크립트가 아래 구성 요소를
각자의 원래 배포처에서 사용자 PC로 받아 오며, 각 구성 요소에는 그 자체의 라이선스가 적용됩니다. 아래 표는 요약이며 법률
자문이 아닙니다. 상업적으로 쓰기 전에 원문을 직접 확인하십시오.

## Model weights / 모델 가중치

| Model | Used for | License | Notes |
|---|---|---|---|
| [Pixal3D](https://huggingface.co/TencentARC/Pixal3D) (incl. TRELLIS.2 decoders) | shape and texture generation | MIT | |
| [DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | generator conditioning, part features | DINOv3 License (Meta) | gated; prohibited-use clauses; notice on redistribution |
| [SAM 3](https://huggingface.co/facebook/sam3) | part evidence (stage 2) | SAM License (Meta) | gated; prohibited-use clauses |
| [VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial) | depth witness (its camera estimate is not used) | VGGT License (acceptable use policy) | gated; **not** the non-commercial VGGT-1B |
| [MapAnything (apache)](https://huggingface.co/facebook/map-anything-apache) | depth witness | Apache-2.0 | |
| [Depth Anything 3](https://huggingface.co/depth-anything) (DA3-BASE) | depth witnesses | Apache-2.0 | |
| [TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) | per-view 3DGS — stage 4's evidence | MIT | Its weight repository (`ckpts/`) also carries three models of other authors, each under its own license: the FLUX.2 autoencoder `vae/flux2-vae.safetensors` (Black Forest Labs — "released under Apache 2.0", github.com/black-forest-labs/flux2), DINOv3 ViT-H `clip_vision/dino_v3_vit_h.safetensors` (DINOv3 License, as the row above) and BiRefNet `background_removal/birefnet.safetensors` (MIT) |
| [MoGe-2 ViT-L normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal) | depth witness, side-view direction | MIT | |
| [BiRefNet (general)](https://huggingface.co/ZhengPeng7/BiRefNet) | background removal | MIT | `trust_remote_code` files reviewed |
| [NAF](https://github.com/valeoai/NAF) | feature upsampling inside Pixal3D | Apache-2.0 (its repository) | fetched by torch.hub |
| [DINOv2 ViT-L/14 reg4](https://github.com/facebookresearch/dinov2) | encoder inside MapAnything | Apache-2.0 | |

Training data: as with almost every public model, some of these were trained on data whose own terms are research-only
or non-commercial (for example ImageNet, SA-1B, parts of Objaverse-XL/TexVerse, DIS5K). Whether such terms reach the
released weights is legally unsettled. The pipeline never downloads or reads that data.

학습 데이터: 공개 모델 대부분이 그렇듯, 이 중 일부는 연구·비상업 약관이 붙은 데이터로 학습됐습니다. 그 약관이 학습된
가중치에까지 미치는지는 법적으로 정해지지 않았습니다. 이 파이프라인은 그 데이터를 내려받거나 읽지 않습니다.

## Code and libraries / 코드·라이브러리

| Component | License | Notes |
|---|---|---|
| Pixal3D code, TRELLIS.2 code (o-voxel), CuMesh, FlexGEMM | MIT | built on your machine |
| VGGT code | VGGT License | |
| map-anything, Depth-Anything-3 code | Apache-2.0 | |
| PyTorch, NumPy, SciPy, scikit-image | BSD | |
| transformers, safetensors, timm, kornia, OpenCV, huggingface_hub | Apache-2.0 | |
| flash-attn | BSD-3-Clause | |
| NATTEN | MIT | |
| trimesh, einops, utils3d, CoACD | MIT | CoACD wheel: libgomp (GCC runtime exception), CDT (MPL-2.0) |
| fast-simplification (Fast-Quadric-Mesh-Simplification, Sven Forstmann) | MIT | the first cut of the closed surface; its wheel bundles libgomp (GCC runtime exception) |
| pmp-library 3.0.0 (with its bundled Eigen 3.4, MPL-2.0) | MIT | the adaptive remesher, built on your machine into runtime/bin/pmp_remesh (setup/install.sh; CMake from pip, BSD-3-Clause, for the build only) |
| easydict | LGPL-3.0 | used unmodified, dynamically |
| Blender | GPL | run as a separate program; its license does not cover your output |
| NVIDIA CUDA runtime / toolkit | NVIDIA EULA | |

**Not used:** nvdiffrast and nvdiffrec (NVIDIA non-commercial licenses), and the GPL-3.0 packages plyfile, pymeshlab and
evo. Pixal3D, o-voxel and Depth Anything 3 import them; `image_to_3d/__init__.py` answers those imports instead —
nvdiffrast with this project's rasterizer (`image_to_3d/raster.py`, pure PyTorch), evo's camera alignment with an
implementation of Umeyama (1991) written from the paper (`image_to_3d/camera/umeyama.py`, equal to evo to 1e-13), and
plyfile and pymeshlab with empty modules that raise if anything ever uses them (nothing on this pipeline's path does).
None of these packages is installed. RMBG-2.0, the non-commercial VGGT-1B, DUSt3R and MASt3R are not used either.

**쓰지 않는 것:** nvdiffrast·nvdiffrec(NVIDIA 비상업)와 GPL-3.0 패키지 plyfile·pymeshlab·evo는 설치하지 않습니다.
Pixal3D·o-voxel·Depth Anything 3이 이들을 불러오면 이 프로젝트가 대신 응답합니다. nvdiffrast는 직접 만든 래스터라이저
(`image_to_3d/raster.py`)가, evo의 카메라 정렬은 논문 수식으로 직접 작성한 Umeyama 정렬(`image_to_3d/camera/umeyama.py`,
evo와 1e-13까지 같음)이, plyfile·pymeshlab은 쓰이면 오류를 내는 빈 모듈이 맡습니다(이 파이프라인은 쓰지 않음).
RMBG-2.0, 비상업판 VGGT-1B, DUSt3R, MASt3R도 쓰지 않습니다.

## Sample sheets / 샘플 시트

`samples/*.png` are the project's own test sheets, released with the code under the same license (`LICENSE`).

## MIT-licensed code adapted in this repository / 이 저장소에 옮겨 고친 MIT 코드

Parts of `image_to_3d/generation/generate_mv.py` (the multi-view pipeline run, adapted for an 8 GB GPU) and
`image_to_3d/generation/decoder_chunks.py` (the sparse decoders computed in pieces) follow code from Pixal3D and
TRELLIS.2. Those portions remain under the MIT License of their authors:

    Copyright (c) 2026 Tencent.                      (Pixal3D, https://github.com/TencentARC/Pixal3D)
    Copyright (c) Microsoft Corporation.             (TRELLIS.2, https://github.com/microsoft/TRELLIS.2)

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
    to permit persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions
    of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
    THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
    CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
    IN THE SOFTWARE.
