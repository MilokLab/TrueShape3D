# TrueShape3D

**그림에서 형상이 살아 있는 3D 에셋을 만드는 로컬 생성기**입니다. 한 물체를 여러 방향에서 그린 그림(턴어라운드 시트 — 정면·측면·
후면·평면도)이나 정면 그림 한 장을 넣으면, 실제 크기(미터)에 맞춘 닫힌 솔리드에 가까운 메시와 텍스처, LOD를 만듭니다.
게임 에셋은 물론 3D 프린팅이나 물리 시뮬레이션처럼 형상 자체가 중요한 곳을 목표로 합니다. 결과와 함께 단계별 검토 그림
(`summary.png`)과, 물리 계산용 메타데이터(질량 특성·충돌 경계)가 보이는 형상과 얼마나 다른지 보여 주는 형상 분석이 나옵니다.
그림 한 장만 넣으면 보이지 않는 면은 생성 모델이 추측합니다.

생성 모델([Pixal3D](https://github.com/TencentARC/Pixal3D)) 앞뒤에 그림을 읽는 단계가 붙어 있습니다. 시트에서 시점별
그림과 카메라를 찾고, 깊이 증인 네 모델의 시점별 깊이를 있음·없음·모름의 증거로 모아 한 곳에서만
결정합니다(못 본 시점은 "없음"을 말하지 않음). 그 뒤 원래 그림과 대조해 디테일을 고치고 정렬합니다. 단계 설명은 [docs/OVERVIEW.md](docs/OVERVIEW.md)에 있습니다.

[English](README.md) · 이 문서는 한국어판입니다. 새 내용은 영문판이 먼저입니다.

## 필요한 것

| 항목 | 내용 |
|---|---|
| OS | Linux x86_64, 또는 Windows 10/11의 WSL2 (검증: WSL2 Ubuntu 26.04. v0.1.0은 22.04에서 검증) |
| GPU | NVIDIA RTX 30 시리즈 이상, VRAM 8 GB 이상 (검증: RTX 3060 Ti 8 GB). FlashAttention 2 때문에 20 시리즈 이하는 안 됩니다 |
| RAM | 16 GB 이상 (32 GB 권장). 아래 실측의 최대는 약 14~16 GB입니다(RAM 23~24 GB 기기, 깊이 증인 단계에서 VGGT를 CPU로 함께 돌릴 때). RAM이 22 GB 미만이면 그 병행을 하지 않아 덜 씁니다 |
| 디스크 | 설치 후 약 34 GB(실행 환경 약 10.5 GB + 가중치 약 23 GB — 받은 모델은 fp16 사본으로 바꾸고 원본은 지움, 부분별 실측의 합산 추정), 설치 중 그보다 몇 GB 더, 작업 하나에 1 GB 안팎(끝나면 중간 파일을 지움) |
| 프로그램 | git, gcc/g++ 11~13(기본 컴파일러가 더 새것이면 — Ubuntu 26.04는 15 — `gcc-13`/`g++-13`을 함께 설치), Python 3.12(venv 포함), [Blender](https://www.blender.org/download/) (5.0에서 검증) |
| 계정 | Hugging Face 계정. 승인이 필요한 모델 세 개를 받는 데 씁니다(아래 2번) |

WSL은 기본으로 Windows RAM의 절반만 씁니다. 16 GB PC라면 `%UserProfile%\.wslconfig`에 `[wsl2]`와 `memory=12GB`를 적고
`wsl --shutdown` 뒤 다시 켜 주세요. Blender는 Windows에 기본 위치로 설치하면 WSL 안에서 저절로 찾습니다.

## 설치

**0. 준비** — Ubuntu에서 `sudo apt install git build-essential gcc-13 g++-13`. Python 3.12도 필요합니다. Ubuntu 26.04에는
3.12 패키지가 없으니 conda(`conda create -n py312 python=3.12`, 제가 쓴 방법)나 uv(`uv python install 3.12`)로 받고, 설치할 때
`I3D_BASE_PY=<그 python 경로>`로 넘깁니다. `PATH`에 `python3.12`가 있으면 저절로 찾습니다.

**1. 저장소 받기** (WSL을 쓰면 WSL 안에서. Windows 드라이브(`/mnt/c`)보다 WSL 안이 훨씬 빠릅니다)

```bash
git clone https://github.com/MilokLab/TrueShape3D.git
cd TrueShape3D
```

**2. Hugging Face 준비** — 아래 세 모델은 페이지에서 사용 신청을 하고 승인을 받아야 내려받을 수 있습니다. 승인은 바로
되기도 하고 며칠 걸리기도 합니다.

- [facebook/sam3](https://huggingface.co/facebook/sam3)
- [facebook/VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial)
- [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
  — Meta 사이트에서 원본(`.pth`)을 받는 방법도 있습니다([docs/SETUP.md](docs/SETUP.md#dinov3를-meta에서-받기))

그다음 [Access Tokens](https://huggingface.co/settings/tokens)에서 **Read** 권한 토큰을 만들어 둡니다. 설치할 때
환경변수로 넘기거나(`HF_TOKEN=hf_...`), 설치 뒤 `runtime/envs/main/bin/hf auth login`으로 로그인합니다.

**3. 설치 스크립트** — 실행 환경 세 개(PyTorch 등 세 환경이 같은 버전으로 쓰는 패키지는 `envs/shared`에 한 번만), 외부 소스, CUDA 확장 빌드, 가중치를 `runtime/`에 받습니다(합계 약 33 GB).
네트워크와 CPU에 따라 1~2시간 걸립니다. 중간에 실패하면 다시 실행하세요. 끝난 단계는 건너뜁니다.

```bash
HF_TOKEN=hf_... setup/install.sh
```

시스템에 CUDA 12.4 툴킷이 없으면, 빌드용으로 `runtime/cuda-12.4`에 내려받아 쓰고(4.3 GB) 빌드가 끝나면 지웁니다.
자세한 내용과 문제 해결은 [docs/SETUP.md](docs/SETUP.md)에 있습니다.

## 실행

**웹 화면** — Windows에서는 저장소 폴더의 `asset_maker.cmd`를 더블클릭합니다(탐색기 주소창에
`\\wsl.localhost\Ubuntu-26.04\home\<사용자>\TrueShape3D`처럼 들어가면 보입니다). 리눅스에서는 `./asset_maker.sh`를
실행합니다. 브라우저에서 <http://localhost:8765>가 열립니다.

시트를 끌어다 놓으면 시점 그림을 찾아 상자로 보여 줍니다. 역할(정면·측면·후면·평면)을 확인하고 형상 생성을 누르고,
형상을 본 뒤 텍스처를 누릅니다. 작업은 `jobs/<작업>/`에 쌓이고, 저장 폴더를 지정하면 끝난 결과(`lod0.glb`·`lod1.glb`·`shape.glb`·`summary.png`, 형상 분석 수치 `analysis.json`과 충돌용 볼록 조각 `convex.glb`)가 거기에 복사됩니다. 입력 칸에 `.glb`를 넣으면 다른 도구의 에셋도 작업으로 불러와, 작업 목록의 [형상 분석]으로 같은 항목을 분석·검증할 수 있습니다(미터·Y 위로 읽음, 그림이 본 곳 항목은 없음). 불러온 glb도 [형상 생성]으로 닫고 줄이고 다듬을 수 있고, [텍스처 생성]으로 원본 색을 새 UV에 다시 구워 LOD까지 만듭니다. 분석이 없는 예전 작업도 같은 버튼으로 만듭니다. 「검증」 탭은 3D 프린팅·PC/WebGL·모바일·물리 용도별로 필요한 항목(수밀·비다양체·자기교차, UV 겹침·늘어남, 삼각형·텍스처 메모리, 충돌체·질량 특성 등)의 통과 여부를 보여 주고(`asset_check.json`), 설정의 「LOD 면 수」로 LOD 단계와 면 수를 정합니다(예: `100000,30000,5000`).
glb는 입력 칸 아래의 [glb 불러오기] 버튼으로도 넣을 수 있습니다. 화면은 한국어입니다.

**셸에서**

```bash
runtime/envs/main/bin/python -m image_to_3d.make_asset samples/spaceshuttle.png out/spaceshuttle --length 34 \
    --boxes samples/spaceshuttle_boxes.json
runtime/envs/main/bin/python -m image_to_3d.make_asset samples/owl.png out/owl --length 1 --boxes samples/owl_boxes.json
runtime/envs/main/bin/python -m image_to_3d.make_asset "samples/pickup truck.png" out/pickup --length 5.9
```

`--length`는 물체의 실제 길이(m)입니다. 옵션 전체는 `image_to_3d/make_asset.py` 머리말에 있습니다.

| `--quality` | 뼈대 | 형상 | 형상 정밀 | 텍스처 |
|---|---|---|---|---|
| `low` (기본) | 32³ | 512 | 1536 → 토큰 상한에 맞춰 자동 | 형상과 같음 |
| `high` | 64³ | 1536 → 토큰 상한에 맞춰 자동(최저 1024) | — | 형상과 같음 |

**해상도는 물체에 맞춰 정해집니다.** 형상 정밀 단계는 1536에서 시작해, 형상 토큰이 상한(`TOKEN_CAP`, 기본 8,000 — 8 GB
카드에 맞춘 값)을 넘으면 128씩 낮춥니다. 가늘고 긴 물체(선박 등)는 1536까지 올라가고, 크고 꽉 찬 물체는 1024 이하로
내려갑니다. 뒤따르는 닫힌 면 만들기와 면 수 감축도 그 해상도를 따라갑니다.

**실측 (RTX 3060 Ti 8 GB, WSL2):**
- 형상만(`low`, 텍스처·LOD 제외), 시트 7종 × 28회, 2026-11-28: 평균 약 11분(7~17분), VRAM 최대 약 5.5 GB(이 프로그램 몫),
  RAM 최대 약 14 GB(RAM 23 GB 기기, 증인 단계의 VGGT CPU 병행 포함).
- 처음부터 끝까지(복엽기 4시점, `low`, 텍스처·LOD 포함), 2026-11-18: 약 16분, RAM 최대 약 16 GB(RAM 24 GB 기기).

RAM 16 GB 기기(WSL 12 GB)에서는 실측하지 않았습니다. 그 경우 VGGT CPU 병행과 SAM 3 미리 올려 두기는 꺼지고 차례로 돕니다.

## 구성

| 위치 | 내용 |
|---|---|
| `asset_maker.cmd`, `asset_maker.sh` | 웹 화면 실행 |
| `setup/` | 설치 스크립트, 가중치 다운로드, 세 환경의 고정 패키지 목록 |
| `image_to_3d/make_asset.py` | 시트 한 장 → 에셋, 단계를 차례로 실행 |
| `image_to_3d/webui.py` | 로컬 웹 화면 |
| `image_to_3d/paths.py` | 실행 환경·가중치·Blender·글꼴 위치(환경변수로 바꿈) |
| `image_to_3d/views/` | 시트 읽기, 배경 제거(BiRefNet), 시점 그림 준비 |
| `image_to_3d/camera/` | 카메라 정합, 깊이 증인(VGGT·MapAnything·Depth Anything 3·MoGe-2) |
| `image_to_3d/structure/` | 시점 사이 구조 대응 |
| `image_to_3d/evidence/` | 4단계 통합 결정(깊이 증인의 역할별 투표)과 닫기용 합의 깊이 |
| `image_to_3d/generation/` | Pixal3D 다중 시점 생성(8 GB용 메모리 절약) |
| `image_to_3d/parts/`, `repair/` | 부품 나누기·관계, 원본 대조 수리 |
| `image_to_3d/mesh/`, `blender/`, `output/` | 메시 마감(면 줄이기, Blender 마무리), 텍스처 굽기·검토 그림·형상 분석 |
| `docs/` | `OVERVIEW.md` 단계 설명, `STEPS.md` 단계별 모듈, `SETUP.md` 설치 상세 |
| `tools/` | 가중치 변환(DINOv3·Pixal3D, 받은 모델의 fp16 사본 `native_hf.py`) |
| `samples/` | 입력 시트 예시 다섯 장(복엽기·요트·픽업트럭·스페이스셔틀·부엉이), 웹에서 확정한 시점 상자(`*_boxes.json`) |

## 라이선스

**소스 공개, 비상업 무료.** 이 저장소의 코드는 [PolyForm Noncommercial License 1.0.0](LICENSE)입니다. 개인 학습·연구·취미,
교육·공공 연구·비영리 기관은 자유롭게 쓰고 고치고 비상업으로 다시 배포할 수 있습니다. 유료 게임·판매용 상품·클라이언트 납품
등에 쓸 에셋을 만들려고 생성기를 쓰거나, 생성기를 유료 서비스로 제공하는 등 **상업적 목적의 사용은 별도 허가**가 필요합니다.
기준과 문의 방법은 [COMMERCIAL.md](COMMERCIAL.md)에 있습니다. OSI 정의의 오픈소스 라이선스는 아닙니다.
별도 고지가 있는 제3자 코드에는 그 코드의 라이선스가 적용됩니다(일부 MIT 코드 — 범위와 저작권 고지는
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

모델 가중치와 외부 코드는 설치할 때 각자의 배포처에서 받으며, 각자의 라이선스가 적용됩니다. 일부 모델(DINOv3, SAM 3,
VGGT-1B-Commercial)은 금지 용도 조항이 있습니다. 정리는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있습니다.
**Built with DINOv3** — 생성 조건과 부품 특징에 Meta의 DINOv3를 씁니다([DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license)).
기여 방침은 [CONTRIBUTING.md](CONTRIBUTING.md)에 있습니다(이슈는 환영, 풀 리퀘스트는 지금은 받지 않음).

---

## English summary

A local generator that turns drawings — a turnaround sheet (front, side, rear and top views on one image) or a single
front view — into a 3D asset whose shape holds up: a textured mesh at real size (metres) with LODs, for games as well as
3D printing and physics, plus a review picture and a shape analysis that shows how far the metadata a simulation
computes with (mass properties, the collision boundary) stands from the visible mesh. Around the generative model
(Pixal3D, multi-view) it reads the drawing: finds the views and their cameras, then gathers evidence — the per-view depths of four
depth witnesses, each voting in its role — as present / absent / unknown, and
decides in one place only (a view that did not see a spot never says it is absent). Then detail fixes and alignment
against the drawing. The web page is in Korean.

**Requirements:** Linux x86_64 or WSL2, NVIDIA RTX 30 series or newer with 8 GB+ VRAM, 16 GB+ RAM, about 34 GB of disk (a few GB more during the install),
git, gcc/g++ 11–13 (`gcc-13` beside a newer default), Python 3.12 with venv (`I3D_BASE_PY`), Blender (tested with 5.0), and a Hugging Face account with access to
`facebook/sam3`, `facebook/VGGT-1B-Commercial` and `facebook/dinov3-vitl16-pretrain-lvd1689m`.

```bash
git clone https://github.com/MilokLab/TrueShape3D.git && cd TrueShape3D
HF_TOKEN=hf_... setup/install.sh        # 1–2 h, everything into runtime/
./asset_maker.sh                        # http://localhost:8765 (Windows/WSL: double-click asset_maker.cmd)
```

Measured on an RTX 3060 Ti 8 GB (WSL2): the shape only (`low`, no texture or LODs), 7 sheets × 28 runs, 2026-11-28 — about
11 min on average (7–17 min), about 5.5 GB VRAM, about 14 GB RAM (a 23 GB machine, VGGT run on the CPU alongside the
witnesses); end to end with texture and LODs (a biplane's four-view sheet), 2026-11-18 — about 16 min, about 16 GB RAM.
A 16 GB machine was not measured; there the CPU run alongside and the SAM 3 preload are off.
**Built with DINOv3** — Meta's DINOv3 conditions the generator and gives the part features ([DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license)).
**License:** source-available, free for noncommercial use — [PolyForm Noncommercial 1.0.0](LICENSE). Using the
generator for a commercial purpose (for example to make assets for a paid game, products for sale or client work, or
offering it as a paid service) needs a separate license — see [COMMERCIAL.md](COMMERCIAL.md). Third-party code with
its own notice stays under its own license (some MIT portions — scope and copyright notices in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); models and other third-party code are downloaded from their own
sources under their own licenses.
