# 설치 상세

`setup/install.sh` 하나로 설치합니다. 이 문서는 그 스크립트가 무엇을 하는지, 무엇을 바꿀 수 있는지, 막혔을 때 어디를
보면 되는지를 적습니다.

저장소를 받는 단계까지 한 줄로 하려면 `setup/bootstrap.sh`를 씁니다. `~/TrueShape3D`(`I3D_DIR`로 바꿈)에 저장소를
받고(이미 있으면 `git pull`), Hugging Face 토큰을 물은 뒤(`HF_TOKEN`이 있으면 묻지 않음) 같은 `install.sh`를 실행합니다.
`--no-install`이면 받기만 하고, 그 밖의 인자는 `install.sh`로 넘깁니다.

```bash
curl -fsSL https://raw.githubusercontent.com/MilokLab/TrueShape3D/main/setup/bootstrap.sh | bash
```

## 설치 스크립트가 하는 일

| 순서 | 내용 | 시간·용량(대략) |
|---|---|---|
| 확인 | x86_64, NVIDIA 드라이버, GPU 연산 능력 8.0 이상, git, g++(14 이상이면 `g++-13`을 씀), Python 3.12(venv), 빈 공간 | — |
| 외부 소스 | Pixal3D, TRELLIS.2(o-voxel), CuMesh, FlexGEMM을 검증한 커밋 하나만(이력 없이, `--depth 1`) `runtime/src/`에 받기 | 수 분 |
| CUDA 툴킷 | 시스템에 CUDA 12.4가 없으면 NVIDIA 툴킷을 root 없이 `runtime/cuda-12.4`에 설치(빌드 전용, 끝나면 지움). NVIDIA 설치 프로그램이 돌지 않는 새 배포판(Ubuntu 26.04: `libxml2.so.2` 없음)에서는 설치 파일의 부품을 그대로 풀어 조립하고, glibc 2.41 이상이면 툴킷 `math_functions.h`의 sinpi·cospi·rsqrt 선언 6개에 `noexcept`를 붙임 | 4.3 GB 다운로드 |
| `envs/main` | 생성기 본체 환경. 고정 목록(`setup/requirements-main.txt`)을 그대로 설치 | 8.7 GB |
| CUDA 확장 | CuMesh, FlexGEMM, o-voxel을 이 GPU의 연산 능력에 맞춰 빌드 | 20~60분 |
| `envs/geo` | VGGT-1B-Commercial, MapAnything | 5.9 GB |
| `envs/mono` | Depth Anything 3, MoGe-2 (FlexGEMM 한 벌을 소스에서 빌드) | 6.3 GB |
| OpenGL | 시스템에 `libOpenGL.so.0`이 없을 때만 root 없이 `runtime/syslib`에 풀기 | 수 MB |
| 가중치 | `setup/download_weights.py` — 아래 표 | 약 23 GB |

환경을 세 개로 나눈 것은 각 모델이 요구하는 패키지 버전이 서로 부딪치기 때문입니다. 세 환경 모두 PyTorch 2.6.0 + CUDA
12.4, Python 3.12입니다(NAF가 쓰는 NATTEN 0.17.5가 PyTorch 2.6용으로 3.12까지 있어서). 고정 목록은 검증한 환경을 `pip freeze`한 것이고, 설치는 의존성 해석 없이(`--no-deps`) 목록
그대로 합니다. 환경 크기는 세 환경이 함께 쓰는 `envs/shared`(약 5.2 GB, PyTorch·CUDA 라이브러리)를 각각에 더한 값이고, 실제로는 한 번만 설치됩니다.
모델 저장소들의 데모·벤치마크용 패키지(open3d, gradio, rerun, pyarrow, pandas)는 넣지 않습니다(11-02: 빼고 돌린 증인 넷의 출력이 같았음).

중간에 실패하면 그냥 다시 실행하면 됩니다. 끝난 단계는 `runtime/.done_*` 표시로 건너뜁니다. 환경 하나를 처음부터 다시
만들려면 `runtime/envs/<이름>`과 `runtime/.done_env_<이름>`을 지우고 실행합니다.

## 가중치

| 모델 | 받는 곳 | 크기 | 승인 |
|---|---|---|---|
| Pixal3D 다중 시점(흐름 모델 4개 + 디코더) | `runtime/weights/Pixal3D` | 12.7 GB(받을 때는 fp32 원본을 한 파일씩 받아 변환) | — |
| TRELLIS.2 형상 인코더(텍스처를 최종 형상 위에 만들 때) | `runtime/weights/Pixal3D/ckpts` | 0.7 GB | — |
| DINOv3 ViT-L/16 | `runtime/weights/native/facebook--dinov3-vitl16-pretrain-lvd1689m` | 0.6 GB | 필요 |
| BiRefNet | `runtime/weights/birefnet_general` | 0.4 GB | — |
| SAM 3 | `runtime/weights/native/facebook--sam3` | 1.6 GB | 필요 |
| VGGT-1B-Commercial | `runtime/weights/native/facebook--VGGT-1B-Commercial` | 2.3 GB | 필요 |
| MapAnything (apache) | `runtime/weights/native/facebook--map-anything-apache` | 2.3 GB | — |
| DA3-BASE | `runtime/weights/native/depth-anything--DA3-BASE` | 0.25 GB | — |
| MoGe-2 | `runtime/weights/native/Ruicheng--moge-2-vitl-normal` | 0.6 GB | — |
| NAF, DINOv2 | torch 허브 캐시 | 1.2 GB | — |

SAM 3, VGGT, MapAnything, DA3, MoGe-2는 Hugging Face 캐시(기본 `~/.cache/huggingface`, 다른 디스크면 설치와 실행 모두에서
`HF_HOME`)로 받은 뒤, DINOv3와 함께 fp16 사본으로 바꿔 `runtime/weights/native/`에 두고 fp32 원본은 지웁니다
(`tools/native_hf.py`, 크기 절반). 모델은 매개변수를 fp32로 만들고 저장된 값을 그 안에 올려 담으므로 계산은 그대로이고,
값의 반올림만 달라집니다(11-02 검증: 깊이 차이 중앙값 0.02~0.23 %, VGGT 카메라 0.001° 이내, SAM 3 같은 인스턴스·마스크
IoU 0.998 이상, DINOv3 특징 코사인 0.999996 이상). 범위를 벗어나거나 아주 작은 상수뿐인 텐서는 fp32로 남깁니다.
같은 Hugging Face 캐시를 다른 설치와 함께 쓰는 PC라면 `I3D_KEEP_ORIGINALS=1`로 원본을 남기세요(지우면 그쪽에서도 사라짐).
실행할 때는 모델을 오프라인으로 읽습니다(`HF_HUB_OFFLINE=1`). 받는 일은 설치 때만 합니다.

### DINOv3를 Meta에서 받기

Hugging Face의 DINOv3는 Meta가 직접 승인합니다. 승인이 오지 않으면 Meta 사이트
(<https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/>)에서 신청해 받은 원본
`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`를 `runtime/weights/`에 넣고, `setup/download_weights.py`를 다시
실행합니다. transformers에 들어 있는 공식 변환 스크립트로 바꾸고, 공식 기대값과 대조해 틀리면 멈춥니다
(`tools/convert_dinov3.py`). 이 과정은 CPU만 쓰고 1~2분 걸립니다.

## 폴더와 환경변수

모든 경로는 `image_to_3d/paths.py` 한 곳에서 정합니다. 기본은 저장소 안의 `runtime/`입니다.

| 환경변수 | 기본값 | 뜻 |
|---|---|---|
| `I3D_HOME` | `<저장소>/runtime` | 환경·소스·가중치를 둘 폴더. 다른 디스크로 옮길 때 |
| `I3D_PY`, `I3D_GEO_PY`, `I3D_MONO_PY` | `runtime/envs/{main,geo,mono}/bin/python` | 환경을 따로 둔 경우 |
| `I3D_PIXAL3D` | `runtime/src/Pixal3D` | Pixal3D 소스 |
| `P3D_WEIGHTS`, `DINO_WEIGHTS`, `BIREFNET_DIR` | `runtime/weights/…` | 가중치 폴더 |
| `I3D_NATIVE` | `runtime/weights/native` | 받은 모델의 fp16 사본 폴더(없는 모델은 Hugging Face 캐시에서 읽음) |
| `I3D_KEEP_ORIGINALS` | 없음 | 1이면 fp16 사본을 만든 뒤에도 원본을 지우지 않음 |
| `I3D_JOBS` | `<저장소>/jobs` | 웹 화면의 작업 폴더 |
| `I3D_HOST` | `127.0.0.1` | 웹 화면이 접속을 받는 주소. 기본은 이 컴퓨터만(로그인이 없는 페이지라서). 같은 네트워크의 다른 기기에서 쓰려면 `0.0.0.0` |
| `I3D_RESIDENT`, `I3D_MODEL_IDLE` | 1, 900 | 웹 화면이 켜져 있는 동안 시트 판별 모델(BiRefNet·DINOv3·MoGe-2)을 CPU 메모리에 올려 둠(약 3 GB). 업로드가 이 초만큼 없으면 내려놓음. 0이면 업로드마다 새로 읽음 |
| `SAM3_SERVER_GB` | 20 | 이 GB 이상의 RAM이면 부품 단계의 SAM 3를 생성 단계 동안 CPU에 미리 올려 둠(전용 모델 서버, 부품 단계 뒤 끔). 0이면 끔 |
| `PMP_CPU_MAX`, `PMP_MIN`, `PMP_TIMEOUT` | 600, 60, 1800 | 적응형 리메싱의 시간 제한: 리메셔가 쓴 CPU 시간 기준으로 입력 면 수에 맞춰 60~600초(게임 등 다른 부하로 늘어나는 경과 시간과 무관), 경과 시간 1800초는 마지막 안전장치. 넘으면 리메싱 없이 진행 |
| `BLENDER` | 자동 | Blender 실행 파일. 없으면 `PATH`의 `blender`, WSL에서는 Windows의 `C:\Program Files\Blender Foundation\Blender *` 중 가장 새 버전 |
| `I3D_FONT` | 자동 | 검토 그림 글꼴. 맑은 고딕(Windows) → Noto Sans CJK → DejaVu 순 |
| `HF_HOME`, `HF_TOKEN` | Hugging Face 기본 | 캐시 위치, 토큰 |
| `MAX_JOBS` | 2 | 설치 때 CUDA 확장 병렬 컴파일 수(하나에 RAM 2~4 GB) |
| `I3D_BASE_PY` | `python3.12` | 환경을 만들 Python 3.12 (conda·uv도 가능) |
| `I3D_KEEP_CUDA` | 없음 | 1이면 설치한 CUDA 툴킷을 지우지 않음 |

생성 단계의 세부 스위치(토큰 상한 `TOKEN_CAP`, 시드 `SEED` 등)는 각 모듈 머리말과 `docs/STEPS.md`에 있습니다.

## 같은 시드인데 결과가 조금 다를 때

생성 단계의 희소 합성곱(FlexGEMM)은 처음 만나는 크기마다 GPU 커널 여러 개의 속도를 재서 가장 빠른 것을 고르고, 그 선택을
`runtime/src/Pixal3D/autotune_cache.json`에 남깁니다. 고른 커널에 따라 더하는 순서가 달라 부동소수 결과가 미세하게 달라지고,
생성 모델은 그 차이를 키웁니다. 그래서 같은 시트·같은 시드라도 **다른 GPU, 또는 처음 실행할 때는** 형상이 조금 다르게
나옵니다(같은 물체의 다른 표본 수준). 같은 PC에서 같은 입력을 다시 돌리면 기록된 선택을 쓰므로 결과가 같습니다.
검증 기록: 새로 설치한 환경에 원래 PC의 이 파일을 넣으면 생성 결과가 바이트 단위로 같았습니다.
생성 뒤의 메쉬 후처리 첫 단계(CuMesh의 GPU 면 줄이기)는 스레드들이 동시에 변을 합치므로 같은 입력에도 실행마다 면 수가
조금씩 다릅니다(같은 메쉬로 세 번: 301,920 / 302,194 / 303,998면). 그래서 최종 메쉬와 검증 항목의 값은 같은 시드여도 실행마다
조금 다를 수 있습니다.

## 문제 해결

**`Python 3.12 missing` / `... is not a Python 3.12 with venv`** — Ubuntu 26.04에는 3.12 패키지가 없습니다. conda로
`conda create -n py312 python=3.12` 뒤 `I3D_BASE_PY=$(conda run -n py312 which python)`, 또는 uv로 `uv python install 3.12`.
Ubuntu 24.04처럼 3.12가 기본인 배포판은 `sudo apt install python3.12-venv`.

**`g++ … is newer than CUDA 12.4 takes`** — CUDA 12.4의 nvcc는 g++ 13까지만 받습니다. `sudo apt install gcc-13 g++-13`.

**CUDA 확장 빌드 중 메모리 부족·멈춤** — `MAX_JOBS=1 setup/install.sh`. WSL이라면 `.wslconfig`의 `memory`도
확인하세요.

**`compute capability … needs 8.0+`** — FlashAttention 2가 Ampere(RTX 30) 이상만 지원합니다. 더 오래된 GPU는
지원하지 않습니다.

**`Blender not found`** — Blender를 설치하거나 `BLENDER=/경로/blender`를 지정합니다. 리눅스는 blender.org의 tar
파일을 풀어서 써도 됩니다.

**가중치 단계의 `no access (GatedRepoError)`** — 해당 모델 페이지에서 사용 신청이 승인됐는지, 같은 계정으로
로그인했는지 확인하고 `setup/download_weights.py`만 다시 실행합니다:
`PYTHONPATH=. runtime/envs/main/bin/python setup/download_weights.py`

**VRAM 부족(out of memory)** — 텍스처 단계는 메모리가 모자라면 스스로 다시 시도합니다(디코더를 나눠 계산, 그래도 모자라면
텍스처 해상도를 1024에서 128씩 낮춰 512까지 — 넓은 벽·면이 많은 건물에서 일어남). 그래도 실패하면 같은 형상으로는 다시
돌려도 같으니, 작업을 새로 넣어 형상을 새로 만드세요. 다른 GPU 프로그램(게임, 브라우저의 하드웨어 가속 등)을 끄세요. 그래도 부족하면
`TOKEN_CAP`을 낮춥니다(기본 8,000. 낮을수록 형상 해상도가 내려갑니다). 웹 화면에서 GPU를 고르면 그 VRAM에 맞춰 형상·텍스처 토큰 상한(`TOKEN_CAP`, `TEX_TOKEN_CAP`)이 비례해 커지고, VRAM 16 GB·RAM 32 GB 이상이면 깊이 증인 모델 두 묶음을 동시에 돌립니다(`GPU_GB`, `WITNESS_PARALLEL_GB`; 11-18).

**Windows에서 `asset_maker.cmd`가 바로 닫힘** — 설치가 끝나지 않은 경우입니다. 창에 남은 메시지를 확인하세요.
저장소가 기본 WSL 배포판이 아닌 곳에 있으면, 탐색기에서 `\\wsl.localhost\<배포판>\...` 경로로 들어가 실행하면 그
배포판을 씁니다.

## 8 GB GPU를 위해 공식 Pixal3D와 다르게 한 것

| 항목 | 공식 | 여기 | 이유 |
|---|---|---|---|
| 흐름 모델 적재 | 시작할 때 전부 RAM에 | 단계가 GPU로 옮길 때 읽고, 끝나면 버림 | 4개 22 GB > RAM |
| 가중치 자료형 | fp32 파일을 읽을 때마다 bf16으로 변환 | 미리 변환한 사본(`ckpts_native`) | 같은 값, 파일 절반, 읽기 빠름 |
| DINOv3 | 단계별 추출기 4개가 각자 적재 | 한 벌을 공유 | 중복 4.8 GB |
| 형상·텍스처 조건 | 64³ 격자 전체에 투영 후 선택 | 복셀 위치에서만 투영 | 시점당 2 GiB |
| NAF 업샘플 | 1024² × 1,024채널 한 번에 | 헤드·채널 묶음별로 업샘플해 바로 샘플 | 시점당 4.3 GB. 헤드끼리 섞이지 않아 수식상 동일 |
| 디코더 | 한 번에 | 나눠 계산(`generation/decoder_chunks.py`) | 최대 메모리 |
| 고해상도 토큰 | 상한 49,152 | 상한 8,000(`TOKEN_CAP`), 넘으면 해상도를 128씩 낮춤 | 8 GB 카드 |
| 배경 제거 | RMBG-2.0 | BiRefNet | RMBG-2.0은 비상업 라이선스 |
| 래스터라이저 | nvdiffrast | `image_to_3d/raster.py`(순수 PyTorch) | nvdiffrast는 비상업 라이선스 |

## TripoSplat (11-16 삭제)

10-26부터 4단계 근거로 쓰던 TripoSplat(시점별 3DGS)은 11-16에 파이프라인에서 뺐습니다. 투표와 닫기의 구멍 메우기는
깊이 증인이 맡습니다(`evidence/ballot_roles.py`). 이전 설치에 남은 `runtime/src/TripoSplat`(가중치 3.6 GB 포함)은 지워도 됩니다.
