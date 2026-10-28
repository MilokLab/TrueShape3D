# 단계별 모듈 (`image_to_3d/make_asset.py`의 STEPS 순서)

각 단계는 따로 된 프로세스로 돕니다: `python -m image_to_3d.<폴더>.<모듈>` (프로젝트 루트가 PYTHONPATH, `image_to_3d/__init__.py`의 `step()`).
중간부터 다시 돌릴 때는 `--from <단계>`, 거기서 멈출 때는 `--until <단계>`. 각 단계가 왜 있는지는 [OVERVIEW.md](OVERVIEW.md).
웹 화면의 두 버튼은 형상(`--until sheet`)과 텍스처(`--from texture`)입니다.

| 단계 | 모듈 | 하는 일 |
|---|---|---|
| panels | `views/panels.py` (+ `views/mask.py`, `views/view_depth.py`(envs/mono)) | 시트에서 시점 그림 찾기(`--boxes`로 손 지정 가능), 역할·측면 방향 판별 |
| views | `views/prepare_views.py` (+ `views/thin.py`) | 배경 제거·바닥 그림자 제거·리그(`camera/rig_4views.json`)에 맞춰 배치 |
| cameras | `camera/cameras.py`, `camera/view_pitch.py` | 0단계: 그림 자체 기울기, 1:3 평면도·후면 90° 돌림(근거가 약하면 리그 유지, 평면도 돌림의 판정 여유가 0.02 미만이면 웹 화면이 멈추고 방향을 물음 — `--ask-plan`, 고르면 `top_rot`·`CAM_FIXED`), 내려본 각도(`CAM_PITCH`) |
| witness | `camera/geo_cameras.py`, `camera/geo_witness.py`(envs/geo, envs/mono) | 깊이 증인 넷(VGGT 시점별·MapAnything·DA3·MoGe-2) — 깊이만 쓰고 카메라 추정은 쓰지 않음. RAM이 `WITNESS_OVERLAP_GB`(32) 이상이면 VGGT(CPU)를 GPU 증인과 동시에 |
| struct | `structure/struct_stage.py` (+ `structure/structure_map.py`) | S단계: 시점별 구조 대응·공유 치수(기본 경로에서는 기록·검사용) |
| generate | `generation/generate_mv.py` (+ `generation/diag.py`, `generation/decoder_chunks.py`) | 투표함 + 1차 생성: Pixal3D 다중 시점 생성, 복셀마다 시점별 특징을 가시성 3상태(보임·가려짐·모름, `FUSE_VIS`)로 섞음(`ballot.png`), 형상만 — low 32³→512→1536, high 64³→1536(둘 다 토큰 상한에 맞춰 128씩 낮춤, high는 최저 1024). 형상 잠재의 시작 노이즈는 칸 좌표로 정해짐(`KEYED_NOISE`). 시드: 후보(`SEED_PICK`, 웹 화면 「시드 후보 수」, 기본 5)의 32³ 뼈대만 12스텝으로 뽑아 하나를 고르고(약 75초), 고른 시드를 `make_asset.json`의 `seed_used`에 기록해 4단계 재생성·텍스처까지 같은 시드로. `--seed`로 고정하면 고르기 없음 |
| splat | `evidence/splat.py` (TripoSplat, `runtime/src/TripoSplat`) | 그린 시점마다 3DGS(262 144개, 40스텝), 그 시점 카메라를 향한 면 조각만 깊이 근거로 → `splat/` |
| integrate | `evidence/integrate.py` | 4단계 통합: 1차 형상을 각 시점 카메라에서 3DGS 면 조각·깊이 증인과 대조해 32³ 칸마다 있음·없음·모름, 칸을 더하거나 뺌 → `integrate/structure.npz`, `evidence.png` |
| regen | `generation/generate_mv.py` (`SS_COORDS`) | 4단계 재생성: 바뀐 칸이 있을 때만 그 구조로 다시 생성(없으면 1차 형상 그대로) |
| parts | `parts/part_split.py` (+ `parts/parts.py`) | 부품 라벨(DINOv3 과잉 분할 → SAM 3 부품 단어 증거로 병합) |
| relations | `parts/relations.py` | 증인·관계·제자리 검사, 기준틀·몸통선·구조 이름 |
| repair | `repair/candidates.py`, `repair/repair_merge.py`, `repair/stage6_shape.py` | 5단계 디테일: 티끌 지우기(크기 기준), 떨어진 조각·가는 부재는 홀로 보이는 두 시점이 그림에 없다고 하고 반대가 없을 때만 지우기, 중복 합침, 판을 기본 도형으로 다시 만들기, 정면으로 보이는 판 면은 그림이 빈 시점이 `ST_FACECUT_VIEWS`(2)개 이상일 때만 자름 → `s5d/` |
| shape | `repair/stage6_shape.py` | 6단계 검사·정렬: 짝 부품·중심선·높이 정렬을 부드러운 감쇠로 옮기고(`ST_FADE`), 면 찢어짐·계단이 없을 때만(`ST_SHEAR`) 채택 → `s6/` |
| solidify | `mesh/solidify.py` | 이중 껍질 → 닫힌 단일 면. 표면은 듀얼 컨투어링으로 뽑음(`SOLID_EXTRACT=dc`, 기본) — 칸마다 꼭짓점을 생성기 평면(두께만큼 띄움)이 만나는 곳에 두어 곧은 모서리와 꼭짓점을 지킴(마칭 큐브는 `SOLID_EXTRACT=mc`) |
| rails | `mesh/simplify.py`, `mesh/cull_hidden.py`, `mesh/rails.py`, `mesh/cut_near.py` | GPU QEM 대리 메시에서 난간 검출·직선 경로, 원 메시에서 잘라냄 |
| qem | `mesh/qem_search.py` (fast-simplification) | 면 줄이기. 면 수는 형상마다 남는 오차로 정함: 원본(닫힌 표면)을 한 번 읽어 fast-simplification으로 면 수를 좁혀 가며(한 번 3~5초) 양방향 표면 거리 p95·p99·p99.9와 16³ 구역별 p99가 허용 오차(닫힌 표면 격자 칸 단위 0.15·0.25·0.45·0.5칸 — 100 m 물체에서 p99 약 2.5 cm, 국소 약 5 cm) 안인 가장 적은 면 수, 그 결과가 qem.ply. 물체당 30~50초. `QEM_PROBE=blender`면 예전 Blender 탐색, `QEM_FINAL=blender`면 찾은 면 수로 Blender가 한 번 줄임, `QEM_FACES=<면 수>`면 고정 목표. 안 보이는 면은 지우지 않음 |
| denoise | `mesh/surface_denoise.py` (qem 단계 안) | 면 줄이기 결과의 격자 칸 크기 잔 계단 지우기: Rolling Guidance 법선 필터(Wang et al. 2015)로 법선을 거른 뒤 꼭짓점을 맞춤(이동 상한 0.5칸) — 큰 형상과 꺾임은 그대로(`POST_DENOISE=0`이면 끔). 결과 `hull.ply`가 노멀 맵의 원본 |
| tubes | `blender/blender_fix.py`(Blender) | 최종 메시 만들기: 가까운 꼭짓점 합치기·대칭·법선 정리, 1° 안의 같은 평면 면을 합쳐 다시 삼각형으로(`POST_PLANAR`, 원래 표면 대비 오차는 면 줄이기 허용치 안), 직선 난간을 실제 굵기 관으로 |
| lines | `mesh/lines.py` (+ `camera/geo_cameras.py`) | 가는 선·빠진 부재를 시점이 동의하는 곳만 실제 굵기로(1:3) |
| sheet | `camera/cameras.py`(check), `camera/verify.py`, `output/review_stages.py` (+ `output/review_render.py`) | 시점별 IoU 기록, `verify.json` = 구조물 보존율·구조물 재투영·접지/대칭/조각 수(실루엣은 보조, 보고만), `summary.png` = 입력 시점·1차 형상(투표함)·4단계·5단계·6단계·최종을 맞춘 카메라 + 비스듬히 두 각도로 |
| analysis | `output/shape_analysis.py` | 형상 분석: 최종 메시에서 질량 특성(부피·질량·무게중심·관성)과 충돌 경계(볼록 조각과 보이는 면과의 차이) 두 그룹 → `analysis/`. 웹 화면 「형상 분석」 탭은 보여 주기만(밀도 `ANA_DENSITY`, 기본 1000 kg/m³). 실패해도 작업은 계속 |
| texture | `generation/generate_mv.py` (`TEX_FROM`) | 4단계가 채택한 형상의 잠재 위에 1024 텍스처 흐름 → 색·재질 볼륨 |
| bake | `output/bake.py` (+ `output/texture_color.py`, `output/normal_bake.py`) | 음영 법선을 30° 넘는 꺾임에서 나누고 큰 면 쪽으로 가중(`output/shade_normals.py`, `SHADE_SHARP`, 꼭짓점 위치는 그대로), 색 볼륨과 원본 그림 투영으로 텍스처 굽기, 재질 분류, 다듬은 표면(`hull.ply`)에서 노멀 맵 굽기(glb에 TANGENT 포함) |
| lod | `blender/blender_fix.py`, `output/bake.py` | 최종 메시를 Blender로 35 %(LOD1)·8 %(`--lod2`면 LOD2)로 줄여 각각 굽기 |

웹 화면 `image_to_3d/webui.py`: 작업 파일은 `jobs/<작업>/`(`I3D_JOBS`로 바꿈). 단계 서버 `image_to_3d/serve.py`는
무거운 라이브러리를 한 번 불러 두고 단계마다 fork해 기동 시간을 줄입니다(`STEP_SERVER=0`이면 끔).

## 늘 켜져 있는 것 (10-27: 스위치 아님)

모든 단계가 쓰는 카메라는 하나입니다: 시점 폴더의 `transforms.json`(Pixal3D 리그: 시야 20°, 거리 3.1192, 원점을 봄, 월드 Z 위, 정면 카메라 −Y). 좌표 변환·투영은 `camera/rig.py` 한 곳에 있습니다(월드 ↔ 생성기 프레임 `(x, −z, y)`, 원점 깊이에서 1 단위 = 930.9 px).

| 기능 | 하는 일 |
|---|---|
| 시점 내려봄 각도(`camera/view_pitch.py`) | 정면·후면 그림이 위에서 내려다본 각도(pitch)를 측면 실루엣·평면도 폭/길이 비와 그 그림의 세로/가로 비로 구하고, 그 카메라와 맞는 배율·세로 위치로 그림을 다시 배치. 비율이 5 % 안에서 맞지 않거나, 범위 끝이거나, 3 % 측정 오차에 4° 넘게 흔들리면 기권 — 기본 카메라 유지. 결과는 `views_fit/pitch_fit.json` |
| 구조 단계 카메라 투영(`structure/struct_stage.py`) | 구조 단계가 상수 K(직교) 대신 각 시점 카메라(원근·pitch)로 읽음 |
| 투표함(가시성 3상태, `generation/generate_mv.py`) | 생성 융합: 한 시점에서 가려지지 않았는데 윤곽 바로 밖(`VIS_BAND` 24 px)이고 다른 시점에서는 윤곽 안인 칸은 그 시점에 '알 수 없음'(가중 `VIS_UNK` 0.2) — 미검출을 부재로 쓰지 않음. 더 바깥이라도 혼자만 밖인 시점은 모름(다른 시점이 그 축을 함께 볼 때). 가려진 칸은 `FUSE_OCC` |
| 시점별 가림 판정 융합(`--fuse hull`) | 복셀마다 그 복셀을 보는 시점 위주로 특징을 합침 |
| 시드 고르기 | 1차 생성 전에 후보 시드(웹 「시드 후보 수」, 기본 5)의 32³ 뼈대를 12스텝으로 비교해 하나를 고르고, 그 시드로 재생성·텍스처까지 |
| 재질 맵(`output/bake.py`) | 모델 없이 색에서 부위별 거칠기·금속성 맵. 「재질 거칠기」 값이 있으면 그 값이 중심 |
| 작업 전후 메모리 비우기, 구간 시간 기록(`[time]` 줄) | 웹 화면 작업마다 |

웹 화면 설정 탭에 남은 선택: 가는 선 복원, 좌우 대칭, 곧은 난간(선박용), LOD2, SAM 3 묶음 질의, 모델 내려받기 허용, 시드 후보 수(1~10), 재질 거칠기.

측정·진단 도구와 파이프라인 안의 진단 코드(`MEM_TRACE`, `DEC_COMPARE`, 검토 그림 `REVIEW_PICS` 등)는 개발 환경에만 있습니다(공개본에는 없음).
