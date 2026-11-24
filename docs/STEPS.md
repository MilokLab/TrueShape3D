# 단계별 모듈 (`image_to_3d/make_asset.py`의 STEPS 순서)

각 단계는 따로 된 프로세스로 돕니다: `python -m image_to_3d.<폴더>.<모듈>` (프로젝트 루트가 PYTHONPATH, `image_to_3d/__init__.py`의 `step()`).
중간부터 다시 돌릴 때는 `--from <단계>`, 거기서 멈출 때는 `--until <단계>`. 각 단계가 왜 있는지는 [OVERVIEW.md](OVERVIEW.md).
웹 화면의 두 버튼은 형상(`--until analysis`)과 텍스처(`--from texture`)입니다.

**기본 경로(11-11, `--vote-first 1`):** 뼈대 → 근거 → 투표 → 한 번 생성. `generate`는 뼈대(32³과 그 64³ 디코더 출력, 약 11초)만 만들고 멈추며, `project`(다시 그리기)는 건너뜁니다. `integrate`는 그 뼈대 그대로 1차 형상을 만든 뒤(11-13) 그린 그대로의 그림에서 깊이 증인을 그 형상에 대조해 칸을 고치고, `regen`은 바뀐 칸이 있을 때만 고친 뼈대로 형상을 다시 만듭니다. 시드는 고정(`--seed`, 없으면 42), 시드 고르기 없음. 이전 경로(1차 형상 → 다시 그리기 → 통합 → 재생성)는 `--vote-first 0`. 시점별 3DGS 단계(`splat`)는 11-16에 없앴습니다.

| 단계 | 모듈 | 하는 일 |
|---|---|---|
| panels | `views/panels.py` (+ `views/mask.py`, `views/view_depth.py`(envs/mono)) | 시트에서 시점 그림 찾기(`--boxes`로 손 지정 가능), 역할·측면 방향 판별 |
| views | `views/prepare_views.py` (+ `views/thin.py`) | 배경 제거·바닥 그림자 제거·리그(`camera/rig_4views.json`)에 맞춰 배치 |
| cameras | `camera/cameras.py`, `camera/view_pitch.py` | 0단계: 그림 자체 기울기(측면은 곧은 윤곽선의 수평·수직이 함께 가장 날카롭게 모이는 각도 — 11-02 전의 긴 축 방식은 붐이 솟은 차를 기울였음), 1:3 평면도·후면 90° 돌림(근거가 약하면 리그 유지, 평면도 돌림의 판정 여유가 0.02 미만이면 웹 화면이 멈추고 방향을 물음 — `--ask-plan`, 고르면 `top_rot`·`CAM_FIXED`), 내려본 각도(`CAM_PITCH`) |
| witness | `camera/geo_cameras.py`, `camera/geo_witness.py`(envs/geo, envs/mono) | 깊이 증인 넷(VGGT 시점별·MapAnything·DA3·MoGe-2) — 깊이만 쓰고 카메라 추정은 쓰지 않음. 투표용 추가 표(`evidence/ballot_roles.py`): 바꾼 그림에 한 번씩 더(MoGe-2 숙임 2°·축소 0.87, MapAnything 흐림 1.5, VGGT 축소 0.87은 GPU) → `witness/aug/`. RAM이 `WITNESS_OVERLAP_GB`(32) 이상이면 VGGT(CPU)를 GPU 증인과 동시에 |
| struct | `structure/struct_stage.py` (+ `structure/structure_map.py`) | S단계: 시점별 구조 대응·공유 치수. 11-23 관계 규칙(S-3a, `ST_REL=0`이면 끔): 평면도는 길이 방향의 자기 부품(몸통보다 넓은 구간: 날개·꼬리·헤드 날개)과 그 위치(자기 길이의 비율)·크기 등급, 정면·후면은 수평 판의 개수·높이 순서·크기 등급(같은 높이의 띠와 선, 중심선 밖 반쪽은 한 판), 같은 등급의 평면 부품이 하나면 양 끝 그림의 그 등급 판이 모두 그 부품(겹친 판은 위→아래 순서), 둘 이상이면 각 끝 그림의 판은 자기 쪽 끝에 가까운 부품. 자리 = 길이는 평면 부품, 높이는 그 길이의 측면 수평 요소, 폭은 끝 그림. 평면도가 없으면(11-24 사용자: 1~4장 어느 입력도) 길이 방향 부품은 측면의 수평 요소(몸통선·밑선 제외, 길이가 겹치면 한 부품, 크기 등급은 가장 긴 부품 대비 길이 비율). 정면으로 보이는 판(로켓 핀·평평하게 보인 방향타)도 부품: 입면에서 몸통의 보통 반폭보다 1.5배 넘게 한쪽으로 나온 행 구간(높이의 3 % 이상) — 그 시점이 몸통에서 끝까지와 행을, 직각 입면이 그 행의 윤곽 범위로 가로 자리를 읽음(두께는 안 읽음 → 지키기만, 채우지 않음). 다른 시점 표시는 1:3만(나머지 판독이 일치할 때 혼자 다른 시점) — 그림은 정확한 투영이 아니므로 측면을 무조건 따르지 않음(11-24 사용자). 11-22의 개수 짝짓기·평면도 폭으로 길이 찾기(10-14의 plan_zrange 포함)는 걷어 냄 |
| generate | `generation/generate_mv.py` (+ `generation/diag.py`, `generation/decoder_chunks.py`) | 투표함 + 1차 생성: Pixal3D 다중 시점 생성, 복셀마다 시점별 특징을 가시성 3상태(보임·가려짐·모름, `FUSE_VIS`)로 섞음(`ballot.png`), 형상만 — low 32³→512→1536, high 64³→1536(둘 다 토큰 상한에 맞춰 128씩 낮춤, high는 최저 1024). 형상 잠재의 시작 노이즈는 칸 좌표로 정해짐(`KEYED_NOISE`). 시드: 후보(`SEED_PICK`, 웹 화면 「시드 후보 수」, 기본 5)의 32³ 뼈대만 12스텝으로 뽑아 하나를 고르고(약 75초), 고른 시드를 `make_asset.json`의 `seed_used`에 기록해 4단계 재생성·텍스처까지 같은 시드로. `--seed`로 고정하면 고르기 없음 |
| project | `camera/projection.py` | 그림 투영(11-01): 1차 형상의 표면 점 20만 개를 화각 1~40°마다 모든 그림에서 읽어(가림 확인, 형상 윤곽을 그림 윤곽에 이동·배율로 맞춘 뒤) 시점끼리 색이 가장 일치하는 화각을 찾음. 좁은 투영(≤ `PROJ_MAX_DEG` 8°, 정사영 도면)이 분명할 때만(20°보다 `PROJ_MARGIN` 1 % 이상 일치, 두 번 이상 보인 점 5천 개 이상) 1차 형상의 깊이로 그림·시트 잘라낸 그림을 20° 리그가 봤을 모습으로 다시 그리고(다시 그린 윤곽이 1차 형상과 더 맞을 때만 유지), 깊이 증인은 다시 그린 그림으로 다시 추정(약 3분) → `views_proj/`, `witness_proj/`, 뒤 단계(4단계·재생성·부품·텍스처)가 그것을 읽음. 판정은 `projection.json`과 `make_asset.json`의 `projection`·`camera_corrections.projection`. 웹 「그림 투영 보정」(끄면 `PROJ=0`, 판정만) |
| integrate | `evidence/integrate.py`, `evidence/ballot_roles.py` | 4단계 통합: 1차 형상을 각 시점 카메라에서 깊이 증인의 표와 대조해 32³ 칸마다 있음·없음·모름. 빼기 선거는 MoGe-2 3표·DA3 1표·MapAnything 1표, 더하기 선거는 MoGe-2 3표·MapAnything 2표·DA3 1표, VGGT는 두 실행을 합친 검사자. 빼기는 두 시점 이상 '비었다' + 어느 표도 있다·일치 아님, 더하기는 빼기와 같은 규칙 — 두 시점 이상 '있다' + 어느 시점도 '비었다' 아님 + 어느 표도 '비었다' 아님 + 모든 윤곽 안 + 형상에 닿거나 3칸 이상. 두 시점의 '있다'는 각 시점 자기 그림 위에서 봄: 시점이 있다고 한 칸들을 그 시점 그림에 칸 크기로 투영하고, 칸의 자리가 그 안에 들면 그 시점이 보여 준 것(11-24 사용자 — 3D 칸끼리 맞추면 깊이 증인이 같은 칸에 놓는 일이 드물어 네 물체 모두 0칸이었음). 그 뒤 관계 규칙 적용(`evidence/relation.py`, `REL_APPLY=0`이면 끔, 11-24 사용자: 모든 부품·모든 시점에 같은 규칙): 두 시점 이상이 읽은 부품마다 지키기(부품 자리 한 칸 둘레에서 투표가 빼려던 1차 칸 중 그 부품을 읽은 모든 그림의 물체 위인 칸은 남김). 끝 그림 하나만 높이가 다른 부품(1:3)은 그 높이의 판 사본 빼기(지킨 칸·다른 부품 자리 제외)와, 1차 형상이 그 자리를 절반 미만으로 가지면 채우기 → `integrate/structure.npz`, `evidence.png` |
| regen | `generation/generate_mv.py` (`SS_COORDS`) | 4단계 재생성: 바뀐 칸이 있을 때만 그 구조로 다시 생성(없으면 1차 형상 그대로). 재생성은 물체 전체를 새로 그림 |
| parts | `parts/part_split.py` (+ `parts/parts.py`) | 부품 라벨(DINOv3 과잉 분할 → SAM 3 부품 단어 증거로 병합) |
| relations | `parts/relations.py` | 증인·관계·제자리 검사, 기준틀·몸통선·구조 이름 |
| repair | `repair/candidates.py`, `repair/repair_merge.py`, `repair/stage6_shape.py` | 5단계 디테일: 티끌 지우기(크기 기준), 떨어진 조각·가는 부재는 홀로 보이는 두 시점이 그림에 없다고 하고 반대가 없을 때만 지우기, 중복 합침, 정면으로 보이는 판 면은 그림이 빈 시점이 `ST_FACECUT_VIEWS`(2)개 이상일 때만 자름. 부재를 자르면 떠 버리는 조각은 같은 조건으로 판정해 모두 없음이면 함께 지우고 아니면 부재를 남김 → `s5d/`(solidify의 입력) |
| solidify | `mesh/solidify.py` (+ `evidence/ballot_roles.py consensus`) | 이중 껍질 → 닫힌 단일 면. 그림이 물체라고 하는데 형상이 비쳐 보이는 구멍은 증인 합의 깊이(서로 다른 두 모델 이상이 일치하는 화소, `witness_patch/`)로 메움 — 우리 면이 둘러싼 조각만(`SOLID_PATCH_RIM` 0.9, 한쪽만 걸린 판은 버림). 표면은 듀얼 컨투어링으로 뽑음(`SOLID_EXTRACT=dc`, 기본) — 칸마다 꼭짓점을 생성기 평면(두께만큼 띄움)이 만나는 곳에 두어 곧은 모서리와 꼭짓점을 지킴(마칭 큐브는 `SOLID_EXTRACT=mc`). 밀폐 공동과 함께, 바깥이 보이는 격자 방향이 20 % 미만(`SOLID_ESCAPE`)이고 경계의 21 % 미만(`SOLID_OPEN`)만 열린 빈 공간(틈으로만 이어진 속 빈 껍질)을 채움. 그림이 직접 본 빈 칸과 거기 붙은 칸(`SOLID_SEEN_GROW`), 그림이 대칭이면 그 거울 자리(`SOLID_SEEN_MIRROR`)는 열린 공간으로 둠. 채움이 만든 경계는 흐린 격자에서 뽑음(`SOLID_DC_FREE`). 닫은 뒤 본체와 떨어진 조각은 홀로 보이는(본체·다른 조각과 겹치지 않는) 화소로 두 그림이 없다고 하고 있다고 하는 그림이 없을 때만 지움 — 겹쳐 보여 어느 그림도 판정 못 하는 조각(예: 차체에서 떨어져 나온 바퀴)은 남김(`SOLID_LOOSE`, 11-19) 한 시점 규칙(둘레 깊이·깊이 끊김·둘레 감쌈)에 걸려 버려진 구멍 화소도, 다른 시점이 같은 점을 "그림엔 물체·형상은 없음"으로 함께 보고 어느 시점도 배경이라 하지 않으면 채움(11-22, 11-24부터 스위치 없이 항상 켬) |
| rails | `mesh/simplify.py`, `mesh/cull_hidden.py`, `mesh/rails.py`, `mesh/cut_near.py` | (기본 끔, `--rails 1`일 때만 — 웹 화면에서는 뺌) GPU QEM 대리 메시에서 난간 검출·직선 경로, 원 메시에서 잘라냄 |
| qem | `mesh/post_mesh.py` | 닫힌 표면 → 납품 메시, 단계마다 역할 하나: fast-simplification으로 절반 한 번 자르기 → CuMesh GPU로 고른 삼각형(변 약 2.8칸이 되는 면 수, `POST_EDGE`) → 2.5칸 다듬기(Rolling Guidance, 이동 상한 3칸, `POST_SIGMA`) → 위상 정리(중복·퇴화 면, 비다양체, 작은 구멍, 면 방향) → 적응형 리메싱(pmp-library, `runtime/bin/pmp_remesh` — 곡면·모서리는 촘촘, 평평한 곳은 크게, 30° 꺾임은 특징선으로 유지, 곡률 오차 0.1칸). `smooth.ply`(다듬은 면)가 노멀 맵 원본, `hull.ply`가 결과 |
| shape | `repair/stage6_shape.py` (`prepare` / `export` / `follow`) | 6단계 검사·정렬(11-02부터 QEM 뒤): `hull.ply`에 5단계 부품 라벨을 가장 가까운 정점으로 옮겨, 짝 부품·중심선·높이 정렬을 부드러운 감쇠로 옮기고(`ST_FADE`), 면 찢어짐·계단이 없을 때만(`ST_SHEAR`) 채택 → `s6/`, `hull6.ply`(Blender 입력), `smooth6.ply`(노멀 맵 원본도 같은 이동) |
| tubes | `make_asset.py`(기본), `blender/blender_fix.py`(Blender — 난간이나 상자 대칭이 있을 때만) | 최종 메시 만들기: 가까운 꼭짓점 합치기(기본은 Blender 없이, 11-17), 난간이 있으면 실제 굵기 관으로 |
| lines | `mesh/lines.py` (+ `camera/geo_cameras.py`) | 가는 선·빠진 부재를 시점이 동의하는 곳만 실제 굵기로(1:3). 그림에서 끊겨 읽힌 한 선은 하나로 이음(같은 방향 4° 안·같은 굵기·짧은 틈, `LINE_GAP` 24 px), 옆에서 본 얇은 판(놓은 자리 옆으로 형상의 얇은 면이 이어짐)은 선으로 바꾸지 않음(11-24 사용자) |
| sheet | `camera/cameras.py`(check), `camera/verify.py`, `output/review_stages.py` (+ `output/review_render.py`) | 시점별 IoU 기록, `verify.json` = 구조물 보존율·구조물 재투영·접지/대칭/조각 수(실루엣은 보조, 보고만), `summary.png` = 입력 시점·1차 형상(투표함)·4단계·5단계·6단계·최종을 맞춘 카메라 + 비스듬히 두 각도로 |
| analysis | `output/shape_analysis.py`, `output/asset_check.py` | 형상 분석: 최종 메시에서 질량 특성(부피·질량·무게중심·관성)과 충돌 경계(볼록 조각과 보이는 면과의 차이) 두 그룹 → `analysis/`. 웹 화면 「형상 분석」 탭은 보여 주기만(밀도 `ANA_DENSITY`, 기본 1000 kg/m³). 이어서 용도별 검증(3D 프린팅·PC/WebGL·모바일·물리; glTF 구조, 수밀·비다양체·중복·퇴화·감김, UV 겹침·늘어남·텍셀 밀도·섬 간격, 삼각형·드로콜·텍스처 메모리, LOD 편차) → `asset_check.json`, 「검증」 탭. 실패해도 작업은 계속 |
| texture | `generation/generate_mv.py` (`TEX_FROM` + `TEX_MESH`, `texture_on_mesh`) | 최종 형상(`final.ply`)을 TRELLIS.2 형상 인코더로 1024 잠재로 바꾸고(토큰이 `TEX_TOKEN_CAP` 12,000을 넘으면 128씩 낮춤) 그 위에 1024 텍스처 흐름 → 색·재질 볼륨(11-18: 4단계 형상의 잠재 위에서 만들어 뒤 단계 이동을 따라 옮기던 방식 대체 — 경계·손잡이·그릴·타이어가 또렷해지고 옮기기 빈틈이 없어짐) |
| bake | `output/bake.py` (+ `output/texture_color.py`, `output/high_low.py`, `output/normal_bake.py`) | 텍셀마다 원본 메시(`final.ply`) 위의 점을 찾음(`high_low.py`: 원본 위면 가장 가까운 점, 아니면 법선 방향 양쪽 광선이 같은 쪽을 향한 면에 닿는 곳) — 색 볼륨·그림 투영·가려짐·노멀 맵 모두 그 점에서(줄인 LOD의 자기 표면에서 읽지 않음). 음영 법선을 30° 넘는 꺾임에서 나누고 큰 면 쪽으로 가중(`output/shade_normals.py`, `SHADE_SHARP`, 꼭짓점 위치는 그대로), 기본색은 생성기 색(그림 색 분포에 맞춤) 위에 그린 그림의 세부만 더함(11-18, `texture_color.project`: 시트 그림에서 색 볼륨 2칸(`TEX_DETAIL_CELLS`)보다 가는 성분만 뽑아, 시점마다 형상·그림 정합 흐름으로 맞춘 자리에 정면 쪽 시점 가중으로; 그림 색을 덩어리로 섞던 방식은 그 경계가 얼룩이 되어 삭제, 팔레트 다시 칠하기·`parts`·`regions`도 삭제). 노멀 맵 모서리 마감(`NORMAL_ROUND`, 기본 0.0013). 굽기 끝에 AO(반구 광선 32개, 반경 물체의 1.5 %, `AO_MAP`·`AO_RADIUS`)를 금속성·거칠기 텍스처 R 채널과 오클루전 텍스처로. 시점마다 각 단계가 그림을 맞춘 보정량(증인 깊이 맞춤·그림 기울기·투영 판정)은 `make_asset.json`의 `camera_corrections`, 다듬은 표면(`smooth.ply`)에서 노멀 맵 굽기(glb에 TANGENT 포함) |
| lod | `blender/blender_fix.py`, `mesh/post_mesh.py --guard`, `mesh/lod_weights.py`, `output/bake.py` | `--lods`(웹 「LOD 면 수」, 기본 `full,35%`; LOD0부터 `full`·면 수·비율)대로 최종 메시를 Blender로 줄이고, 단계마다 무결성 정리(매달린 지느러미 면·납작한 셸 제거·교차 풀기 — 지느러미 면은 굽기의 구멍 메우기를 멈추게 함, 11-19)와 기록(`make_asset.json`의 `lods`, 원본과의 거리 오차 `deviation` m) 뒤 원본 기준으로 굽기. `--lod-protect`(기본 0=끔)는 얇은 벽·꺾임·열린/부품 경계를 덜 지우는 가중치. 텍스처는 LOD0 `--tex`, 그 뒤 절반씩(최대 2048, 최소 512). 끝에 검증 다시 |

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
| 시드 고르기 | (이전 경로에서만, `--vote-first 0`) 1차 생성 전에 후보 시드(`SEED_PICK`, 기본 5 — 웹 화면에서는 뺌)의 32³ 뼈대를 12스텝으로 비교해 하나를 고르고, 그 시드로 재생성·텍스처까지 |
| 재질 맵(`output/bake.py`) | 모델 없이 색에서 부위별 거칠기·금속성 맵. 「재질 거칠기」 값이 있으면 그 값이 중심 |
| 작업 전후 메모리 비우기, 구간 시간 기록(`[time]` 줄) | 웹 화면 작업마다 |

웹 화면 설정 탭에 남은 선택(11-23 정리): 정면 자르기·가는 선 복원 스위치(둘 다 기본 켬 — 가는 선은 같은 날 사용자 요청으로 스위치 복원), LOD 면 수, 재질 거칠기·금속성 강도. 수리·정렬은 항상 켬(게임 에셋 38개 모두 켜고 만듦 — 명령줄 `--fix/--align 0`은 개발용으로 남음), 윤곽 깎기(11-22 시험 스위치)는 삭제(한 시점의 배경만으로 깎아 시점 간 몇 px 어긋남에도 정상 날개 끝을 지움). 실행 때 켠 기능은 `make_asset.json`의 `switches`에 기록. 텍스처 방식은 하나로 정해져 있습니다(11-18: 최종 형상 위 생성기 색 + 그림 세부).

**불러온 glb (`--imported`):** 웹 입력 칸에 `.glb`를 넣거나 [glb 불러오기] 버튼으로 고르면 작업이 되고, [형상 생성] = 닫기·면 줄이기·마무리·분석·검증(`solidify` … `analysis`), [텍스처 생성] = 원본의 색·금속성·거칠기를 색 볼륨으로(`output/import_volume.py`) 만들어 새 UV에 굽고 LOD까지. 시점 그림이 필요한 단계는 건너뜀.

**불러온 glb + 참조 이미지 (`--ref`, 11-23):** 웹의 불러온 glb 작업에서 「텍스처 참조 이미지」로 사방도 시트를 올리면 [텍스처 생성]이 그 그림으로 색을 입힘(`output/ref_texture.py`). 시트는 생성 때와 같이 패널 → 시점 준비, 형상은 축을 축으로 보내는 회전 24가지 중 시점 윤곽 IoU 평균이 가장 높은 것으로 그림에 맞춤(블렌더에서 위치를 안 옮긴 이 파이프라인의 형상은 "회전 없음"), 텍스처 흐름은 돌린 형상 위에서 돌고 색 볼륨은 칸 단위로 되돌림(결과 glb는 불러온 방향 그대로), 굽기의 그림 세부는 형상 쪽으로 돌린 카메라로. 기록 `ref/fit.json`(IoU 0.5 미만이면 경고). 참조 이미지가 없으면 예전처럼 glb 자체 색(없으면 회색 0.8).

측정·진단 도구와 파이프라인 안의 진단 코드(`MEM_TRACE`, `DEC_COMPARE`, 검토 그림 `REVIEW_PICS` 등)는 개발 환경에만 있습니다(공개본에는 없음).
