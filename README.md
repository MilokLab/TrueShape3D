# TrueShape3D

**Turn drawings into 3D assets whose shape holds up — locally, on a home GPU.**

[한국어](README.ko.md)

<p align="center"><img src="docs/images/hero_owl.gif" alt="The web page with an owl generated from a four-view turnaround sheet, turning in its 3D viewer" width="960"></p>

TrueShape3D takes a turnaround sheet (front, side, rear and top views on one image) or as few as one picture, and makes a
textured, closed 3D mesh at real size in metres, with LODs. It does not stop at the mesh: it also computes the metadata a
physics engine or a 3D printer needs — mass properties, a convex collision boundary, wall thickness — and checks the
asset against what each use asks of it.

> **Status:** first public version. The project is under active development; expect rough edges, and changes between
> versions.

## Highlights

- **Runs on your own machine.** No cloud, no account beyond Hugging Face for the model downloads. Tested on an
  RTX 3060 Ti with 8 GB of VRAM.
- **One to four views.** A turnaround sheet or separate pictures, any combination of front, side, rear and top. The
  views are found, boxed and given their roles automatically; you can correct any of them.
- **Background removal is automatic** (BiRefNet). Plain, green or transparent backgrounds work best.
- **More than a shape.** Volume, mass, centre of mass and inertia; convex pieces for collisions; how far that boundary
  stands from the visible mesh; thickness; symmetry; which surfaces the drawings saw and which the generator guessed.
- **Checked for its use.** 3D printing, PC / WebGL, mobile and physics: watertightness, manifold edges,
  self-intersections, UV overlap and stretch, triangle and texture budgets, collision and mass data — pass, warn or fail.
- **A pipeline of models, not a single one.** A multi-view generator (Pixal3D, conditioned with DINOv3) with readers
  around it — BiRefNet for backgrounds, four depth models (VGGT, MapAnything, Depth Anything 3, MoGe-2) as evidence,
  SAM 3 for parts — and geometry after it: closing into one solid, remeshing, alignment against the drawings.
- **Free for noncommercial use** — see [License](#license).

## How it works

```
sheet ─► find the views and their roles ─► remove backgrounds ─► fit cameras
      ─► depth evidence from four depth models (present / absent / unknown)
      ─► generate the shape on a voted skeleton, regenerate where the evidence disagrees
      ─► repair details against the drawings ─► close into one solid, remesh ─► align parts
      ─► texture and LODs ─► shape analysis and checks
```

Hand-drawn or AI-drawn sheets are not exact projections: scale and height drift from view to view, shadows and
backgrounds creep in. Most of the work is reading the drawings before generation and comparing the result with them
afterwards. Each module only gives evidence; decisions are taken in one place, and a view that did not see a spot never
says it is empty. Stage by stage: [docs/OVERVIEW.md](docs/OVERVIEW.md) (Korean).

## 1. Input: the sheet and its views

<p align="center"><img src="docs/images/ui_views_spaceshuttle.png" alt="The Views tab: a space shuttle sheet with its four views boxed, each with its role and an on/off toggle" width="900"></p>

Drop a sheet onto the page. Each view gets a box, a role (front, side, rear, top) and an on/off toggle — not every sheet
has every view. If the side view's direction is unsure, the page asks. Give the object's real length in metres, then
press **Generate shape**.

Works best with: the views at the same height and scale, side by side; a plain, green or transparent background —
shadows and gradients can stay behind as a base plate.

## 2. Result: shape, texture, LODs

<p align="center"><img src="docs/images/ui_result_spaceshuttle_settings.png" alt="The Result tab: the textured space shuttle in the 3D viewer, the files to download and the review picture, with the Settings sidebar on the right" width="900"></p>

Look at the shape first, then press **Generate texture**. A job's folder (`jobs/<job>/`) holds, and the save folder
you set gets a copy of the main files:

| File | What it is |
|---|---|
| `shape.glb` | the closed, untextured shape (metres, Y up) |
| `lod0.glb`, `lod1.glb`, … | textured LODs, each baked from the full-detail mesh |
| `summary.png` | the input views and every stage under the same cameras, for review |
| `analysis.json`, `convex.glb` | the shape analysis and the convex collision pieces |
| `asset_check.json` | the checks per use |

You can also import a `.glb` made elsewhere: the page analyses and checks it, and can close, remesh and re-bake it.

The sidebar's **Settings** hold the GPU to run on, two optional switches (the face-on cut, thin-line restoration),
material roughness and metallic strength, and the LOD levels (e.g. `100000,30000,5000` for a game, `20000,5000,1500`
for mobile).

## 3. Shape analysis and metadata

<p align="center"><img src="docs/images/ui_analysis_centre_of_mass.png" alt="The Shape analysis tab: the owl translucent, its centre of mass and each part's, with the inertia table" width="900"></p>

What a simulation computes with is not always what you see. The analysis builds both from the final mesh and shows
where they differ:

- **Mass properties** — volume, mass, centre of mass, inertia tensor: exact from the closed surface (divergence
  theorem), or from a voxel solid when the mesh is open or crosses itself.
- **Collision boundary** — convex decomposition (CoACD), with how far the visible mesh sticks out of it or floats
  inside it, wall by wall.
- **Thickness, symmetry, topology**, and which surfaces the drawings saw versus what the generator guessed.

**Validated against known shapes.** Simple solids built to a known design, run through the same path as an imported
glb, and compared with the design values and with [PyMeshLab](https://github.com/cnr-isti-vclab/PyMeshLab):

| Shape | Quantity | Design | PyMeshLab | TrueShape3D |
|---|---|---|---|---|
| Box 1 × 2 × 3 m | volume / mass (1000 kg/m³) | 6 m³ / 6000 kg | 6 / 6000 | 6 / 6000 |
| | inertia Ixx / Iyy / Izz (kg·m²) | 6500 / 2500 / 5000 | 6500 / 2500 / 5000 | 6500 / 2500 / 5000 |
| Sphere R 1 m | volume | 4.18879 m³ | 4.18652 | 4.18652 |
| | inertia (each axis) | 1675.52 | 1674.01 | 1674.01 |
| Cylinder r 1 m, h 2 m | volume | 6.28319 m³ | 6.28255 | 6.28255 |
| | inertia Ixx / Iyy | 3665.19 / 3141.59 | 3664.67 / 3140.96 | 3664.67 / 3140.96 |

TrueShape3D matches PyMeshLab to the last digit; the gap to the design (≤ 0.09 %) is the polygon mesh's own
approximation of a round shape. Surface area, centre of mass, bounding box, thickness, open and non-manifold edges and
self-intersections were checked the same way. Per-part values (each part's mass, contacts between parts) come from a
voxel split of the solid and are approximate — the page says so.

## 4. Checks per use

<p align="center"><img src="docs/images/ui_checks_spaceshuttle.png" alt="The Checks tab: 3D printing, PC / WebGL and mobile tables with pass, warn and info verdicts" width="900"></p>

Each use reads the file it would take — `shape.glb` for printing, LOD0 for PC / WebGL, the lowest LOD for mobile — and
its items come with a verdict and a weight (required, recommended, optional). Items that need a human eye, such as
seams in the texture bake, are marked as such rather than guessed.

## Why this exists

TrueShape3D started as the asset pipeline for a set of physics sandbox labs — small simulations that need objects whose
shape and mass properties hold up, not just their looks. Six exist so far, with many more planned:

| Lab | Physics in play |
|---|---|
| Crane Yard | gravity, tension, pendulum motion, torque, collision, breaking |
| Slingshot | elasticity, projectile motion, collision, restitution |
| Jump Car | slopes, friction, free fall, landing, real vehicle specifications |
| River Vessel Race | buoyancy, drag, propulsion, waves — fluid–rigid coupling |
| Water Rocket | pressure, outflow, thrust, a parachute's drag |
| Glider | lift, drag, angle of attack, stall |

Beyond the labs there is a larger goal: capture a real object once — from a webcam or a vision sensor instead of a
drawing — and from then on track and simulate it in real time from its geometry alone. Turning pictures into faithful,
measured geometry is the first step of that.

## Requirements

| | |
|---|---|
| OS | Linux x86_64, or Windows 10/11 with WSL2 (tested: WSL2 Ubuntu 22.04) |
| GPU | NVIDIA RTX 30 series or newer, 8 GB VRAM or more (tested: RTX 3060 Ti 8 GB). FlashAttention 2 rules out the 20 series and older |
| RAM | 16 GB or more, 32 GB recommended |
| Disk | about 34 GB after the install (environments ~10.5 GB, model weights ~23 GB), a few GB more during it |
| Software | git, gcc/g++ 11–13, Python 3.10 with venv, [Blender](https://www.blender.org/download/) (5.0 tested) |
| Account | a Hugging Face account with access to three gated models (below) |

**Measured on an RTX 3060 Ti 8 GB (WSL2):** the shape alone (`low`, no texture), 7 sheets × 28 runs — about 11 min on
average (7–17 min), about 5.5 GB VRAM, about 14 GB RAM. With texture and LODs, a four-view sheet takes about 13–16 min.
A 16 GB machine has not been measured.

## Install

### Before you start

1. **Hugging Face access.** Request access on these pages (approval can take from minutes to a few days), then create
   a **Read** token at [Access Tokens](https://huggingface.co/settings/tokens):
   [facebook/sam3](https://huggingface.co/facebook/sam3) ·
   [facebook/VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial) ·
   [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
   (DINOv3 can also come from Meta's site — [docs/SETUP.md](docs/SETUP.md)).
2. **Windows only — WSL2.** In PowerShell: `wsl --install -d Ubuntu-22.04`, then restart. Keep the NVIDIA driver on
   Windows up to date (WSL uses it; no driver inside Ubuntu). WSL takes half of Windows' RAM by default — on a 16 GB PC
   put `[wsl2]` and `memory=12GB` in `%UserProfile%\.wslconfig` and run `wsl --shutdown`. Install Blender on Windows in
   its default place; it is found from inside WSL.
3. **In Ubuntu (WSL or Linux):** `sudo apt install git build-essential python3.10-venv`

Then pick one of the three ways below. All of them end in the same `setup/install.sh`, which puts three Python
environments, the outside sources, the CUDA extensions built for your GPU and the model weights under `runtime/` — 1–2
hours depending on the network. If it stops, run it again: finished steps are skipped.

### A. git clone (recommended — easy to update with `git pull`)

```bash
git clone https://github.com/MilokLab/TrueShape3D.git
cd TrueShape3D
HF_TOKEN=hf_... bash setup/install.sh
```

### B. Download the ZIP

Download the ZIP from the green **Code** button (or a release), and unpack it **inside WSL** — e.g. into your Ubuntu home
folder, `\\wsl.localhost\Ubuntu-22.04\home\<you>` in Explorer; a Windows drive (`/mnt/c`) is much slower. Then:

```bash
cd TrueShape3D-main          # a release's ZIP unpacks as TrueShape3D-<version>, e.g. TrueShape3D-0.1.0
HF_TOKEN=hf_... bash setup/install.sh
```

git is still needed: the installer fetches the outside sources with it.

### C. One line

```bash
curl -fsSL https://raw.githubusercontent.com/MilokLab/TrueShape3D/main/setup/bootstrap.sh | bash
```

Clones into `~/TrueShape3D` (`I3D_DIR` to change it), asks for your Hugging Face token, and runs the installer. Run it
again to update and resume.

More options, the folders, environment variables and troubleshooting: [docs/SETUP.md](docs/SETUP.md) (Korean).

> **Why not `pip install`?** TrueShape3D is an application rather than a library: three Python environments with
> conflicting pins, CUDA extensions built for your GPU, outside sources at fixed commits and ~23 GB of weights. The
> installer handles all of that in one place.

## Run

**Windows:** double-click `asset_maker.cmd` in the repository folder (in Explorer:
`\\wsl.localhost\Ubuntu-22.04\home\<you>\TrueShape3D`). A console window starts the page inside WSL and your browser
opens <http://localhost:8765>; close the window to stop it. A desktop shortcut to `asset_maker.cmd` works too.

**Linux:** `./asset_maker.sh`

The page is in English and Korean. It listens on this machine only; `I3D_HOST=0.0.0.0` opens it to your network (it
has no login).

**From a shell:**

```bash
runtime/envs/main/bin/python -m image_to_3d.make_asset samples/spaceshuttle.png out/spaceshuttle --length 34 \
    --boxes samples/spaceshuttle_boxes.json
runtime/envs/main/bin/python -m image_to_3d.make_asset samples/owl.png out/owl --length 1 --boxes samples/owl_boxes.json
runtime/envs/main/bin/python -m image_to_3d.make_asset "samples/pickup truck.png" out/pickup --length 5.9
```

`--length` is the object's real length in metres; `--boxes` gives the view boxes confirmed on the page. All options are
at the top of `image_to_3d/make_asset.py`. `samples/` holds five sheets to try: a biplane, a luxury yacht, a pickup
truck, a space shuttle and an owl.

## Limitations

- Surfaces no drawing shows (underside, inside, behind other parts) are the generator's guess and can come out broken,
  hollow or with stray thick pieces.
- Results vary with the random seed; a run that looks odd is often fixed by running it again.
- The drawings are read as the generator's 20° perspective rig; their own projection (orthographic or not) cannot be
  told from the pictures.
- Texture colours are painted by the generator from the drawings, so fine patterns and emblems can differ, and glass can
  keep the colour of the background behind it.
- Roughness and metalness are estimated from colour by rules, not by a model.
- Per-part masses and contact areas are approximate (see above).
- Linux or WSL2 with an NVIDIA GPU only; no macOS or native Windows.

## License

**Source-available, free for noncommercial use.** The code is under the
[PolyForm Noncommercial License 1.0.0](LICENSE): personal learning, research and hobby use, and educational, public
research and nonprofit organisations may use, change and share it noncommercially. Using the generator for a commercial
purpose — assets for a paid game, products for sale, client work, or offering it as a paid service — needs a separate
license: see [COMMERCIAL.md](COMMERCIAL.md). This is not an OSI open-source license. Third-party code with its own notice
stays under its own license ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

Model weights and outside code are downloaded at install time from their own sources, under their own licenses; some
(DINOv3, SAM 3, VGGT-1B-Commercial) carry prohibited-use clauses — summarised in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**Built with DINOv3** — Meta's DINOv3 conditions the generator and gives the part features
([DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license)).

Issues are welcome; pull requests are not accepted for now ([CONTRIBUTING.md](CONTRIBUTING.md)).
Security problems: please report them privately ([SECURITY.md](SECURITY.md)).

If TrueShape3D is useful to you, you can support its development through
[GitHub Sponsors](https://github.com/sponsors/MilokLab).
