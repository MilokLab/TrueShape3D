# TrueShape3D

**A measured base mesh from the views you have — real size, mass, collision shape and print checks, on your own GPU.**

[한국어](README.ko.md) · **[Try the live demo](https://trueshape3d-demo.pages.dev)** — the real page with three finished
models (owl, motorcycle, space shuttle) to turn, inspect and check, nothing to install.

<p align="center"><img src="docs/images/hero_owl.gif" alt="The web page with an owl generated from four views, turning in its 3D viewer" width="960"></p>

Most image-to-3D tools give you something that *looks* right: a model of no particular size, often hollow, with no idea
what it weighs. That is fine for a picture, and not enough when the shape has to hold up — when it falls, rolls and
collides in a physics engine, or sits on a print bed at a size you chose.

TrueShape3D is built for that case. Give it one to five straight-on views of an object — on one sheet or as separate
pictures — and the object's real length. It gives back a closed, textured base mesh **in metres**, together with what a
physics engine or a slicer needs: volume, mass, centre of mass and inertia, a convex collision set, wall thickness, and
a pass / warn / fail check for each use. It runs locally on an 8 GB NVIDIA card, and the code is
[Apache-2.0](#license) — use it for anything, including paid games, prints you sell and client work.

Think of the result as a **base mesh**, not a finished asset. The size, proportions and physical data are the part to
trust; the texture and the fine surface detail are a starting point. Refine them the way you like — by hand in Blender,
or with the AI tools you already use. TrueShape3D does not include an editor of its own.

It's a personal project: a pipeline of open models plus a fair amount of my own geometry processing. It still has
rough edges. If you try it, I'd love to hear how it went — bug reports and odd results are welcome in
[Issues](https://github.com/MilokLab/TrueShape3D/issues).

## Who it's for

- **Physics-driven games and interactive simulations.** A rigid body needs a plausible mass, its pivot at the centre of
  mass and convex colliders, not a hollow triangle soup. TrueShape3D works these out from the closed shape and shows how
  far the colliders stand from the visible mesh.
- **3D printing from your own designs.** Draw (or generate) the views of the thing you want, type its size, and get a
  closed solid at that size, with its thickness, holes and self-intersections checked — a base to clean up before a
  final print.
- **Simulation and research that needs measured geometry.** Mass properties are computed exactly and were checked
  against PyMeshLab on known shapes (below). Every surface is marked as *seen in your views* or *guessed by the
  generator*, so you know which parts of the shape to trust.

**When to use something else:** if you only need a nice-looking model quickly, cloud generators are faster and often
prettier. If you need a finished asset with no work after it, expect to refine TrueShape3D's output first. It is slower
(about 15 minutes per object) and puts its effort into the shape being right.

## What you give it: one to five views

| View | Needed? | What it adds |
|---|---|---|
| **Front** | yes — a single picture is used as the front | widths, and how many of each part sit side by side |
| **Side** | optional | where things sit along the length, and their heights |
| **Rear** | optional | the back, and parts the front hides |
| **Mirrored side** (the other side) | optional | the far side, when it differs from the near one |
| **Plan** (top) | optional | length and width from above |

Use whichever you have: a front alone, front + side, a full turnaround sheet, or anything in between. More views mean
fewer surfaces left to the generator's guess. They can sit together on one image or come as separate pictures — the
page finds each view, boxes it and gives it a role you can change. Views should face the object straight on; a 3/4
view isn't used.

## Using it, step by step

### 1. Give it your views

<p align="center"><img src="docs/images/ui_views_spaceshuttle.png" alt="The Views tab: a space shuttle sheet with its four views boxed, each with its role and an on/off toggle" width="900"></p>

Drop a sheet — or several pictures at once — onto the page. Each view gets a box, a role (front, side, rear, top) and an
on/off switch; change the role of any box it got wrong, or switch it off. If it can't tell which way the side view
faces, it asks. Type the object's real length in metres and press **Generate shape**.

It works best on a plain, green or transparent background, with the views at a similar scale. Shadows and gradients
can end up as a stray base plate.

### 2. Get the model

<p align="center"><img src="docs/images/ui_result_spaceshuttle_settings.png" alt="The Result tab: the textured space shuttle in the 3D viewer, the files to download and the review picture, with the Settings sidebar on the right" width="900"></p>

Have a look at the shape first, then press **Generate texture**. Each job keeps its files in `jobs/<job>/`, and the
main ones are copied to the save folder if you set one:

| File | What it is |
|---|---|
| `shape.glb` | the closed shape without texture (metres, Y up) |
| `lod0.glb`, `lod1.glb`, … | textured versions, from full detail to lighter |
| `summary.png` | your views next to every stage of the run — handy when something looks off |
| `analysis.json`, `convex.glb` | the shape analysis and the collision pieces |
| `asset_check.json` | the checks below |

Each glb names TrueShape3D as the tool that made it, in the standard glTF header field (`asset.generator`) — the name
and the repository address, nothing about you, your files or your settings. Re-exporting the model in another tool
replaces it.

You can also drop in a `.glb` made with another tool: the page analyses and checks it, and can tidy it up and re-bake
its texture. The **Settings** in the sidebar let you pick the GPU, turn two optional steps on or off, set material
roughness and metallic strength, choose the LOD sizes (e.g. `100000,30000,5000` for a game, `20000,5000,1500` for mobile), how strongly the LOD
reduction spares folds and boundaries (on by default), and the remesher's curvature error (larger = coarser flat panels).

### 3. See what's inside the shape

<p align="center"><img src="docs/images/ui_analysis_centre_of_mass.png" alt="The Shape analysis tab: the owl translucent, its centre of mass and each part's, with the inertia table" width="900"></p>

What a physics engine calculates with isn't always what you see, so the page shows both, side by side:

- **Mass properties** — volume, mass, centre of mass and inertia. Computed exactly from the closed surface, or from a
  voxel version when the mesh is open or crosses itself.
- **Collision shape** — the model split into convex pieces (CoACD), and how far the visible mesh sticks out of them or
  floats inside them.
- **Thickness, symmetry, mesh health**, and which surfaces your drawings actually showed versus what the generator had
  to guess.

**I checked these numbers on simple shapes.** I built a box, a sphere and a cylinder to a known size, ran them through
the same path as an imported glb, and compared the results with the textbook values and with
[PyMeshLab](https://github.com/cnr-isti-vclab/PyMeshLab):

| Shape | Quantity | Textbook | PyMeshLab | TrueShape3D |
|---|---|---|---|---|
| Box 1 × 2 × 3 m | volume / mass (1000 kg/m³) | 6 m³ / 6000 kg | 6 / 6000 | 6 / 6000 |
| | inertia Ixx / Iyy / Izz (kg·m²) | 6500 / 2500 / 5000 | 6500 / 2500 / 5000 | 6500 / 2500 / 5000 |
| Sphere R 1 m | volume | 4.18879 m³ | 4.18652 | 4.18652 |
| | inertia (each axis) | 1675.52 | 1674.01 | 1674.01 |
| Cylinder r 1 m, h 2 m | volume | 6.28319 m³ | 6.28255 | 6.28255 |
| | inertia Ixx / Iyy | 3665.19 / 3141.59 | 3664.67 / 3140.96 | 3664.67 / 3140.96 |

TrueShape3D agrees with PyMeshLab to the last digit; the small gap to the textbook (≤ 0.09 %) is just a polygon mesh
approximating a round shape. Surface area, centre of mass, bounding box, thickness and mesh errors were checked the same
way. Values per part (each part's mass, contacts between parts) come from a voxel split and are approximate — the page
says so.

### 4. Check it for your use

<p align="center"><img src="docs/images/ui_checks_spaceshuttle.png" alt="The Checks tab: 3D printing, PC / WebGL and mobile tables with pass, warn and info verdicts" width="900"></p>

The Checks tab goes through each use — 3D printing, a PC or web game, mobile, physics — with the usual
requirements: is it closed, are there holes or crossed faces, are the UVs clean, is it within a sensible triangle and
texture budget, does it have collision and mass data. Each item gets pass, warn or fail (or just a value to look at).
Things only a human eye can judge, like seams in the texture, are left for you to look at rather than guessed.

## Under the hood

```
sheet ─► find the views and their roles ─► remove backgrounds ─► fit cameras
      ─► depth evidence from four depth models (present / absent / unknown)
      ─► generate the shape on a voted skeleton, regenerate where the evidence disagrees
      ─► repair details against the drawings ─► close into one solid, remesh ─► line up paired parts
      ─► texture and LODs ─► shape analysis and checks
```

The generator is Pixal3D (multi-view, conditioned with DINOv3). Around it: BiRefNet removes backgrounds, four depth
models (VGGT, MapAnything, Depth Anything 3, MoGe-2) act as witnesses, and SAM 3 helps find parts. After it comes my
own geometry work: repairing details against the drawings, closing the shape into one solid, remeshing, and lining up
paired parts.

The hard part turned out to be the drawings themselves. Hand-drawn or AI-drawn sheets aren't exact projections — scale
and height drift from view to view, shadows and backgrounds creep in — so most of the code reads the drawings before
generation and compares the result with them afterwards. Each module only offers evidence; decisions are made in one
place, and a view that didn't see a spot never gets to say it's empty. Stage by stage, in Korean:
[docs/OVERVIEW.md](docs/OVERVIEW.md).

## Why I made this

I've been building a set of small physics sandbox labs, and they need objects whose shape and mass hold up, not just
their looks. TrueShape3D started as the asset pipeline for them. Six labs exist so far, with many more planned:

| Lab | Physics in play |
|---|---|
| Crane Yard | gravity, tension, pendulum motion, torque, collision, breaking |
| Slingshot | elasticity, projectile motion, collision, restitution |
| Jump Car | slopes, friction, free fall, landing, real vehicle specifications |
| River Vessel Race | buoyancy, drag, propulsion, waves — fluid–rigid coupling |
| Water Rocket | pressure, outflow, thrust, a parachute's drag |
| Glider | lift, drag, angle of attack, stall |

Further out, I'd like to capture a real object once — from a webcam or a vision sensor instead of a drawing — and then
track and simulate it in real time from its geometry alone. Turning pictures into faithful, measured geometry is the
first step toward that.

## Requirements

| | |
|---|---|
| OS | Linux x86_64, or Windows 10/11 with WSL2 (tested: WSL2 Ubuntu 26.04; v0.1.0 was tested on 22.04) |
| GPU | NVIDIA RTX 30 series or newer, 8 GB VRAM or more (tested: RTX 3060 Ti 8 GB). FlashAttention 2 rules out the 20 series and older |
| RAM | 16 GB or more, 32 GB recommended |
| Disk | about 34 GB after the install (environments ~10.5 GB, model weights ~23 GB), a few GB more during it |
| Software | git, gcc/g++ 11–13 (where the default is newer, as Ubuntu 26.04's 15, `gcc-13`/`g++-13` beside it), Python 3.12 with venv, [Blender](https://www.blender.org/download/) (5.0 tested) |
| Account | a Hugging Face account with access to three gated models (below) |

**How long it takes on my RTX 3060 Ti 8 GB (WSL2):** the shape alone (`low`, no texture), 7 sheets × 28 runs — about
11 min on average (7–17 min), about 5.5 GB VRAM, about 14 GB RAM. With texture and LODs, a four-view sheet takes about
13–16 min. I haven't been able to try a 16 GB machine yet.

## Install

### Before you start

1. **Hugging Face access.** Request access on these pages (approval can take from minutes to a few days), then create
   a **Read** token at [Access Tokens](https://huggingface.co/settings/tokens):
   [facebook/sam3](https://huggingface.co/facebook/sam3) ·
   [facebook/VGGT-1B-Commercial](https://huggingface.co/facebook/VGGT-1B-Commercial) ·
   [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
   (DINOv3 can also come from Meta's site — [docs/SETUP.md](docs/SETUP.md)).
2. **Windows only — WSL2.** In PowerShell: `wsl --install -d Ubuntu-26.04`, then restart. Keep the NVIDIA driver on
   Windows up to date (WSL uses it; no driver inside Ubuntu). WSL takes half of Windows' RAM by default — on a 16 GB PC
   put `[wsl2]` and `memory=12GB` in `%UserProfile%\.wslconfig` and run `wsl --shutdown`. Install Blender on Windows in
   its default place; it is found from inside WSL.
3. **In Ubuntu (WSL or Linux):** `sudo apt install git build-essential gcc-13 g++-13`, and a Python 3.12 with venv.
   Ubuntu 26.04 ships no Python 3.12 package: get one with conda (`conda create -n py312 python=3.12` — what I used)
   or uv (`uv python install 3.12`), and hand it to the installer as `I3D_BASE_PY=<that python>`. Where `python3.12`
   is on the PATH, it is found by itself.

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
folder, `\\wsl.localhost\Ubuntu-26.04\home\<you>` in Explorer; a Windows drive (`/mnt/c`) is much slower. Then:

```bash
cd TrueShape3D-main          # a release's ZIP unpacks as TrueShape3D-<version>, e.g. TrueShape3D-0.2.0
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
`\\wsl.localhost\Ubuntu-26.04\home\<you>\TrueShape3D`). A console window starts the page inside WSL and your browser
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

Things to know before you try it:

- The output is a base mesh. Expect to refine it — the texture most of all — before it is a finished game asset or a
  final print.
- Surfaces no drawing shows (underside, inside, behind other parts) are the generator's guess and can come out broken,
  hollow or with stray thick pieces.
- Results vary with the random seed; a run that looks odd is often fixed by running it again.
- The drawings are read as if seen through the generator's own cameras (a 20° perspective); whether a drawing is
  orthographic or not can't be told from the picture.
- Texture colours are painted by the generator from the drawings, so fine patterns and emblems can differ, glass can
  keep the colour of the background behind it, and surfaces can look muddy up close.
- On an 8 GB card, large buildings with many broad walls can run out of GPU memory at the texture step. The run then
  tries again with the texture at a lower resolution (1024 → 896 → … 512), so such a model's texture can be a little
  coarser. If it still fails, add the job again: a new shape comes out, and the same shape fails the same way.
- Roughness and metalness are estimated from colour by rules, not by a model.
- Per-part masses and contact areas are approximate (see above).
- Models come out as glb. Most slicers want STL or 3MF: open `shape.glb` in Blender (already installed for the
  pipeline) and use File → Export.
- Linux or WSL2 with an NVIDIA GPU only; no macOS or native Windows.

## License

**Apache License 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)). Use, change and share the code for any purpose,
commercial included — assets for a paid game, prints you sell, client work, your own service. The code puts no limit on
what you make with it. Third-party code with its own notice stays under its own license
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

Model weights and outside code are downloaded at install time from their own sources, under their own licenses. All the
models allow commercial use; some (DINOv3, SAM 3, VGGT-1B-Commercial) carry prohibited-use clauses — summarised in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

**Built with DINOv3** — Meta's DINOv3 conditions the generator and gives the part features
([DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license)).

Issues are welcome; pull requests are not accepted for now ([CONTRIBUTING.md](CONTRIBUTING.md)).
Security problems: please report them privately ([SECURITY.md](SECURITY.md)).

If TrueShape3D is useful to you, you can support its development through
[GitHub Sponsors](https://github.com/sponsors/MilokLab). Thanks for taking a look!
