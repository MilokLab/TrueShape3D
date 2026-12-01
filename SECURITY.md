# Security

## Reporting a vulnerability

Please **do not open a public issue** for a security problem. Use GitHub's private reporting instead: the
**Security** tab of this repository → **Report a vulnerability**. Only the maintainer sees the report.

Say what is affected, how to reproduce it, and what an attacker could do with it. Reports are handled on a best-effort
basis (this is a one-person project); you will get an answer in the report's thread.

## Supported versions

Only the latest commit on `main` (and the latest release) is fixed. Please check that the problem is still there before
reporting it.

## What to know when you run TrueShape3D

- **The web page has no login.** It runs jobs, hands out their files and writes to the save folder it is given. By
  default it listens on this machine only (`127.0.0.1`). Setting `I3D_HOST=0.0.0.0` opens it to your network — do that
  only on a network you trust, and never expose it to the internet.
- **Models and outside code are downloaded at install time** from Hugging Face, GitHub and PyPI at pinned versions and
  commits (`setup/`). BiRefNet runs with `trust_remote_code`; its remote files were reviewed for the pinned revision.
- **Imported `.glb` files and input pictures** are parsed locally by trimesh and Pillow. Treat files from unknown sources
  the way you would treat any download.
- **Your Hugging Face token** stays on your machine (`~/.cache/huggingface`); this repository never asks you to paste it
  anywhere else.
