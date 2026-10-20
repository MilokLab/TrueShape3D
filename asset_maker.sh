#!/usr/bin/env bash
# Starts the 3D asset maker's web page: http://localhost:8765 (or the port given). Ctrl+C stops it.
# usage: ./asset_maker.sh [port]      (install first: setup/install.sh — README)
set -e
cd "$(dirname "$(readlink -f "$0")")"
H=${I3D_HOME:-$PWD/runtime}
PY=${I3D_PY:-$H/envs/main/bin/python}
if [ ! -x "$PY" ]; then
  echo "Not installed yet — run setup/install.sh first (see README.md)."
  exit 1
fi
PORT=${1:-8765}
# a Linux desktop opens the page itself (under WSL, asset_maker.cmd opens it in Windows)
if [ -z "${WSL_DISTRO_NAME:-}" ] && [ -z "${I3D_NO_BROWSER:-}" ] && command -v xdg-open >/dev/null; then
  (sleep 5; xdg-open "http://localhost:$PORT" >/dev/null 2>&1 || true) &
fi
exec "$PY" -m image_to_3d.webui "$PORT"
