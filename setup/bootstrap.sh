#!/usr/bin/env bash
# One-line install for Linux or WSL2 (12-02): gets the repository, then runs setup/install.sh in it.
#
#   curl -fsSL https://raw.githubusercontent.com/MilokLab/TrueShape3D/main/setup/bootstrap.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/MilokLab/TrueShape3D/main/setup/bootstrap.sh | bash -s -- --no-weights
#
#   I3D_DIR    where the repository goes (default ~/TrueShape3D; inside WSL, not on /mnt/c — much faster)
#   HF_TOKEN   a Hugging Face token (Read) for the gated models; asked for when not set and a terminal is there
#   I3D_REPO   the repository to clone (default the GitHub one)
#   --no-install   get (or update) the repository only; any other argument goes to setup/install.sh
# Run again to update the repository and resume an install that stopped: install.sh skips its finished steps.
set -euo pipefail
REPO=${I3D_REPO:-https://github.com/MilokLab/TrueShape3D.git}
DIR=${I3D_DIR:-$HOME/TrueShape3D}
die() { echo "bootstrap: $*" >&2; exit 1; }

INSTALL=1
ARGS=()
for a in "$@"; do
  if [ "$a" = "--no-install" ]; then INSTALL=0; else ARGS+=("$a"); fi
done

command -v git >/dev/null || die "git missing (sudo apt install git)"
case "$DIR" in
  /mnt/[a-z]/*) echo "bootstrap: note — $DIR is on a Windows drive; inside WSL (e.g. ~/TrueShape3D) is much faster" ;;
esac

if [ -d "$DIR/.git" ]; then
  echo "bootstrap: updating $DIR"
  git -C "$DIR" pull --ff-only
elif [ -e "$DIR" ] && [ -n "$(ls -A "$DIR" 2>/dev/null)" ]; then
  die "$DIR exists and is not a clone of the repository — move it or set I3D_DIR"
else
  echo "bootstrap: cloning into $DIR"
  git clone --depth 1 "$REPO" "$DIR"
fi

if [ "$INSTALL" = 1 ]; then
  if [ -z "${HF_TOKEN:-}" ] && [ ! -s "$HOME/.cache/huggingface/token" ] && (: </dev/tty) 2>/dev/null; then
    # (piped from curl, stdin is the script itself: the token is read from the terminal)
    echo "Hugging Face token (Read access; facebook/sam3, VGGT-1B-Commercial and dinov3 approved — README)."
    printf 'Paste it, or press Enter to log in later with runtime/envs/main/bin/hf auth login: '
    HF_TOKEN=
    read -rs HF_TOKEN </dev/tty || true
    echo
    if [ -n "$HF_TOKEN" ]; then export HF_TOKEN; fi
  fi
  cd "$DIR"
  bash setup/install.sh ${ARGS[@]+"${ARGS[@]}"}
fi

echo
if [ -n "${WSL_DISTRO_NAME:-}" ] && command -v wslpath >/dev/null; then
  echo "bootstrap: start it from Windows — double-click $(wslpath -w "$DIR")\\asset_maker.cmd"
else
  echo "bootstrap: start it with $DIR/asset_maker.sh"
fi
