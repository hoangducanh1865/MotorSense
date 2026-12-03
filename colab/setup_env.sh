#!/usr/bin/env bash
# Get the MotorSense Python env on a Colab VM (CPU or GPU) without reinstalling every session.
#
#   bash /content/drive/MyDrive/it/fpt/work/code/MotorSense/colab/setup_env.sh [--rebuild]
#   source /content/venvs/motorsense/bin/activate
#
# The venv (+ its uv-managed Python 3.11) is cached on Drive as one tarball in
#   /content/drive/MyDrive/it/fpt/data/venvs/
# and unpacked to local disk (/content/venvs) on each new VM: fast imports, no reinstall.
# Rebuilt only when colab/requirements.txt changes (or with --rebuild).
# TORCH_HOME points at Drive so the Hiera MAE-K400 / ResNet-50 ImageNet weights are downloaded once.
set -euo pipefail

# Without our Drive (another account's Colab, Kaggle): REPO=<checkout> CACHE= TORCH_HOME_DIR=<local dir> bash ...
REPO=${REPO:-/content/drive/MyDrive/it/fpt/work/code/MotorSense}
CACHE=${CACHE-/content/drive/MyDrive/it/fpt/data/venvs}   # empty: build only, no env tarball
case "$REPO $CACHE" in
  */content/drive/*) findmnt /content/drive >/dev/null || { echo "Google Drive is not mounted at /content/drive" >&2; exit 1; } ;;
esac
NAME=motorsense
ROOT=/content/venvs
VENV=$ROOT/$NAME
TORCH_HOME_DRIVE=${TORCH_HOME_DIR:-/content/drive/MyDrive/it/fpt/data/torch_hub}
export UV_PYTHON_INSTALL_DIR=$ROOT/.python-$NAME   # per-env: never clobbers other cached envs
REQ=$REPO/colab/requirements.txt
HASH=$(sha256sum "$REQ" | cut -c1-16)
TAR=$CACHE/$NAME-$HASH.tar.gz

command -v uv >/dev/null || pip install -q uv
mkdir -p "$ROOT" "$TORCH_HOME_DRIVE" ${CACHE:+"$CACHE"}

activate_hook() {  # make `source .../activate` also set TORCH_HOME
  grep -q TORCH_HOME "$VENV/bin/activate" || echo "export TORCH_HOME=$TORCH_HOME_DRIVE" >> "$VENV/bin/activate"
}
check() {
  "$VENV/bin/python" -c "import torch, torchvision, hiera, motorsense; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', '| torchvision', torchvision.__version__)"
}

if [ "${1:-}" != "--rebuild" ]; then
  if [ -f "$ROOT/.hash-$NAME" ] && [ "$(cat "$ROOT/.hash-$NAME")" = "$HASH" ] && check 2>/dev/null; then
    echo "Env already present on this VM."; exit 0
  fi
  if [ -n "$CACHE" ] && [ -f "$TAR" ]; then
    echo "Restoring env from $TAR ..."
    rm -rf "$VENV" "$UV_PYTHON_INSTALL_DIR"
    tar -I pigz -xf "$TAR" -C "$ROOT"
    echo "$HASH" > "$ROOT/.hash-$NAME"
    check && echo "Activate with: source $VENV/bin/activate" && exit 0
    echo "Restored env is broken; rebuilding."
  fi
fi

echo "Building env (requirements hash $HASH) ..."
rm -rf "$VENV" "$UV_PYTHON_INSTALL_DIR"
uv python install -q 3.11
uv venv -q --python 3.11 "$VENV"
uv pip install -q --python "$VENV/bin/python" --index-strategy unsafe-best-match -r "$REQ"
uv pip install -q --python "$VENV/bin/python" --no-deps -e "$REPO"
activate_hook
check
echo "$HASH" > "$ROOT/.hash-$NAME"

# Pre-fetch the baseline weights into TORCH_HOME on Drive (needs no GPU).
TORCH_HOME=$TORCH_HOME_DRIVE "$VENV/bin/python" - <<'EOF'
import hiera, torchvision
hiera.hiera_base_16x224(pretrained=True, checkpoint="mae_k400")
hiera.hiera_base_16x224(pretrained=True, checkpoint="mae_k400_ft_k400")
torchvision.models.resnet50(weights="IMAGENET1K_V2")
print("baseline weights cached")
EOF

[ -z "$CACHE" ] && { echo "Activate with: source $VENV/bin/activate"; exit 0; }
echo "Saving env to $TAR ..."
tar -I pigz -cf "$TAR.part" -C "$ROOT" "$NAME" ".python-$NAME"
mv "$TAR.part" "$TAR"
find "$CACHE" -maxdepth 1 -name "$NAME-*.tar.gz" ! -name "$(basename "$TAR")" -delete
echo "Activate with: source $VENV/bin/activate"
