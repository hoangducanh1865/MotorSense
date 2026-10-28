#!/usr/bin/env bash
# Sets up 3D hand reconstruction fine-tuning (hand-only ArcticNet-SF) next to this file:
#   third_party/arctic          official ARCTIC code at a pinned commit + arctic_sf_hands.patch
#   third_party/EgoForce_code   official EgoForce code (data loaders for the ARCTIC-ego / H2O / HOT3D release)
# ARCTIC and EgoForce keep their own licences (non-commercial research use); nothing of theirs is copied here.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TP="$HERE/third_party"
mkdir -p "$TP"
ARCTIC_COMMIT=49f3eb4b7f01663172576357bb3d95695d7a7689
EGOFORCE_COMMIT=480ffb358516d0d7f971ec9da99b7bb07635731e
if [ ! -d "$TP/arctic" ]; then
    git clone https://github.com/zc-alexfan/arctic.git "$TP/arctic"
    git -C "$TP/arctic" checkout -q "$ARCTIC_COMMIT"
    git -C "$TP/arctic" apply "$HERE/arctic_sf_hands.patch"
    echo "ARCTIC patched (method arctic_sf_hands)"
fi
if [ ! -d "$TP/EgoForce_code" ]; then
    git clone https://github.com/dfki-av/EgoForce.git "$TP/EgoForce_code"
    git -C "$TP/EgoForce_code" checkout -q "$EGOFORCE_COMMIT"
fi
mkdir -p "$TP/arctic/data/body_models"
if [ ! -e "$TP/arctic/data/body_models/mano" ]; then
    cat <<MSG
MANO is required and cannot be redistributed. Register at https://mano.is.tue.mpg.de, download the MANO models
and place MANO_RIGHT.pkl / MANO_LEFT.pkl in
  $TP/EgoForce_code/_DATA/mano/
(see the EgoForce README), then run:
  ln -s $TP/EgoForce_code/_DATA/mano $TP/arctic/data/body_models/mano
MSG
fi
