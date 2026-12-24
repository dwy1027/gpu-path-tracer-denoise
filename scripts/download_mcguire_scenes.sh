#!/usr/bin/env bash
# Optional: download a small subset of the McGuire Computer Graphics Archive.
# Large meshes are not committed to this repository.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/mcguire"
mkdir -p "$DEST"
echo "McGuire Computer Graphics Archive: https://casual-effects.com/data"
echo "Download scenes manually into $DEST if you want extra OBJ/glTF tests."
echo "Example (owner machine):"
echo "  curl -L -o $DEST/cornell.zip https://casual-effects.com/g3d/data10/common/model/cornellbox/cornellbox.zip"
