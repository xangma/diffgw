#!/usr/bin/env bash
# Check the wheel using the smoke test shipped in its matching source archive.
set -euo pipefail
if (( $# < 2 || $# > 3 )); then
    echo "Usage: bash scripts/check_release_wheel.sh DIST_DIR VERSION [torch|jax|reference]" >&2
    exit 2
fi
dist=$(cd "$1" && pwd)
version=$2
shift 2
if (( $# == 0 )); then set -- torch jax reference; fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
tar -xOf "$dist/diffgw-$version.tar.gz" "diffgw-$version/scripts/check_installed_backend.py" > "$tmp/check.py"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
for backend in "$@"; do
    case "$backend" in torch|jax|reference) ;; *) exit 2 ;; esac
    "${PYTHON:-python}" -m venv "$tmp/$backend"
    py="$tmp/$backend/bin/python"
    if [[ "$backend" == torch && "$(uname -s)" == Linux ]]; then
        "$py" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
    fi
    "$py" -m pip install "$dist/diffgw-$version-py3-none-any.whl[$backend]"
    "$py" -m pip check
    (cd "$tmp" && "$py" -I check.py "$backend" --version "$version")
done
