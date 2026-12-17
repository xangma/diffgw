#!/usr/bin/env bash
# Build locally from a checkout, without putting any runner credentials in the context.
set -euo pipefail
cd "$(dirname "$0")"
pin=$(cat ../../formal/lean-toolchain)
release=${pin#leanprover/lean4:}
context=$(mktemp -d)
trap 'rm -rf -- "$context"' EXIT
install -m 755 "$(command -v uv)" "$context/uv"
install -m 755 "$(command -v elan)" "$context/elan"
cp Dockerfile "$context"
cp -aL "$(elan run "$pin" lean --print-prefix)" "$context/toolchain"
# Copy only tracked proof inputs, without borrowing a checkout's .lake builds.
seed="$context/seed"
mkdir -p "$seed/formal/verification" "$seed/scripts"
cp ../../formal/{*.lean,lean-toolchain,lakefile.toml} "$seed/formal/"
cp ../../formal/verification/{*.lean,lakefile.toml,lake-manifest.json,lean-toolchain} "$seed/formal/verification/"
cp ../../scripts/{check_derivative_proof,check_waveform_authority}.py "$seed/scripts/"
if (( $# == 0 )); then set -- cpu cuda; fi
for target in "$@"; do
    case "$target" in cpu|cuda) ;; *) exit 2 ;; esac
    docker build --network=host --target "$target" --build-arg LEAN_RELEASE="$release" \
        -t "${IMAGE_REPO:-diffgw-ci}:$target-$release" "$context"
done
