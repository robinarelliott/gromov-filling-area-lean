#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
if (( $# < 1 || $# > 2 )); then echo "Usage: $0 PROJECT [CERTIFICATE_DIR]" >&2; exit 2; fi
build=$(mktemp -d "${TMPDIR:-/tmp}/filling-surface.XXXXXXXX")
cert=${2:-"$build/input"}
if (( $# == 1 )); then "${PYTHON:-python3}" -B "$src/Generate24.py" "$cert"; fi
echo "Verification build directory: $build/lean"
exec "${PYTHON:-python3}" -B "$src/RunVerification.py" "$1" "$build/lean" --certificate "$cert"
