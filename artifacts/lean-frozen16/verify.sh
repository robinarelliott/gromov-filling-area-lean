#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
usage() { echo "Usage: bash verify.sh {24|96} [PROJECT [BUILD_DIR]]"; }
pairs=
args=(--workers "${WORKERS:-4}")
project="$HOME/open-math-agents/.oma/formal-conjectures"
case ${1:-} in
    -h|--help) usage; exit 0 ;;
    24|96)
        pairs=$1; shift; args+=(--pairs "$pairs")
        project=${FILLING_PROJECT:-"$HOME/math/gromov-filling-lower-bound"}
        if [[ -z ${FILLING_PROJECT:-} && ! -d $project && -d /private/tmp/frozen16-geometric-reference ]]; then
            project=/private/tmp/frozen16-geometric-reference
        fi ;;
    *) if (( $# )) && [[ ! -d $1 ]]; then usage >&2; exit 2; fi ;;
esac
if (( $# > 2 )); then usage >&2; exit 2; fi
project=${1:-$project}
[[ -f "$project/lean-toolchain" ]] || { echo "Pass the Lean project as the second argument or set FILLING_PROJECT." >&2; exit 2; }
python=( "${PYTHON:-python3.11}" )
imports=numpy
if [[ $pairs == 96 && -n ${FILLING_NORM_DATA:-} ]]; then
    args+=(--certificate "$FILLING_NORM_DATA")
    imports=sys
elif [[ $pairs == 96 ]]; then imports=numpy,scipy,clarabel; fi
if [[ -z ${PYTHON:-} ]] && ! "${python[@]}" -B -c "import $imports" 2>/dev/null; then
    if python3 -B -c "import $imports" 2>/dev/null; then python=(python3)
    elif command -v uv >/dev/null; then
        python=(uv run --offline --no-project --python 3.11 --with numpy)
        if [[ $pairs == 96 ]]; then python+=(--with scipy --with clarabel); fi
        python+=(python)
    else echo "Set PYTHON to an interpreter with $imports installed." >&2; exit 2; fi
fi
build=${2:-$(mktemp -d "${TMPDIR:-/tmp}/filling-proof.XXXXXXXX")}
echo "Verification build directory: $build"
exec "${python[@]}" -B "$src/RunVerification.py" "$project" "$build" "${args[@]}"
