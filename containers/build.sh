#!/usr/bin/env bash
# Build an image from the repository root.
#   containers/build.sh slim|full|legacy [--sif]
# docker (preferred): builds containers/Dockerfile; --sif also converts the result to a SIF with apptainer or singularity.
# no docker: builds the wheel and the SIF straight from containers/patternenhancer.def (slim) and patternenhancer-full.def (full).
# A SIF converted from a Docker image has no apps or help text; the def-built ones do.
# SIF_BUILD_FLAGS=--fakeroot builds the SIF without root (needs user namespaces).
# `full` needs ./weights (containers/release.sh weights); without docker it layers patternenhancer-full.def on the slim SIF. Output: $OUT (default dist/patternenhancer-<target>.sif).
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:?usage: build.sh slim|full|legacy [--sif]}; sif=${2:-}
case $target in slim|full|legacy) ;; *) echo "unknown target $target" >&2; exit 2 ;; esac
version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/patternenhancer/__init__.py)
image=patternenhancer:$version-$target
out=${OUT:-dist/patternenhancer-$version-$target.sif}
sing=$(command -v apptainer || command -v singularity || true)
mkdir -p "$(dirname "$out")"

if [ "$target" = full ]; then
  python3 containers/check_weights.py Cargo/weights.lock.json weights
fi
if command -v docker >/dev/null; then
  docker build -f containers/Dockerfile --target "$target" -t "$image" .
  if [ "$sif" = --sif ]; then
    [ -n "$sing" ] || { echo "--sif needs apptainer or singularity" >&2; exit 1; }
    "$sing" build --force ${SIF_BUILD_FLAGS:-} "$out" "docker-daemon://$image"
  fi
elif [ "$target" = slim ] && [ -n "$sing" ]; then
  rm -f dist/patternenhancer-*.whl  # the def copies dist/patternenhancer-*.whl
  uv build --wheel
  "$sing" build --force ${SIF_BUILD_FLAGS:-} "$out" containers/patternenhancer.def
elif [ "$target" = full ] && [ -n "$sing" ]; then
  slim=${out%-full.sif}-slim.sif
  [ -f "$slim" ] || OUT=$slim "$0" slim
  "$sing" build --force ${SIF_BUILD_FLAGS:-} --build-arg SLIM="$slim" "$out" containers/patternenhancer-full.def
else
  echo "need docker, or apptainer or singularity, for target $target (legacy needs docker)" >&2
  exit 1
fi
