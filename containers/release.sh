#!/usr/bin/env bash
# Release the images. Nothing is uploaded unless --push is given: the default prints every command.
#   containers/release.sh [--push] [weights|build|publish]      (no step: all three, in this order)
#     weights   fetch the weights in Cargo/weights.lock.json into ./weights and verify their SHA-256
#     build     build slim and full (docker) and their SIF files, write SHA256SUMS, sign the SIF files
#     publish   push to ghcr.io (docker and ORAS), Docker Hub, Hugging Face, and create a Zenodo draft
# Settings (environment): GHCR_OWNER, DOCKERHUB_USER, HF_REPO (a model repo for the SIF), HF_TOKEN, ZENODO_TOKEN,
# SIGN_KEY (apptainer key index, default 0). Registry logins are done beforehand (docker login, apptainer remote login).
# The Zenodo deposit stays a draft: publish it by hand on the website after checking it (publishing cannot be undone).
set -euo pipefail
cd "$(dirname "$0")/.."
push=0; [ "${1:-}" = --push ] && { push=1; shift; }
step=${1:-all}
version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/patternenhancer/__init__.py)
name=patternenhancer
ghcr=ghcr.io/${GHCR_OWNER:-OWNER}/$name hub=${DOCKERHUB_USER:-USER}/$name hf=${HF_REPO:-OWNER/$name-images}
sing=$(command -v apptainer || command -v singularity || echo apptainer)
dist=dist
[ $push = 1 ] || echo "# dry run: commands are printed, not executed (add --push to run them)"

run() { echo "+ $*"; if [ $push = 1 ]; then "$@"; fi; }

if [ $push = 1 ]; then
  for v in GHCR_OWNER DOCKERHUB_USER HF_REPO HF_TOKEN ZENODO_TOKEN; do
    [ "$step" != publish ] && [ "$step" != all ] || [ -n "${!v:-}" ] || { echo "set $v" >&2; exit 1; }
  done
fi

if [ "$step" = weights ] || [ "$step" = all ]; then
  run patternenhancer weights fetch weights
  run python3 containers/check_weights.py Cargo/weights.lock.json weights
fi

if [ "$step" = build ] || [ "$step" = all ]; then
  for t in slim full; do
    run env OUT=$dist/$name-$version-$t.sif containers/build.sh $t --sif
    run "$sing" sign --keyidx "${SIGN_KEY:-0}" $dist/$name-$version-$t.sif
  done
  echo "+ (cd $dist && sha256sum $name-$version-*.sif > SHA256SUMS)"
  [ $push = 0 ] || (cd $dist && sha256sum $name-$version-*.sif > SHA256SUMS)
fi

if [ "$step" = publish ] || [ "$step" = all ]; then
  for t in slim full; do
    sif=$dist/$name-$version-$t.sif
    if [ $push = 0 ] || command -v docker >/dev/null; then  # without Docker only the SIF files are published
      for to in $ghcr $hub; do
        run docker tag $name:$version-$t $to:$version-$t
        run docker push $to:$version-$t
      done
    fi
    run "$sing" push $sif oras://$ghcr:$version-$t-sif
    run hf upload "$hf" $sif $name-$version-$t.sif
  done
  run hf upload "$hf" $dist/SHA256SUMS SHA256SUMS
  # Zenodo: create a draft, upload the files into its bucket; publish it by hand
  z=https://zenodo.org/api/deposit/depositions
  echo "+ curl -X POST $z -H 'Authorization: Bearer \$ZENODO_TOKEN' -H 'Content-Type: application/json' -d '{}'"
  echo "+ curl -X PUT <bucket-url>/<file> --upload-file <file>   # for SHA256SUMS, Cargo/weights.lock.json and the SIF files"
  if [ $push = 1 ]; then
    bucket=$(curl -sf -X POST $z -H "Authorization: Bearer $ZENODO_TOKEN" -H 'Content-Type: application/json' -d '{}' \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["links"]["bucket"])')
    for f in $dist/SHA256SUMS Cargo/weights.lock.json $dist/$name-$version-*.sif; do
      curl -sf -X PUT "$bucket/$(basename "$f")" -H "Authorization: Bearer $ZENODO_TOKEN" --upload-file "$f"
    done
    echo "Zenodo draft created: add metadata and publish it on the website"
  fi
fi
