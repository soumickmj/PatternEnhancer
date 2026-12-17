# syntax=docker/dockerfile:1
# Build from the repository root:  docker build -f containers/Dockerfile --target slim|full -t patternenhancer:<tag> .
#   slim    code and pinned environment, no weights: each is downloaded at its first use, into /cache (bind a folder there to keep it)
#   full    slim plus every weight in Cargo/weights.lock.json (ours and those of other projects), copied from ./weights (made by containers/release.sh)
#           and hash-checked during the build; offline
#   legacy  UNTESTED recipe for reproducing the original repositories (old torch, Lightning 1.x, torch-radon)
# The CUDA runtime comes with the torch wheels (cu126); the host only needs an NVIDIA driver (--nv / --gpus all).
ARG PYTHON=3.12

FROM python:${PYTHON}-slim AS env
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY containers/requirements.lock /tmp/requirements.lock
RUN pip install --require-hashes -r /tmp/requirements.lock

FROM env AS wheel
RUN pip install build
# a bind mount, not COPY: the context also holds weights/ (gigabytes) that the wheel must not see
RUN --mount=type=bind,source=.,target=/src,rw python -m build --wheel --outdir /wheels /src

FROM env AS slim
ENV PATTERNENHANCER_WEIGHTS=/opt/patternenhancer/weights \
    GRADIO_ANALYTICS_ENABLED=False HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 ANONYMIZED_TELEMETRY=False \
    PATTERNENHANCER_CACHE=/cache HF_HOME=/cache/huggingface MPLCONFIGDIR=/tmp/mpl
RUN --mount=from=wheel,source=/wheels,target=/wheels pip install --no-deps /wheels/*.whl \
    && mkdir -p /opt/patternenhancer/docs /opt/patternenhancer/weights /work /cache && chmod 1777 /work /cache
COPY --chmod=644 LICENSE NOTICE containers/ASTRA-NOTICE.md /opt/patternenhancer/docs/
LABEL org.opencontainers.image.title="patternenhancer" \
      org.opencontainers.image.licenses="Apache-2.0 AND GPL-3.0-only (ASTRA, cone extra)" \
      org.opencontainers.image.description="Research use only. Not a medical device."
# Logs and checkpoints (lightning_logs/, runs/) go to the working directory: bind a host folder on /work.
# not root: files written to a bound folder belong to this uid; run with --user $(id -u):$(id -g) to match the host
USER 10001:10001
WORKDIR /work
ENTRYPOINT ["patternenhancer"]
CMD ["list"]

FROM slim AS full
# readable for every user, whatever the modes on the host
COPY --chmod=755 weights/ /opt/patternenhancer/weights/
COPY --chmod=644 Cargo/weights.lock.json /opt/patternenhancer/docs/weights.lock.json
RUN --mount=type=bind,source=containers/check_weights.py,target=/check_weights.py \
    python /check_weights.py /opt/patternenhancer/docs/weights.lock.json /opt/patternenhancer/weights
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HUB_CACHE=/opt/patternenhancer/weights/third-party/hub TORCH_HOME=/opt/patternenhancer/weights/third-party/torch

# ---- legacy: UNTESTED best-effort recipe -----------------------------------------------------------------------------
# For regenerating reference outputs of the original repositories (pd-unet CT/cone-beam: torch-radon, Lightning 1.x).
# torch-radon is compiled with nvcc against the installed torch, so this needs the CUDA *devel* image and the build can
# fail on newer compilers or architectures; adjust TORCH_CUDA_ARCH_LIST to the GPU (V100 7.0, A100 8.0, H100 9.0).
# torch-radon: branch v2 (the one with Volume2D/Volume3D/ConeBeam that pd-unet imports), pinned to its commit of 2026-12-14.
# The original code lives in ../legacy and is bound in at run time, it is not copied here.
FROM nvidia/cuda:11.7.1-cudnn8-devel-ubuntu22.04 AS legacy
ARG TORCH_CUDA_ARCH_LIST="7.0 8.0 9.0"
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} FORCE_CUDA=1
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip python3-dev git build-essential \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117 \
    && pip install pytorch-lightning==1.5.10 "numpy<1.24" scipy scikit-image==0.19.3 pandas nibabel h5py opencv-python-headless \
       matplotlib tqdm torchinfo pytorch-complex==0.1.1 pynufft piq tensorboard "setuptools<70" wheel
RUN pip install --no-build-isolation git+https://github.com/matteo-ronchetti/torch-radon.git@10afd3c982dd1248182eb461c107c1115cd34d25 \
    && pip install --no-build-isolation "git+https://github.com/phernst/pytorch_radon.git@35be305ba0d13ab6a145da4fd873679be9474fe3#egg=pytorch_radon"
ENV PYTHONPATH=/legacy
WORKDIR /legacy
CMD ["python3", "-c", "import torch, torch_radon; print(torch.__version__, torch.cuda.is_available())"]
