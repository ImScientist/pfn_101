# Training image for the minimal PFN code in `src/` (GPU via the NVIDIA Container Toolkit).
#
# No CUDA base image is needed: on Linux, the locked torch wheels (uv.lock) ship their own CUDA 13
# runtime libraries as pip packages; the container toolkit only injects the host's NVIDIA driver,
# which must support CUDA 13 (driver >= 580).
#
# Build (on an Apple Silicon Mac, cross-build for the Linux/x86_64 GPU machine):
#   docker buildx build --platform linux/amd64 -t pfn-train .
# Run on the GPU machine. configs/ and benchmarks/ are not part of the image: mount them from the host (they must
# exist on the machine that runs the container, e.g. a repository checkout). The run folder with config.yaml,
# metadata.yaml, model.pt and tensorboard/ is written to the mounted ./outputs directory:
#   docker run --rm --gpus all \
#       -v "$PWD/configs:/app/configs:ro" -v "$PWD/benchmarks:/app/benchmarks:ro" -v "$PWD/outputs:/app/outputs" \
#       pfn-train --config configs/gp_hyperprior.yaml training.epochs=50 --output_dir outputs/run1

FROM python:3.12-slim-bookworm

# Pin uv to a known version (same as used locally to create uv.lock).
COPY --from=ghcr.io/astral-sh/uv:0.7.19 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first (cached layer; only rebuilt when pyproject.toml / uv.lock change).
# --frozen: install exactly what uv.lock specifies, fail instead of re-resolving.
# Installs `dependencies`, the `dev` group (jupyter, seaborn; included by default) and the `hpo` extra (optuna,
# for `src/hpo.py`).
# The optional extras `baselines` and `legacy` are skipped (uv only installs extras requested with --extra).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=.python-version,target=.python-version \
    uv sync --frozen --no-install-project --extra hpo

ENV PATH="/app/.venv/bin:$PATH"

COPY src ./src

# Run as a non-root user so files written to bind mounts (outputs/, benchmarks/) belong to the host user instead
# of root. UID/GID must match the host user on the machine that runs the container (`id -u` / `id -g`; 1000 is
# the default for the first user on most Linux systems). Override at build time if needed:
#   docker buildx build --platform linux/amd64 --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t pfn-train .
# or at run time with `docker run --user "$(id -u):$(id -g)" -e HOME=/tmp ...`.
# The venv in /app/.venv stays owned by root; the user only needs to read it.
ARG UID=1000
ARG GID=1000
RUN groupadd --gid "$GID" pfn \
    && useradd --uid "$UID" --gid "$GID" --create-home --shell /usr/sbin/nologin pfn
USER pfn

ENTRYPOINT ["python", "-m"]
CMD ["src.train", "--help"]
