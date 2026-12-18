# Use build-images.sh to supply the pinned Lean installation and local tools.
FROM ubuntu:24.04 AS base
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates curl git libgomp1 python3 python3-venv zstd && rm -rf /var/lib/apt/lists/*
COPY uv /usr/local/bin/uv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin \
    UV_NO_CACHE=1 UV_HTTP_TIMEOUT=180 UV_CONCURRENT_DOWNLOADS=4 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
RUN uv venv --seed --python /usr/bin/python3 /opt/venv && \
    uv pip install numpy==2.4.6 scipy==1.17.1 mpmath==1.3.0 sympy==1.14.0 \
    pytest build setuptools wheel

FROM base AS cuda
RUN uv pip install 'jax[cuda13]==0.10.2' torch==2.16.0 && uv pip check

FROM base AS cpu
RUN uv pip install jax==0.10.2 && \
    uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu' && uv pip check
ENV ELAN_HOME=/opt/elan JAX_PLATFORMS=cpu LEAN_NUM_THREADS=6
COPY elan /usr/local/bin/elan
RUN ln -s elan /usr/local/bin/lake && ln -s elan /usr/local/bin/lean
ARG LEAN_RELEASE
COPY toolchain/ /opt/elan/toolchains/leanprover--lean4---${LEAN_RELEASE}/
RUN elan run leanprover/lean4:${LEAN_RELEASE} lean --version

# Only the pinned packages are reused. Each job has its own writable layer.
COPY seed/ /opt/diffgw-lean/
RUN cd /opt/diffgw-lean && RAYON_NUM_THREADS=6 python -S -m scripts.check_derivative_proof --dependencies-only && \
    rm -rf /root/.cache/mathlib
ENV DIFFGW_LEAN_SEED=/opt/diffgw-lean/formal/verification
