# =============================================================================
# Agentic AI Chess Coach - container image
# =============================================================================
# This image installs a real OpenCL stack, not a stub:
#
#   ocl-icd-libopencl1  -> the ICD loader (libOpenCL.so.1). This is the library
#                          PyOpenCL actually opens at run time.
#   pocl-opencl-icd     -> PoCL, an open-source OpenCL implementation that
#                          exposes the container's CPU cores as a real OpenCL
#                          device. Free hosting tiers have no GPU, so this is
#                          what makes the kernels genuinely execute in the demo.
#   clinfo              -> lets you confirm the device from inside the container.
#
# The same evaluate.cl kernels run unchanged on your Intel Iris Xe locally and
# on PoCL in the container. That is the whole point of OpenCL being portable.
# =============================================================================

FROM python:3.11-slim

# -----------------------------------------------------------------------------
# System packages: the OpenCL runtime plus the few libraries Python needs.
# -----------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        ocl-icd-libopencl1 \
        opencl-headers \
        ocl-icd-opencl-dev \
        pocl-opencl-icd \
        clinfo \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Tell the ICD loader where to find vendor drivers. PoCL installs its .icd
# file here; being explicit avoids surprises on some base images.
ENV OCL_ICD_VENDORS=/etc/OpenCL/vendors

# -----------------------------------------------------------------------------
# A non-root user. Hugging Face Spaces expects UID 1000 and a writable HOME.
# -----------------------------------------------------------------------------
RUN useradd -m -u 1000 appuser
ENV HOME=/home/appuser \
    PATH=/home/appuser/.local/bin:$PATH

WORKDIR /app

# -----------------------------------------------------------------------------
# Python dependencies first, so Docker can cache this layer.
# -----------------------------------------------------------------------------
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

# -----------------------------------------------------------------------------
# Application code.
# -----------------------------------------------------------------------------
COPY . /app

# Build the starter network weights at image-build time so the first request
# is fast and the container needs no writable weights folder at run time.
RUN python tools/build_weights.py

# PyOpenCL and Streamlit both want a writable home directory for caches.
RUN mkdir -p /app/cache /home/appuser/.cache \
    && chown -R appuser:appuser /app /home/appuser

USER appuser

# PyOpenCL writes a kernel cache; point it somewhere writable and quiet.
ENV PYOPENCL_NO_CACHE=1 \
    PYOPENCL_COMPILER_OUTPUT=0 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# 7860 is what Hugging Face Spaces expects. Render reads $PORT instead, so the
# CMD below falls back to 7860 when $PORT is not set.
EXPOSE 7860

# A quick sanity check you can run yourself:
#     docker run --rm <image> clinfo --list

CMD streamlit run main.py \
    --server.port=${PORT:-7860} \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false
