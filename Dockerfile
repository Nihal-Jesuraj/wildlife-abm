# Container image for the optional live visualisation (Solara app).
#
#   docker build -t wildlife-abm .
#   docker run --rm -p 7860:7860 wildlife-abm
#   open http://localhost:7860
#
# The core package is a plain library; the image only adds the `viz` extra so the
# Solara app can be served. Python 3.12 matches requirements-viz.lock.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=7860

WORKDIR /app

# Dependencies first so the layer is cached while the source changes.
COPY requirements.lock requirements-viz.lock pyproject.toml ./
RUN pip install --no-cache-dir -r requirements-viz.lock

COPY README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e . --no-deps

# Solara serves on all interfaces so the container port is reachable.
# $PORT lets any host (Render, Fly, Cloud Run) choose the port; Spaces uses the 7860 default.
EXPOSE 7860
CMD solara run src/wildlife/viz/web.py --host 0.0.0.0 --port "${PORT:-7860}" --no-open --production
