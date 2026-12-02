# Hugging Face Spaces (Docker) image.
#
# The Space repository only carries this Dockerfile and the README frontmatter; the code itself is
# cloned from the public GitHub repository, so there is a single source of truth. After pushing to
# GitHub, use "Factory rebuild" in the Space settings (or `git commit --allow-empty && push` here)
# to pick up the new commit.
#
# Run the same image locally with:
#   docker build -t wildlife-abm .
#   docker run --rm -p 7860:7860 wildlife-abm

FROM python:3.12-slim

ARG REPO_URL=https://github.com/Nihal-Jesuraj/wildlife-abm.git
ARG REPO_REF=main

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=7860

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN git clone --depth 1 --branch "${REPO_REF}" "${REPO_URL}" .

# Pinned dependencies, then the package itself without re-resolving them.
RUN pip install --no-cache-dir -r requirements-viz.lock \
 && pip install --no-cache-dir -e . --no-deps

EXPOSE 7860
CMD ["solara", "run", "src/wildlife/viz/web.py", \
     "--host", "0.0.0.0", "--port", "7860", "--no-open", "--production"]
