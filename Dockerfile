# Topolux with COLMAP (CUDA build). Run with GPU dense matching:
#   docker run --gpus all -v "$PWD":/data topolux run
# Without a GPU the dense stage falls back to the sparse cloud.
ARG BASE=colmap/colmap:latest

FROM ${BASE} AS build
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv python3-dev build-essential \
 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/topolux
ENV PATH=/opt/topolux/bin:$PATH
COPY pyproject.toml CMakeLists.txt README.md LICENSE NOTICE /src/
COPY cpp /src/cpp
COPY python /src/python
RUN pip install "/src[geo]"

FROM ${BASE}
LABEL org.opencontainers.image.source="https://github.com/Topolux/topolux" \
      org.opencontainers.image.description="Open-source photogrammetry" \
      org.opencontainers.image.licenses="Apache-2.0"
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/topolux /opt/topolux
ENV PATH=/opt/topolux/bin:$PATH
WORKDIR /data
ENTRYPOINT ["topolux"]
CMD ["--help"]
