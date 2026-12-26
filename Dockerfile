FROM python:3.12-slim-trixie AS base

RUN apt-get update \
    && apt-get install -y --no-install-recommends libcairo2 libgfortran5 openmpi-bin \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/midgard

FROM base AS engine

ARG ERF_BUILD_JOBS=2
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake gfortran git libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

COPY native/erf/ native/erf/
COPY scripts/build_erf.py scripts/build_erf.py
RUN python scripts/build_erf.py --jobs "$ERF_BUILD_JOBS"

FROM base AS runtime

ENV MPLBACKEND=Agg \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt requirements-geography.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY aschammeli.py geography_config.json ./
COPY geography/ geography/
COPY weather/ weather/
COPY generated_geography/ generated_geography/
COPY scripts/ scripts/
COPY --from=engine /opt/midgard/build/erf/bin/ build/erf/bin/

ARG MIDGARD_UID=1000
ARG MIDGARD_GID=1000
RUN if ! getent group "$MIDGARD_GID" >/dev/null; then groupadd -g "$MIDGARD_GID" midgard; fi \
    && useradd --create-home --uid "$MIDGARD_UID" --gid "$MIDGARD_GID" midgard \
    && install -d -o "$MIDGARD_UID" -g "$MIDGARD_GID" runs

USER midgard
STOPSIGNAL SIGINT
ENTRYPOINT ["python", "aschammeli.py"]
CMD ["--help"]
