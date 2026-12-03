# Official docker.io/library/python, Linux amd64; proof is deploy/base-image.json.
# No remote Dockerfile frontend, apt step, project build or source distribution execution.
FROM python:3.12-bookworm@sha256:034c3e9d991f148d14c32ff8350286b91420baca7757d37819c7a9cc771317a0 AS wheels
WORKDIR /review
COPY deploy/requirements-cpu.txt deploy/runtime-lock.json uv.lock ./
RUN python -c "import hashlib,json,pathlib; r=json.loads(pathlib.Path('runtime-lock.json').read_bytes()); assert hashlib.sha256(pathlib.Path('uv.lock').read_bytes()).hexdigest()==r['uv_lock_sha256']; assert hashlib.sha256(pathlib.Path('requirements-cpu.txt').read_bytes()).hexdigest()==r['requirements_sha256']"
RUN python -m pip download --disable-pip-version-check --only-binary=:all: --require-hashes --no-deps --dest /wheelhouse -r requirements-cpu.txt

FROM python:3.12-bookworm@sha256:034c3e9d991f148d14c32ff8350286b91420baca7757d37819c7a9cc771317a0
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
    NUMBA_NUM_THREADS=2 POLARS_MAX_THREADS=2 RAYON_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 HF_XET_TELEMETRY_ENABLED=0 HF_HUB_DISABLE_UPDATE_CHECK=1 \
    DO_NOT_TRACK=1 OTEL_SDK_DISABLED=true OTEL_TRACES_EXPORTER=none OTEL_METRICS_EXPORTER=none \
    OTEL_LOGS_EXPORTER=none OTEL_PYTHON_TRACER_PROVIDER=default_tracer_provider OTEL_PYTHON_METER_PROVIDER=default_meter_provider \
    CUDA_VISIBLE_DEVICES="" HF_HOME=/tmp/hf NUMBA_CACHE_DIR=/tmp/numba \
    ESCI_BUNDLE=/bundle HOME=/tmp
WORKDIR /app
COPY --from=wheels /wheelhouse /wheelhouse
COPY deploy/requirements-cpu.txt /app/deploy/requirements-cpu.txt
RUN python -m pip install --no-index --find-links=/wheelhouse --only-binary=:all: --require-hashes --no-deps -r /app/deploy/requirements-cpu.txt && python -m pip check && rm -rf /wheelhouse
RUN python -c "import importlib.util; assert not any(importlib.util.find_spec(n) for n in ('torch','transformers','sentence_transformers'))"
COPY src /app/src
COPY deploy/runtime.py deploy/healthcheck.py deploy/runtime-lock.json deploy/base-image.json /app/deploy/
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=6s --start-period=120s --retries=3 CMD ["python", "-P", "/app/deploy/healthcheck.py"]
CMD ["python", "-P", "/app/deploy/runtime.py"]
