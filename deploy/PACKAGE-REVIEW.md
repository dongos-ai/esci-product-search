# Download-only package review

This records the completed gate **before** runtime installation. The subsequent separately
authorized Linux results are in `LINUX-VALIDATION.md`; the historical statements below
describe the archive-review stage.

At this gate no runtime dependency had been installed. The isolated WSL environment contained only the
pre-existing Ubuntu pip 24.0 bootstrap wheel. No global Python/system package, service, driver,
container engine or kernel configuration was changed. Docker remains unavailable/unbuilt.

The complete archive is under
`C:/Users/researcher/esci-data/validation/cpu-deploy-20261031/`; its `review/` directory contains
the original locked wheel manifest, exact 40 direct-URL/hash download recipe and log, distro
bootstrap report, per-wheel archive report, upstream code comparison and native linkage report.
The 40 wheel archives total 231,366,772 bytes. Download used `--no-index --require-hashes
--only-binary=:all: --no-deps --no-cache-dir`; it did not resolve or install additional packages.

## Integrity and payloads

- All 40 wheel hashes match the reviewed uv.lock selection. Their 6,158 member files pass exact
  RECORD coverage/hash/size checks, with safe relative paths and no symlinks/duplicate names.
- No `.pth`, sitecustomize/usercustomize or wheel `.data/scripts` payload was found. Declared
  console/plugin entry points are recorded rather than executed. They include ordinary CLI
  tools, AnyIO's pytest plugin, NumPy hooks, and OpenTelemetry's context/NoOp provider entries.
  No pytest, telemetry SDK/exporter or build backend is selected for the runtime.
- 192 native ELF files were inspected with the existing distro `readelf`, using anonymous
  memory descriptors. No native code was imported/executed and nothing was extracted into
  system/library paths. Reported versions reach GLIBC 2.28 and GLIBCXX 3.4.22. LightGBM needs
  system libgomp.so.1/libstdc++.so.6; the full official Bookworm base was chosen to retain its
  GCC runtime tree. An actual image/native import smoke test is still required.
- Review remained on logical CPUs 4/5 with a 1 GiB address-space limit. Peak wheel-review RSS was
  291,608 KiB; static native inspection peaked at 23,228 KiB. This is metadata/archive work,
  not a deployment latency or numerical model measurement.

## Unfamiliar package identity

These are upstream checks, not reliance on self-declared PyPI project_links:

| Package | Independent primary evidence | Exact archive/source result |
|---|---|---|
| httpx2 2.16.0 | [Pydantic migration documentation](https://pydantic.dev/docs/httpx2/get-started/migration/) and [Pydantic monorepo release](https://github.com/pydantic/httpx2/releases/tag/v2.16.0) | 31 Python files match tag commit 6bfbf296bd87891287b3b0335493c7317be4ef18; no mismatches/extra Python files |
| httpcore2 2.16.0 | Same official monorepo, its httpcore2 pyproject, and [tagged publish workflow](https://github.com/pydantic/httpx2/blob/v2.16.0/.github/workflows/publish.yml) | 31 Python files match the same immutable tag |
| opentelemetry-api 1.45.1 | [OpenTelemetry upstream release](https://github.com/open-telemetry/opentelemetry-python/releases/tag/v1.45.1) and release workflow | 30 Python files match upstream tag/tree 14971cef9c84c2354cbaf6871090896fad0f9a1a |
| hf-xet 1.7.0 | [Hugging Face source](https://github.com/huggingface/xet-core/tree/v1.7.0), its release workflow and PyPI publish-provenance subject | Exact wheel digest 2814a6e999d13464c4d679b788cc5d784eb5a4edfc638a31f10e9a11ab531ef8; publisher repository huggingface/xet-core, release.yml |

PyPI JSON file hashes/sizes match the locked wheels. The HTTPX2/core release workflow builds
both distributions and invokes `uv publish --trusted-publishing always`, using pinned Actions.
The PyPI Integrity API returned 404 for both 2.16.0 wheels and OpenTelemetry 1.45.1: no attestation
was available to verify for those exact files. Their pure-Python source match is recorded instead.
hf-xet returned a publish attestation naming the expected publisher and wheel digest. This review
read PyPI's provenance data; it did **not** independently re-verify Sigstore certificate/log
cryptography or reproduce the Rust binary build. Raw primary metadata/workflows are archived
under `deploy/provenance/` as data; upstream Python snapshots have `.py.txt` extensions and are
not imported or shipped in the image.

## Import/network behavior

HTTPX2/HTTPCore2 are HTTP client implementations. Inspection of their matching upstream
Python package code found API/class registration, not an automatic network request at package
initialization. No client request or aliasing function was executed during this review.

`hf_xet` imports a Rust extension. Its tagged module initializer registers APIs, initializes
logging and can raise the **process** soft file-handle limit. A profiling-only feature contains
an atexit callback. No hf_xet import occurred here. Tagged transfer telemetry is enabled by
default but explicitly gated off by the Hub privacy/offline flags; these gates are also
[documented by Hugging Face](https://huggingface.co/docs/hub/main/en/xet/telemetry).
Deployment requires HF_HUB_OFFLINE, HF_HUB_DISABLE_TELEMETRY, DO_NOT_TRACK and
TRANSFORMERS_OFFLINE, disables Xet use, and sets HF_XET_TELEMETRY_ENABLED=0. Serving reads
checked local ONNX/tokenizer bytes and has no need to start a Hub transfer.

OpenTelemetry here is API-only: its default trace/meter providers are NoOp/proxies and its
registered provider entries point to the matched API implementation. No SDK/exporter is in
the selected closure. Deployment pins the NoOp provider names, disables the SDK/exporters and
requires an internal network. Static inspection does not replace a network-blocked dynamic
import/startup check after an installation grant.

## Required next gate

Root must review these identities, archive/native findings and exact hashes before runtime
installation. Then install only these 40 archives into the isolated environment using offline
hash-checked binary-only/no-deps commands. Record installed metadata, Torch/training absence,
network-blocked import/tiny-ONNX checks and native-library loading. That remains a separate
Linux validation result; no Docker build, cgroup-enforced service, final-bundle load or cloud
claim has been established.
