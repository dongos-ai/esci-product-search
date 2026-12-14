# CPU deployment proposal

**Status: recipe/parser tests, archive review, offline isolated WSL installation and base
query-vector parity passed. No image build/pull, container run, public deployment or cloud
measurement.** The approved 40 wheel archives were downloaded with exact hashes, statically
inspected and then installed only after the separate dependency review. `PACKAGE-REVIEW.md`
preserves that review; `LINUX-VALIDATION.md` records the authorized Linux validation.

The Dockerfile uses the [official Python image](https://hub.docker.com/_/python), Linux amd64,
Python 3.12.16/Bookworm. Its exact platform manifest is
`sha256:034c3e9d991f148d14c32ff8350286b91420baca7757d37819c7a9cc771317a0`.
The registry manifest and configuration bytes were checked against their reported digests;
the recorded observation is in `base-image.json`. A digest pins image contents, unlike a
mutable tag. [Docker's digest documentation](https://docs.docker.com/reference/cli/docker/image/pull/)
describes this behavior. The full Bookworm base retains its compiler runtime dependency tree,
avoiding an additional apt/system-package installation step. Native-library loading still
needs an actual Linux smoke test. This recipe makes no security-update/freshness claim for
an immutable image after the recorded observation.

## Dependency review

The source is the existing `uv.lock`, not a new resolution. Regenerate without network:

```powershell
uv export --frozen --offline --no-dev --extra ir --extra serve --no-emit-project --format requirements-txt --no-header --no-annotate --output-file deploy/requirements-cpu.txt
```

This follows [uv's lockfile export workflow](https://docs.astral.sh/uv/concepts/projects/export/).
The checked export has 40 Linux runtime packages and 231,366,772 bytes of selected wheel
archives. `runtime-lock.json` lists every selected Linux CPython 3.12/glibc-compatible wheel,
its PyPI URL, SHA256 and size, plus exact lock/export/auditor hashes. The export retains its
universal marker/hash records; pip evaluates those markers inside Linux. The auditor checks
that the Linux requirements exactly equal the root dependencies plus the ir and serve extras,
with no dev group or ML extra, and that every selected wheel belongs to the frozen lock.

```powershell
python deploy/audit_lock.py --out deploy/runtime-lock.json
```

Use the already-installed reviewed environment to run this audit; it imports `packaging` and
otherwise reads local metadata. It never invokes pip, a shell, a hook, a model or a network
client. Docker installs only locked wheels with `--require-hashes --only-binary=:all: --no-deps`.
No source distributions, project install, hatchling/build isolation or unpinned bootstrap are
used. The image's existing pip is part of the pinned official image. No apt step is added.

Torch, Transformers, sentence-transformers, NVIDIA wheels, training/build tools and dev
packages are absent from the selected closure. Tokenizers brings Hugging Face Hub/hf-xet;
the locked FastAPI package also brings `opentelemetry-api` transitively. No telemetry SDK/exporter
is selected. HF offline/telemetry-disable and OpenTelemetry-disable/no-exporter variables are
required, and the runtime network is internal. The new recipe/scripts contain no remote-code
loading, telemetry sender, install hook, shell interpolation or automatic model download.
These checks describe this recipe and metadata; they do not prove every third-party binary
benign. The exact downloaded wheel contents were statically reviewed before the isolated
Linux installation and network-blocked import checks.

## Runtime contract

`runtime.py` imports only the standard library until startup checks pass. It requires Linux
cgroup v2, `cpu.max` equal to exactly two CPU units, affinity to exactly two logical CPUs,
every numeric/Rayon thread limit set to 2, tokenizer parallelism disabled, offline flags,
no installed training runtime, and a read-only bundle mount with the explicitly expected
24-character bundle ID. `load_engine` then verifies the complete immutable bundle. A full
hybrid deployment needs the new checked ONNX query package, not an old Torch query package.

The process runs as UID/GID 10001, one Uvicorn worker, and uses the existing application's
one-search semaphore: excess simultaneous search requests receive 429. Uvicorn's separate
concurrency/503 limiter is not enabled. Request/query access logging is disabled. `/health`
returns ready plus the exact bundle ID; the local health checker disables proxy discovery.

The Compose proposal mounts the bundle read-only, uses a read-only root plus a bounded
temporary filesystem, caps CPU quota/affinity and memory, publishes only host 127.0.0.1:8080,
and uses an internal Docker network. Port forwarding and external-egress isolation must be
verified on the actual engine after a build; they have not been claimed from parser tests.
Two guest/container logical CPUs do not establish physical-core isolation from Windows or
other host work. Any resulting latency evidence must identify that local host/scope.

After review and only when an existing compatible container engine is available:

```powershell
$env:ESCI_BUNDLE_HOST = 'ABSOLUTE-IMMUTABLE-BUNDLE-DIRECTORY'
$env:ESCI_EXPECTED_BUNDLE_ID = 'ACTUAL-24-CHARACTER-BUNDLE-ID'
$env:ESCI_CPUSET = 'APPROVED-TWO-LINUX-LOGICAL-CPU-IDS'
docker compose -f deploy/compose.yaml build
docker compose -f deploy/compose.yaml up -d
```

These are unexecuted examples, not a request to install Docker or start services. Do not
substitute a current arbitrary bundle for the final frozen operating point. Record image ID,
bundle ID, installed package list, startup/preflight output, health, one search, busy 429,
quota/affinity, read-only mount and egress checks before running the release load test.

## Existing-host findings and next review gate

Read-only inspection found no Docker/Podman executable or Docker daemon socket in Windows
or the existing Ubuntu 24.04 WSL distribution. WSL has Python 3.12.3 and venv/ensurepip modules,
but no global pip, uv or `packaging`; its current `cpu.max` is unlimited. No system package,
service, driver, daemon or global Python environment was changed.

A separate Linux environment now exists at
`/home/researcher/.cache/esci-search/deploy-validation-20261031`, containing the inspected distro
pip 24.0 and exactly the 40 approved runtime packages. The archives were downloaded into
`C:/Users/researcher/esci-data/validation/cpu-deploy-20261031/wheels`; review reports are beside them
under `review/`. Following dependency approval, Torch-free imports and the same 64-query
base ONNX parity check passed inside a rootless private network namespace. This is **not**
a Docker build or an enforced two-CPU deployment proof. No full or learned bundle or server
has been loaded there. Installing an engine or system service remains outside this proposal.

## Final-selected supplemental validation, 2026-11-17

The base-only observations above record the 2026-10-31 validation. On 2026-11-17, the
final learned bundle `8b8a2e35563449f890e547da` passed a functional smoke test in the
existing WSL2 environment. The server loaded the engine once under a two-CPU quota,
affinity 4/5, a 12 GiB memory cap and zero swap, with a read-only bundle and a private
loopback-only network. Both Windows and WSL passed the 14 GiB available-memory gates.
Health, search, deliberate component faults, busy 429 and ASGI shutdown passed. Cleanup
removed the owned unit and cgroup and preserved ancestor limits.
[Final Linux proof](../results/completion/final-linux-smoke-v2-8b8a2e35563449f890e547da.json).

Two earlier attempts stopped before model loading because host and guest wall clocks
disagreed. Both failure receipts remain preserved. The supplemental harness now binds
the exact readiness nonce to the Windows memory response and enforces ten-second
freshness with local monotonic clocks. Nine synthetic harness tests passed before the
successful rerun. The frozen runtime, dependencies and model bundle retained their hashes.
The public snapshot omits the local harness. The [Linux validation notes](LINUX-VALIDATION.md) describe the checks.

The same bundle completed the Windows HTTP load test at 1/2/5 offered QPS and closed
concurrency 1/2/5, with rejection counts and success-conditional latency in the report.
These measurements cover local Windows serving and functional WSL validation. Docker
build/pull, container execution, cloud deployment and hosted Hugging Face serving remain
unrun. [Windows HTTP report](../results/loadtest/20261117T163737Z-348f71.json).
