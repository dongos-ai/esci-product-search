"""Fail-closed CPU container entrypoint. Imports only stdlib until resource/offline checks pass."""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path, PurePosixPath

REQUIRED_ENV = {
    **dict.fromkeys(
        (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "NUMBA_NUM_THREADS",
            "POLARS_MAX_THREADS",
            "RAYON_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ),
        "2",
    ),
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_XET": "1",
    "HF_XET_TELEMETRY_ENABLED": "0",
    "HF_HUB_DISABLE_UPDATE_CHECK": "1",
    "DO_NOT_TRACK": "1",
    "OTEL_SDK_DISABLED": "true",
    "OTEL_TRACES_EXPORTER": "none",
    "OTEL_METRICS_EXPORTER": "none",
    "OTEL_LOGS_EXPORTER": "none",
    "OTEL_PYTHON_TRACER_PROVIDER": "default_tracer_provider",
    "OTEL_PYTHON_METER_PROVIDER": "default_meter_provider",
    "CUDA_VISIBLE_DEVICES": "",
}


def validate_env(env):
    for name, expected in REQUIRED_ENV.items():
        if env.get(name) != expected:
            raise ValueError(f"required offline/two-thread environment differs: {name}")


def validate_cpu(cpu_max, affinity):
    parts = cpu_max.split()
    if len(parts) != 2 or any(not re.fullmatch("[0-9]+", part) for part in parts):
        raise ValueError("a finite cgroup-v2 CPU quota is required")
    quota, period = map(int, parts)
    if min(quota, period) <= 0 or quota != 2 * period:
        raise ValueError("cgroup cpu.max must enforce exactly two CPUs")
    if (
        len(affinity) != 2
        or len(set(affinity)) != 2
        or any(type(c) is not int or c < 0 for c in affinity)
    ):
        raise ValueError("affinity must restrict this process to exactly two logical CPUs")
    return {"quota_cpus": quota / period, "cpu_max": cpu_max.strip(), "affinity": sorted(affinity)}


def readonly_mount(bundle, mountinfo):
    target = PurePosixPath(bundle)
    covered = []
    for line in mountinfo.splitlines():
        fields = line.split()
        if len(fields) < 7:
            continue
        name = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
        mount = PurePosixPath(name)
        if mount == target or mount in target.parents:
            covered.append((len(mount.parts), "ro" in fields[5].split(",")))
    if not covered:
        return False
    depth = max(d for d, _ in covered)
    return all(readonly for d, readonly in covered if d == depth)


def preflight():
    validate_env(os.environ)
    if os.name != "posix" or not hasattr(os, "sched_getaffinity"):
        raise ValueError("this deployment recipe supports Linux cgroup-v2 hosts only")
    evidence = validate_cpu(
        Path("/sys/fs/cgroup/cpu.max").read_text(), list(os.sched_getaffinity(0))
    )
    bundle = Path(os.environ.get("ESCI_BUNDLE", "/bundle")).resolve()
    if not readonly_mount(str(bundle), Path("/proc/self/mountinfo").read_text()):
        raise ValueError("immutable bundle must be mounted read-only")
    for name in ("torch", "transformers", "sentence_transformers"):
        if importlib.util.find_spec(name) is not None:
            raise ValueError(f"training runtime present in Torch-free deployment: {name}")
    expected = os.environ.get("ESCI_EXPECTED_BUNDLE_ID", "")
    if not re.fullmatch("[0-9a-f]{24}", expected):
        raise ValueError("ESCI_EXPECTED_BUNDLE_ID must name the exact frozen bundle")
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    if manifest.get("bundle_id") != expected:
        raise ValueError("mounted bundle differs from expected bundle ID")
    evidence.update(
        bundle_id=expected,
        bundle_path=str(bundle),
        bundle_readonly=True,
        workers=1,
        training_packages_present=False,
        configured_network_scope="internal Docker network",
        network_isolation_verified=False,
    )
    return bundle, evidence


def main():
    bundle, evidence = preflight()
    import uvicorn

    from esci_search.serving import create_app, load_engine

    engine = load_engine(bundle)
    print(json.dumps({"deployment_preflight": evidence}), flush=True)
    uvicorn.run(
        create_app(engine),
        host="0.0.0.0",
        port=8080,
        workers=1,
        access_log=False,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
