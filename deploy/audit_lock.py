"""Offline review of the frozen ir+serve export; never downloads or installs anything."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlparse

from packaging.markers import Marker, default_environment
from packaging.requirements import Requirement
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

DENIED = {
    "torch",
    "transformers",
    "sentence-transformers",
    "accelerate",
    "triton",
    "pytest",
    "ruff",
    "hatchling",
    "setuptools",
    "build",
    "pip",
    "uv",
    "faiss-gpu",
}


def target_environment(version="3.12.16"):
    return {
        **default_environment(),
        "os_name": "posix",
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "x86_64",
        "python_version": "3.12",
        "platform_release": "",
        "platform_version": "",
        "python_full_version": version,
        "implementation_name": "cpython",
        "implementation_version": version,
        "platform_python_implementation": "CPython",
        "extra": "",
    }


def _requirements(raw, env):
    records, logical = {}, ""
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        logical += " " + line.removesuffix("\\").strip()
        if line.endswith("\\"):
            continue
        parts = logical.strip().split("--hash=")
        logical = ""
        req = Requirement(parts[0].strip())
        if req.url or req.extras or len(req.specifier) != 1:
            raise ValueError("only exactly pinned plain registry requirements are supported")
        specifier = next(iter(req.specifier))
        if specifier.operator != "==" or "*" in specifier.version:
            raise ValueError("every runtime dependency must have an exact version pin")
        hashes = {part.strip() for part in parts[1:]}
        if not hashes or any(not re.fullmatch("sha256:[0-9a-f]{64}", h) for h in hashes):
            raise ValueError("every dependency needs reviewed SHA256 hashes; no directives/hooks")
        if req.marker is not None and not req.marker.evaluate(env):
            continue
        name = canonicalize_name(req.name)
        if name in records:
            raise ValueError("duplicate Linux dependency")
        records[name] = {"version": specifier.version, "hashes": hashes}
    if logical:
        raise ValueError("incomplete requirements continuation")
    return records


def _closure(lock, env):
    packages = {}
    for package in lock["package"]:
        packages.setdefault(canonicalize_name(package["name"]), []).append(package)
    root = packages["esci-search"][0]
    pending = root["dependencies"] + [
        edge for extra in ("ir", "serve") for edge in root["optional-dependencies"][extra]
    ]
    selected = {}
    while pending:
        edge = pending.pop()
        if edge.get("marker") and not Marker(edge["marker"]).evaluate(env):
            continue
        name = canonicalize_name(edge["name"])
        if name in DENIED or name.startswith(("nvidia-", "torch-")):
            raise ValueError(f"training/build/GPU dependency in CPU runtime: {name}")
        matches = [p for p in packages[name] if edge.get("version", p["version"]) == p["version"]]
        if len(matches) != 1:
            raise ValueError("ambiguous locked runtime dependency")
        package = matches[0]
        if package.get("source") != {"registry": "https://pypi.org/simple"}:
            raise ValueError("runtime wheels must come from the reviewed PyPI registry")
        extras = edge.get("extra", [])
        if isinstance(extras, str):
            extras = [extras]
        pending.extend(
            edge for extra in extras for edge in package.get("optional-dependencies", {})[extra]
        )
        if name not in selected:
            selected[name] = package
            pending.extend(package.get("dependencies", []))
    return selected


def audit_dependencies(lock, raw, *, python_version="3.12.16"):
    env = target_environment(python_version)
    selected, exported = _closure(lock, env), _requirements(raw, env)
    if set(selected) != set(exported):
        raise ValueError(
            "export is not the complete exact no-dev ir+serve Linux dependency closure"
        )
    platforms = [f"manylinux_2_{n}_x86_64" for n in range(36, 4, -1)] + [
        "manylinux2014_x86_64",
        "manylinux2010_x86_64",
        "manylinux1_x86_64",
        "linux_x86_64",
    ]
    supported = list(cpython_tags((3, 12), abis=["cp312"], platforms=platforms)) + list(
        compatible_tags((3, 12), interpreter="cp312", platforms=platforms)
    )
    rank = {tag: i for i, tag in reversed(list(enumerate(supported)))}
    out = []
    for name, package in sorted(selected.items()):
        req = exported[name]
        if req["version"] != package["version"]:
            raise ValueError("export version differs from uv.lock")
        artifacts = package.get("wheels", []) + ([package["sdist"]] if "sdist" in package else [])
        if not req["hashes"] <= {a["hash"] for a in artifacts}:
            raise ValueError("requirements contain hashes absent from uv.lock")
        candidates = []
        for wheel in package.get("wheels", []):
            url = urlparse(wheel["url"])
            if url.scheme != "https" or url.hostname != "files.pythonhosted.org":
                raise ValueError("unreviewed wheel origin")
            wheel_name, version, _, tags = parse_wheel_filename(unquote(Path(url.path).name))
            if wheel_name != name or version != Version(package["version"]):
                raise ValueError("wheel filename identity differs from locked package/version")
            matching = set(tags) & set(rank)
            if matching and wheel["hash"] in req["hashes"]:
                candidates.append((min(rank[t] for t in matching), wheel))
        if not candidates:
            raise ValueError(
                f"no compatible hashed Linux CPython3.12 wheel: {name}; sdists forbidden"
            )
        wheel = min(candidates, key=lambda x: x[0])[1]
        out.append({"name": name, "version": package["version"], "wheel": wheel})
    return {
        "target": env,
        "names": sorted(selected),
        "packages": out,
        "selected_wheel_bytes": sum(p["wheel"]["size"] for p in out),
        "selection": "uv export --frozen --offline --no-dev --extra ir --extra serve --no-emit-project",
        "downloads_performed": False,
        "installs_performed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lock_path, requirements = args.root / "uv.lock", args.root / "deploy/requirements-cpu.txt"
    raw = lock_path.read_bytes()
    report = audit_dependencies(tomllib.loads(raw.decode()), requirements.read_text())
    report.update(
        uv_lock_sha256=hashlib.sha256(raw).hexdigest(),
        requirements_sha256=hashlib.sha256(requirements.read_bytes()).hexdigest(),
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
