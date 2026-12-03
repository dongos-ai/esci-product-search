"""Small offline deployment contract tests; no Docker, dependency installation or models."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import io
import shlex
import types
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def helper(name):
    path = ROOT / "deploy" / (name + ".py")
    assert path.exists(), f"deployment helper {name} has not been implemented"
    spec = importlib.util.spec_from_file_location("esci_deploy_" + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lock_fixture():
    return {
        "package": [
            {
                "name": "esci-search",
                "version": "0.1.0",
                "dependencies": [{"name": "numpy"}],
                "optional-dependencies": {"ir": [], "serve": [], "ml": [{"name": "torch"}]},
            },
            {
                "name": "numpy",
                "version": "2.5.4",
                "source": {"registry": "https://pypi.org/simple"},
                "wheels": [
                    {
                        "url": "https://files.pythonhosted.org/packages/numpy-2.5.4-py3-none-any.whl",
                        "hash": "sha256:" + "1" * 64,
                        "size": 12,
                    }
                ],
            },
        ]
    }


def test_lock_audit_selects_only_complete_ir_serve_closure_and_linux_hashed_wheels():
    m = helper("audit_lock")
    result = m.audit_dependencies(lock_fixture(), "numpy==2.5.4 --hash=sha256:" + "1" * 64)
    assert result["names"] == ["numpy"]
    assert result["packages"][0]["wheel"]["hash"] == "sha256:" + "1" * 64
    assert result["selected_wheel_bytes"] == 12
    assert result["target"]["sys_platform"] == "linux"


@pytest.mark.parametrize(
    "change", ("unhashed", "unpin", "wronghash", "sdist", "missing", "ml", "wheelname")
)
def test_lock_audit_refuses_unreviewed_or_incomplete_dependency_recipe(change):
    m = helper("audit_lock")
    lock = lock_fixture()
    requirements = "numpy==2.5.4 --hash=sha256:" + "1" * 64
    if change == "unhashed":
        requirements = "numpy==2.5.4"
    elif change == "unpin":
        requirements = "numpy>=2 --hash=sha256:" + "1" * 64
    elif change == "wronghash":
        requirements = "numpy==2.5.4 --hash=sha256:" + "2" * 64
    elif change == "sdist":
        lock["package"][1]["sdist"] = lock["package"][1].pop("wheels")[0]
    elif change == "missing":
        requirements = ""
    elif change == "ml":
        lock["package"][0]["optional-dependencies"]["ir"] = [{"name": "torch"}]
        lock["package"].append(
            {"name": "torch", "version": "2", "source": {"registry": "https://pypi.org/simple"}}
        )
    elif change == "wheelname":
        lock["package"][1]["wheels"][0]["url"] = (
            "https://files.pythonhosted.org/packages/wrong-2.5.4-py3-none-any.whl"
        )
    with pytest.raises(ValueError):
        m.audit_dependencies(lock, requirements)


@pytest.mark.parametrize(
    "cpu_max,affinity",
    [
        ("max 100000", [0, 1]),
        ("100000 100000", [0, 1]),
        ("200000 100000", [0]),
        ("200000 100000", [0, 1, 2]),
        ("x 100000", [0, 1]),
    ],
)
def test_resource_guard_rejects_absent_quota_or_wrong_logical_cpu_scope(cpu_max, affinity):
    m = helper("runtime")
    with pytest.raises(ValueError):
        m.validate_cpu(cpu_max, affinity)


def test_resource_guard_accepts_two_cpu_quota_with_exact_affinity_and_readonly_bundle():
    m = helper("runtime")
    assert m.validate_cpu("200000 100000", [4, 5])["quota_cpus"] == 2
    mountinfo = "10 1 0:1 / / rw - overlay overlay rw\n11 10 8:1 /asset /bundle ro,relatime - ext4 /dev/sda rw\n"
    assert m.readonly_mount("/bundle/model", mountinfo)
    assert not m.readonly_mount("/elsewhere", mountinfo)
    assert not m.readonly_mount("/bundle", mountinfo.replace("/bundle ro,", "/bundle rw,"))
    overmount = mountinfo + "12 10 8:2 /other /bundle rw,relatime - ext4 /dev/sdb rw\n"
    assert not m.readonly_mount("/bundle", overmount)


def test_offline_numeric_environment_cannot_be_silently_overridden():
    m = helper("runtime")
    env = dict(m.REQUIRED_ENV)
    m.validate_env(env)
    for key, wrong in (
        ("OMP_NUM_THREADS", "8"),
        ("RAYON_NUM_THREADS", "8"),
        ("HF_HUB_OFFLINE", "0"),
        ("TOKENIZERS_PARALLELISM", "true"),
        ("OTEL_PYTHON_TRACER_PROVIDER", "unexpected_exporting_provider"),
    ):
        with pytest.raises(ValueError, match=key):
            m.validate_env({**env, key: wrong})


def test_docker_environment_matches_every_runtime_requirement():
    m = helper("runtime")
    logical = (ROOT / "Dockerfile").read_text().replace("\\\n", " ")
    environment = {}
    for line in logical.splitlines():
        if line.startswith("ENV "):
            environment.update(token.split("=", 1) for token in shlex.split(line[4:]))
    m.validate_env(environment)


def test_preflight_distinguishes_configured_network_from_observed_isolation(tmp_path, monkeypatch):
    m = helper("runtime")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    identity = "a" * 24
    (bundle / "manifest.json").write_text('{"bundle_id":"' + identity + '"}')
    quota, mounts = tmp_path / "quota", tmp_path / "mounts"
    quota.write_text("200000 100000")
    mounts.write_text("11 10 8:1 /asset " + str(bundle) + " ro - ext4 /dev/sda rw\n")
    redirected = {"/sys/fs/cgroup/cpu.max": quota, "/proc/self/mountinfo": mounts}
    monkeypatch.setattr(m, "Path", lambda name: redirected.get(str(name), Path(name)))
    monkeypatch.setattr(
        m,
        "os",
        types.SimpleNamespace(
            name="posix",
            sched_getaffinity=lambda pid: {4, 5},
            environ={**m.REQUIRED_ENV, "ESCI_BUNDLE": str(bundle), "ESCI_EXPECTED_BUNDLE_ID": identity},
        ),
    )
    monkeypatch.setattr(m.importlib.util, "find_spec", lambda name: None)
    _, evidence = m.preflight()
    assert evidence["configured_network_scope"] == "internal Docker network"
    assert evidence["network_isolation_verified"] is False
    assert "network_scope" not in evidence


def archive_fixture(path, *, unsafe=False, hook=False, corrupt=False):
    files = {
        "example/__init__.py": b"VALUE = 1\n",
        "example-1.0.dist-info/METADATA": b"Metadata-Version: 2.1\nName: example\nVersion: 1.0\n",
        "example-1.0.dist-info/WHEEL": b"Wheel-Version: 1.0\nTag: py3-none-any\n",
    }
    if unsafe:
        files["../escape.py"] = b"pass\n"
    if hook:
        files["unexpected.pth"] = b"import something\n"
    files["example/libexample.so.2"] = b"\x7fELFexample-native-bytes"
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        writer.writerow([name, "sha256=" + digest, len(data)])
    writer.writerow(["example-1.0.dist-info/RECORD", "", ""])
    if corrupt:
        files["example/__init__.py"] = b"changed\n"
    files["example-1.0.dist-info/RECORD"] = record.getvalue().encode()
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)


def test_wheel_archive_review_checks_records_and_holds_automatic_startup_hooks(tmp_path):
    m = helper("wheel_review")
    path = tmp_path / "example-1.0-py3-none-any.whl"
    archive_fixture(path)
    result = m.review_wheel(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert result["record_integrity"] and result["name"] == "example"
    assert not result["hold"] and result["native_files"] == ["example/libexample.so.2"]
    archive_fixture(path, hook=True)
    result = m.review_wheel(path)
    assert result["hold"] and result["automatic_startup_files"] == ["unexpected.pth"]


@pytest.mark.parametrize("change", ("unsafe", "corrupt", "wronghash"))
def test_wheel_archive_review_refuses_path_escape_corrupt_records_or_wrong_download_hash(
    tmp_path, change
):
    m = helper("wheel_review")
    path = tmp_path / "example-1.0-py3-none-any.whl"
    archive_fixture(path, unsafe=change == "unsafe", corrupt=change == "corrupt")
    with pytest.raises(ValueError):
        m.review_wheel(path, expected_sha256="0" * 64 if change == "wronghash" else None)


def test_archive_review_parses_same_approved_bytes_if_file_changes_before_zip_open(
    tmp_path, monkeypatch
):
    m = helper("wheel_review")
    path = tmp_path / "example-1.0-py3-none-any.whl"
    replacement = tmp_path / "replacement.whl"
    archive_fixture(path)
    approved = hashlib.sha256(path.read_bytes()).hexdigest()
    archive_fixture(replacement, hook=True)
    changed_bytes = replacement.read_bytes()
    original = m.zipfile.ZipFile

    def replace_before_open(source, *args, **kwargs):
        path.write_bytes(changed_bytes)
        return original(source, *args, **kwargs)

    monkeypatch.setattr(m.zipfile, "ZipFile", replace_before_open)
    result = m.review_wheel(path, expected_sha256=approved)
    assert result["sha256"] == approved
    assert not result["automatic_startup_files"]
