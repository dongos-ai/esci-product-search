"""Inspect wheel bytes without extraction/import/install: paths, RECORD, hooks and native files."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import stat
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def review_wheel(path, *, expected_sha256=None):
    path = Path(path)
    with path.open("rb") as stream:
        captured = stream.read(256 * 1024**2 + 1)
    if len(captured) > 256 * 1024**2:
        raise ValueError("compressed wheel exceeds256MiB bounded capture limit")
    checksum = hashlib.sha256(captured).hexdigest()
    if expected_sha256 is not None and checksum != expected_sha256:
        raise ValueError("wheel download SHA256 differs from approved lock")
    with zipfile.ZipFile(io.BytesIO(captured)) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("duplicate ZIP paths")
        if sum(info.file_size for info in infos) > 2 * 1024**3:
            raise ValueError("uncompressed wheel exceeds bounded review size")
        for info in infos:
            name = PurePosixPath(info.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or "\\" in info.filename
                or ":" in info.filename
                or "\x00" in info.orig_filename
                or stat.S_ISLNK(info.external_attr >> 16)
            ):
                raise ValueError("unsafe/link ZIP member; never extract or install")
        files = {info.filename: info for info in infos if not info.is_dir()}
        metadata = [n for n in files if n.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            raise ValueError("exactly one wheel distribution metadata record required")
        prefix = metadata[0].removesuffix("METADATA")
        record_name = prefix + "RECORD"
        if files[record_name].file_size > 8 * 1024**2:
            raise ValueError("oversized RECORD")
        rows = list(csv.reader(io.StringIO(archive.read(record_name).decode("utf-8"))))
        if len({r[0] for r in rows}) != len(rows) or {r[0] for r in rows} != set(files):
            raise ValueError("RECORD/file coverage mismatch")
        python_blobs, native_magic = {}, set()
        for name, encoded, size in rows:
            if not encoded:
                if name != record_name or size:
                    raise ValueError("unhashed installed member in RECORD")
                continue
            algorithm, expected = encoded.split("=", 1)
            if algorithm not in ("sha256", "sha384", "sha512"):
                raise ValueError("unsupported RECORD digest")
            digest = hashlib.new(algorithm)
            git = (
                hashlib.sha1(b"blob " + str(files[name].file_size).encode() + b"\0")
                if name.endswith(".py")
                else None
            )
            with archive.open(name) as stream:
                first = True
                while block := stream.read(1024**2):
                    if first and block.startswith(b"\x7fELF"):
                        native_magic.add(name)
                    first = False
                    digest.update(block)
                    if git is not None:
                        git.update(block)
            actual = base64.urlsafe_b64encode(digest.digest()).decode().rstrip("=")
            if actual != expected or str(files[name].file_size) != size:
                raise ValueError("wheel member differs from RECORD hash/size")
            if git is not None:
                python_blobs[name] = git.hexdigest()
        if files[metadata[0]].file_size > 1024**2:
            raise ValueError("oversized package metadata")
        package = BytesParser().parsebytes(archive.read(metadata[0]))
        hooks = sorted(
            n
            for n in files
            if n.endswith(".pth")
            or PurePosixPath(n).name in ("sitecustomize.py", "usercustomize.py")
        )
        native = sorted(
            n
            for n in files
            if n in native_magic
            or n.lower().endswith((".so", ".pyd", ".dll", ".dylib", ".a", ".lib", ".exe"))
        )
        entrypoint = prefix + "entry_points.txt"
        return {
            "path": str(path),
            "sha256": checksum,
            "captured_archive_bytes": len(captured),
            "name": package["Name"],
            "version": package["Version"],
            "requires_dist": package.get_all("Requires-Dist", []),
            "record_integrity": True,
            "n_files": len(files),
            "uncompressed_bytes": sum(i.file_size for i in infos),
            "automatic_startup_files": hooks,
            "hold": bool(hooks),
            "native_files": native,
            "wheel_scripts": sorted(n for n in files if ".data/scripts/" in n),
            "executable_members": sorted(
                i.filename for i in infos if (i.external_attr >> 16) & 0o111
            ),
            "entry_points": archive.read(entrypoint).decode("utf-8") if entrypoint in files else "",
            "python_git_blob_sha1": python_blobs,
            "code_imported": False,
            "code_executed": False,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--wheels", type=Path)
    parser.add_argument("--file", type=Path)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.file:
        results = [review_wheel(args.file, expected_sha256=args.expected_sha256)]
    elif args.manifest and args.wheels:
        manifest = json.loads(args.manifest.read_bytes())
        expected_names = {
            unquote(PurePosixPath(urlparse(p["wheel"]["url"]).path).name)
            for p in manifest["packages"]
        }
        if {p.name for p in args.wheels.iterdir()} != expected_names:
            raise ValueError("download directory must contain exactly the approved wheels")
        results = [
            review_wheel(
                args.wheels / unquote(PurePosixPath(urlparse(p["wheel"]["url"]).path).name),
                expected_sha256=p["wheel"]["hash"].removeprefix("sha256:"),
            )
            for p in manifest["packages"]
        ]
    else:
        parser.error("provide --file or both --manifest and --wheels")
    report = {
        "format": "esci-wheel-static-review-v1",
        "packages": results,
        "hold": any(r["hold"] for r in results),
        "installs_performed": False,
        "review_source_sha256": _sha(Path(__file__)),
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
