#!/usr/bin/env python3
"""Build from prepared inputs in a fresh workspace with networking disabled."""
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from common import (ROOT, NATIVE, TARGET, bazel_command, digest, environment,
                    read_json, require_platform, run, overlay_adapter)


def main():
    require_platform()
    prepared = ROOT / "prepared"
    if not (prepared / "bundle.tar").is_file():
        raise SystemExit("Run tools/prepare.py --work-dir <dedicated-directory> first.")
    if digest(prepared / "bazel") != read_json("pins.json")["bazel_sha256"]:
        raise SystemExit("Prepared Bazel checksum mismatch; run tools/prepare.py again.")
    if not shutil.which("bwrap"):
        raise SystemExit("Install bubblewrap for the network-isolated build probe.")
    with tempfile.TemporaryDirectory(prefix="xla-work-", dir=ROOT) as temporary:
        work = Path(temporary)
        # This is a locally produced bundle, not an untrusted source download.
        # Vendor mode includes symlinks that data-filter extraction disallows.
        with tarfile.open(prepared / "bundle.tar") as tar:
            tar.extractall(work, filter="fully_trusted")
        manifest = json.loads((work / "manifest.json").read_text())
        expected = {"pins": read_json("pins.json"),
                    "flags": read_json("build-flags.json"),
                    "build_file_sha256": digest(NATIVE / "BUILD.bazel")}
        if manifest != expected:
            raise SystemExit("Prepared configuration is stale; run tools/prepare.py again.")
        source = work / "xla"
        overlay_adapter(source)
        command = [*bazel_command(prepared / "bazel", work, "build"),
                   "--repository_disable_download", TARGET]
        # An optional action cache accelerates retries. Sources and repository
        # metadata still come exclusively from the declared bundle.
        cache = os.environ.get("OPENXLA_BAZEL_CACHE")
        if cache:
            cache = Path(cache).expanduser().resolve()
            if cache.is_relative_to("/tmp"):
                raise SystemExit("OPENXLA_BAZEL_CACHE must be outside the private /tmp.")
            cache.mkdir(parents=True, exist_ok=True)
            command.insert(-1, "--disk_cache=" + str(cache))
        # Batch mode prevents reuse of a Bazel server outside the network
        # namespace. Standalone spawn strategy avoids nested Linux sandboxes;
        # Dune stages files and this namespace blocks network for all subprocesses.
        run(["bwrap", "--die-with-parent", "--unshare-net", "--bind", "/", "/",
             "--dev-bind", "/dev", "/dev", "--tmpfs", "/tmp",
             *command], cwd=source, env=environment(work))
        output = source / "bazel-bin/ocaml_openxla/libopenxla.so"
        shutil.copy2(output, NATIVE / "libopenxla.so")
        (NATIVE / "build-report.json").write_text(json.dumps({
            **manifest, "network": "disabled by bubblewrap", "fresh_bazel_state": True,
            "library_sha256": digest(NATIVE / "libopenxla.so"),
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
