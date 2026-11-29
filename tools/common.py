"""Shared configuration for the isolated Linux x86-64 build experiment."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

# Do not resolve symlinks: Dune's symlink sandbox must remain the working root.
ROOT = Path(__file__).absolute().parent.parent
NATIVE = ROOT / "native"
TARGET = "//ocaml_openxla:libopenxla.so"


def read_json(name):
    return json.loads((NATIVE / name).read_text())


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def require_platform():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("This experiment currently requires Linux x86-64.")


def environment(work):
    # Keep both phases independent of user Bazel, Python and compiler settings.
    for name in ("home", "tmp"):
        (work / name).mkdir(parents=True, exist_ok=True)
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(work / "home"),
        "TMPDIR": str(work / "tmp"),
        "USER": str(os.getuid()),
        "LANG": "C.UTF-8",
    }


def bazel_command(bazel, work, command):
    return [str(bazel), "--batch", "--nosystem_rc", "--nohome_rc",
            "--output_user_root=" + str(work / "bazel-state"), command,
            "--vendor_dir=" + str(work / "vendor"),
            *read_json("build-flags.json")]


def run(command, **kwargs):
    print("Running:", " ".join(map(str, command)), flush=True)
    subprocess.run(command, check=True, **kwargs)


def overlay_adapter(source):
    import shutil
    destination = source / "ocaml_openxla"
    destination.mkdir(exist_ok=True)
    for name in ("BUILD.bazel", "openxla.cc", "openxla.h"):
        shutil.copy2(NATIVE / name, destination / name)
