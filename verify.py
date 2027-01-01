"""Build MuOCR and test its packaged models with a pinned or local MuInfer."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv


ROOT = Path(__file__).resolve().parent
RUNTIME_URL = "https://github.com/ArtifexSoftware/MuInfer.git"
# Reference build for verification. Installable versions live in build_wheel.py.
RUNTIME_REV = "7df82092558e34b96daf686100e2765b6a48fa4c"


def build_wheel(source, dest, env):
    subprocess.run(
        [sys.executable, "-I", "-m", "pip", "--isolated", "wheel",
         "--no-deps", "--no-index", "--no-cache-dir", "-w", dest, "."],
        cwd=source, env=env, check=True,
    )


def build_runtime(work, dest, env):
    checkout = work / "runtime"
    print(f"Building MuInfer from {RUNTIME_URL} at {RUNTIME_REV}", flush=True)
    subprocess.run(["git", "init", "--quiet", checkout], env=env, check=True)
    subprocess.run(
        ["git", "fetch", "--quiet", "--no-tags", "--depth=1", RUNTIME_URL, RUNTIME_REV],
        cwd=checkout, env=env, check=True,
    )
    subprocess.run(["git", "checkout", "--quiet", "--detach", RUNTIME_REV],
                   cwd=checkout, env=env, check=True)
    if sys.platform == "darwin" and platform.machine() == "arm64":
        # A universal2 Python can build only a single native Rust slice here.
        env = dict(env, MACOSX_DEPLOYMENT_TARGET="11.0", _PYTHON_HOST_PLATFORM="macosx-11.0-arm64")
    build_wheel(checkout, dest, env)


def verify(out, runtime_wheel, runtime_sha256):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    for key in ("MUOCR_PACK_DIR", "MUINFER_LIBRARY", "PYMUPDF_LAYOUT_CPU", "PYTHONPATH"):
        env.pop(key, None)
    with TemporaryDirectory() as folder:
        work = Path(folder)
        deps = work / "deps"
        deps.mkdir()
        if runtime_wheel:
            shutil.copyfile(runtime_wheel, deps / runtime_wheel.name)
        else:
            build_runtime(work, deps, env)
        runtime, = deps.glob("muinfer-*.whl")
        digest = sha256(runtime.read_bytes()).hexdigest()
        if runtime_sha256 is not None and digest != runtime_sha256.lower():
            raise ValueError("MuInfer wheel SHA-256 mismatch")
        print(f"Using {runtime.name} SHA-256 {digest}", flush=True)

        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_wheel.py"],
            cwd=ROOT, env=env, check=True,
        )
        build_wheel(ROOT, work, env)
        package, = work.glob("muocr-*.whl")
        venv.create(work / "env", with_pip=True)
        python = work / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*args):
            subprocess.run([python, "-I", "-B", *args], cwd=work, env=env, check=True)

        # Let pip resolve the wheel's declared dependency from only this directory.
        run("-m", "pip", "--isolated", "install", "--no-index", "--no-cache-dir",
            "--find-links", deps, package)
        run("-m", "pip", "--isolated", "check")
        for mode in ("auto", "portable"):
            env["PYMUPDF_LAYOUT_CPU"] = mode
            print(f"Testing installed MuOCR ({mode})", flush=True)
            run("-m", "unittest", "discover", "-s", ROOT / "tests", "-p", "test_reader.py", "-v")

        out.mkdir(parents=True, exist_ok=True)
        path = out / package.name
        shutil.copyfile(package, path)
        digest = sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".whl.sha256").write_text(f"{digest}  {path.name}\n", encoding="ascii")
        print(f"Verified {path}\nSHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist"))
    parser.add_argument("--runtime-wheel", type=Path, help="Use a local MuInfer wheel offline")
    parser.add_argument("--runtime-sha256", help="Expected SHA-256 for --runtime-wheel")
    args = parser.parse_args()
    if args.runtime_wheel and not args.runtime_wheel.match("muinfer-*.whl"):
        parser.error("--runtime-wheel must point to a muinfer-*.whl file")
    if args.runtime_sha256 is not None and not args.runtime_wheel:
        parser.error("--runtime-sha256 requires --runtime-wheel")
    verify(args.out, args.runtime_wheel, args.runtime_sha256)
