"""Build MuOCR and test its packaged models with a pinned or local MuRuntime."""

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
RUNTIME_URL = "https://github.com/ArtifexSoftware/MuRuntime.git"
RUNTIME_REV = "009737afc5cc36509fec90f28309ebf17e22fa7b"


def build_runtime(work, dest):
    if sys.platform == "darwin" and platform.machine() == "arm64":
        # A universal2 Python can build only a single native Rust slice here.
        os.environ["MACOSX_DEPLOYMENT_TARGET"] = "11.0"
        os.environ["_PYTHON_HOST_PLATFORM"] = "macosx-11.0-arm64"
    checkout = work / "runtime"
    print(f"Building MuRuntime from {RUNTIME_URL} at {RUNTIME_REV}", flush=True)
    subprocess.run(["git", "init", "--quiet", checkout], check=True)
    subprocess.run(
        ["git", "fetch", "--quiet", "--no-tags", "--depth=1", RUNTIME_URL, RUNTIME_REV],
        cwd=checkout, check=True,
    )
    subprocess.run(["git", "checkout", "--quiet", "--detach", RUNTIME_REV],
                   cwd=checkout, check=True)
    subprocess.run([sys.executable, "-E", "-s", "-m", "native.wheel", dest],
                   cwd=checkout, check=True)


def verify(out, runtime_wheel, runtime_sha256):
    for key in ("MUOCR_PACK_DIR", "MURUNTIME_LIBRARY", "PYMUPDF_LAYOUT_CPU", "PYTHONPATH"):
        os.environ.pop(key, None)
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    with TemporaryDirectory() as folder:
        work = Path(folder)
        deps = work / "deps"
        deps.mkdir()
        if runtime_wheel:
            shutil.copyfile(runtime_wheel, deps / runtime_wheel.name)
        else:
            build_runtime(work, deps)
        runtime, = deps.glob("muruntime-*.whl")
        digest = sha256(runtime.read_bytes()).hexdigest()
        if runtime_sha256 is not None and digest != runtime_sha256.lower():
            raise ValueError("MuRuntime wheel SHA-256 mismatch")
        print(f"Using {runtime.name} SHA-256 {digest}", flush=True)

        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_wheel.py"],
            cwd=ROOT, check=True,
        )
        subprocess.run([sys.executable, ROOT / "build_wheel.py", "--out", work], check=True)
        package, = work.glob("muocr-*.whl")
        venv.create(work / "env", with_pip=True)
        python = work / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*args):
            subprocess.run([python, "-I", "-B", *args], cwd=work, check=True)

        # Let pip resolve the wheel's declared dependency from only this directory.
        run("-m", "pip", "--isolated", "install", "--no-index", "--no-cache-dir",
            "--find-links", deps, package)
        run("-m", "pip", "--isolated", "check")
        for mode in ("auto", "portable"):
            os.environ["PYMUPDF_LAYOUT_CPU"] = mode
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
    parser.add_argument("--runtime-wheel", type=Path, help="Use a local MuRuntime wheel offline")
    parser.add_argument("--runtime-sha256", help="Expected SHA-256 for --runtime-wheel")
    args = parser.parse_args()
    if args.runtime_wheel and not args.runtime_wheel.match("muruntime-*.whl"):
        parser.error("--runtime-wheel must point to a muruntime-*.whl file")
    if args.runtime_sha256 is not None and not args.runtime_wheel:
        parser.error("--runtime-sha256 requires --runtime-wheel")
    verify(args.out, args.runtime_wheel, args.runtime_sha256)
