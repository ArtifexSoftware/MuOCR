"""Build the pure Python MuOCR wheel from two approved inference packs."""

import argparse
import ast
import base64
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
VERSION = "0.3.3"
# PyMuPDF pins its release pair separately.
RUNTIME = "muinfer>=0.1.0,<0.2.0"


def package_metadata():
    return (
        f"Metadata-Version: 2.1\nName: muocr\nVersion: {VERSION}\n"
        f"Requires-Python: >=3.10\nRequires-Dist: {RUNTIME}\n"
        "Summary: Image text detection and recognition with MuInfer\n\n"
    ).encode()


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    """Let pip resolve the runtime dependency without opening either model."""
    info = Path(metadata_directory) / f"muocr-{VERSION}.dist-info"
    info.mkdir(exist_ok=True)
    (info / "METADATA").write_bytes(package_metadata())
    return info.name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    # The PEP 517 build environment needs neither the runtime nor a model compiler.
    folder = Path(os.environ.get("MUOCR_PACK_DIR") or ROOT / "src/muocr")
    source = (ROOT / "src/muocr/__init__.py").read_bytes()
    pins = next(
        ast.literal_eval(node.value) for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "PACKS"
    )
    if set(pins) != {"ocr_det", "ocr_rec"}:
        raise ValueError("Expected the approved detector and recognizer")
    files = {"muocr/__init__.py": source}
    for role, expected in pins.items():
        data = (folder / (role + ".mupack")).read_bytes()
        if not data.startswith(b"MUPACK\x01\0") or sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected model pack for {role}")
        files[f"muocr/{role}.mupack"] = data

    info = f"muocr-{VERSION}.dist-info/"
    files[info + "LICENSE"] = (ROOT / "LICENSE").read_bytes()
    files[info + "METADATA"] = package_metadata()
    files[info + "WHEEL"] = (
        b"Wheel-Version: 1.0\nGenerator: MuOCR\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    )
    record = io.StringIO()
    rows = csv.writer(record, lineterminator="\n")
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode()
        rows.writerow([name, "sha256=" + digest, len(data)])
    rows.writerow([info + "RECORD", "", ""])
    files[info + "RECORD"] = record.getvalue().encode()
    name = f"muocr-{VERSION}-py3-none-any.whl"
    with ZipFile(Path(wheel_directory) / name, "x") as archive:
        for path, data in files.items():
            entry = ZipInfo(path)
            entry.create_system = 3
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED)
    return name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", type=Path, help="Optional directory with identical approved packs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.packs is not None:
        os.environ["MUOCR_PACK_DIR"] = str(args.packs.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    print(args.out / build_wheel(args.out))
