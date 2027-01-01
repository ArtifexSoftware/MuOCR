"""Build from this checkout without importing the installed reader."""
from email import message_from_bytes
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import build_wheel


class WheelTests(unittest.TestCase):
    def test_metadata_without_models(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, MUOCR_PACK_DIR=folder):
            info = Path(folder) / build_wheel.prepare_metadata_for_build_wheel(folder)
            metadata = (info / "METADATA").read_bytes()
            self.assertEqual(message_from_bytes(metadata).get_all("Requires-Dist"),
                             ["muinfer>=0.1.0,<0.2.0"])
            self.assertFalse(list(Path(folder).glob("*.whl")))

    def test_local_models(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ):
            os.environ.pop("MUOCR_PACK_DIR", None)
            info = Path(folder) / build_wheel.prepare_metadata_for_build_wheel(folder)
            name = build_wheel.build_wheel(folder, metadata_directory=str(info))
            with ZipFile(Path(folder) / name) as wheel:
                self.assertEqual(wheel.read(f"{info.name}/METADATA"), (info / "METADATA").read_bytes())
                packs = {n for n in wheel.namelist() if n.endswith(".mupack")}
                self.assertEqual(packs, {"muocr/ocr_det.mupack", "muocr/ocr_rec.mupack"})
                for name in packs:
                    self.assertEqual(wheel.read(name), (build_wheel.ROOT / "src" / name).read_bytes())

    def test_reject_wrong_weights(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, MUOCR_PACK_DIR=folder):
            root = Path(folder)
            for role in ("ocr_det", "ocr_rec"):
                with self.subTest(role=role):
                    for model in (build_wheel.ROOT / "src/muocr").glob("*.mupack"):
                        data = b"MUPACK\x01\0wrong" if model.stem == role else model.read_bytes()
                        (root / model.name).write_bytes(data)
                    with self.assertRaisesRegex(ValueError, f"Unexpected model pack for {role}"):
                        build_wheel.build_wheel(folder)
                    self.assertFalse(list(root.glob("*.whl")))
