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
    def test_local_models(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ):
            os.environ.pop("MUOCR_PACK_DIR", None)
            with ZipFile(Path(folder) / build_wheel.build_wheel(folder)) as wheel:
                metadata, = (n for n in wheel.namelist() if n.endswith(".dist-info/METADATA"))
                self.assertEqual(message_from_bytes(wheel.read(metadata)).get_all("Requires-Dist"),
                                 ["muinfer==0.1.0"])
                packs = {n for n in wheel.namelist() if n.endswith(".mupack")}
                self.assertEqual(packs, {"muocr/ocr_det.mupack", "muocr/ocr_rec.mupack"})
                for name in packs:
                    self.assertEqual(wheel.read(name), (build_wheel.ROOT / "src" / name).read_bytes())

    def test_reject_wrong_weights(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, MUOCR_PACK_DIR=folder):
            for role in ("ocr_det", "ocr_rec"):
                (Path(folder) / (role + ".mupack")).write_bytes(b"MUPACK\x01\0wrong")
            with self.assertRaisesRegex(ValueError, "Unexpected model pack"):
                build_wheel.build_wheel(folder)
            self.assertFalse(list(Path(folder).glob("*.whl")))
