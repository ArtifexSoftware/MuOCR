"""Run against an installed wheel, including outside a PyMuPDF environment."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import muocr
import muruntime


def digit_image():
    # Fixed bitmap and margins keep the detector input independent of system fonts.
    scale, margin = 4, 60
    rows = [
        "  #    ###   ####     #   #####",
        " ##   #   #      #   ##   #    ",
        "  #       #     #   # #   #### ",
        "  #      #     ##  #  #       #",
        "  #     #        # #####      #",
        "  #    #    #    #    #   #   #",
        " ###  #####  ####     #    ### ",
    ]
    width = (len(rows[0]) + 2 * margin) * scale
    lines = [bytes([255]) * width * 3] * (margin * scale)
    for row in rows:
        line = " " * margin + row + " " * margin
        lines += [b"".join(bytes([0 if ch == "#" else 255]) * (3 * scale) for ch in line)] * scale
    return b"".join(lines + lines[:margin * scale]), width, len(lines) + margin * scale


class ReaderTests(unittest.TestCase):
    def test_recognize_digits(self):
        image, width, height = digit_image()
        lines = muocr.Reader(threads=1).lines(image, width, height, format="RGB")
        self.assertEqual(len(lines), 1)
        line = lines[0]
        self.assertEqual(line.text, "12345")
        self.assertGreater(line.det_score, 0.75)
        self.assertGreater(line.rec_score, 0.95)
        expected = ((235, 233), (370, 233), (370, 275), (235, 275))
        for point, target in zip(line.box, expected, strict=True):
            for coord, ref in zip(point, target, strict=True):
                self.assertAlmostEqual(coord, ref, delta=2)

    def test_buffer_and_stride(self):
        reader = muocr.Reader()
        self.assertIs(reader._lib, muruntime.library())
        image = bytes([255]) * 80 * 100 * 3
        with ThreadPoolExecutor(2) as pool:
            for result in pool.map(
                lambda fmt: reader.lines(image, 96, 80, stride=300, format=fmt),
                ["BGR", "RGB"],
            ):
                self.assertEqual(result, [])

    def test_invalid_input(self):
        for threads in (0, -1, 1025):
            with self.assertRaises(ValueError):
                muocr.Reader(threads=threads)
        reader = muocr.Reader()
        for data, options in ((b"x", {}), (bytes(6), {"stride": 5}),
                              (bytes(6), {"format": "GRAY"})):
            with self.assertRaises(ValueError):
                reader.lines(data, 2, 1, **options)

    def test_rejects_renamed_legacy_pack(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = muocr.model_path("ocr_det")
            self.assertEqual(path.suffix, ".mupack")
            (root / path.name).write_bytes(b"VGPACK" + path.read_bytes()[6:])
            with self.assertRaisesRegex(ValueError, "MuPack"):
                muocr._pack(root, "ocr_det")

    def test_digest_checked_before_use(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role in muocr.PACKS:
                path = muocr.model_path(role)
                data = bytearray(path.read_bytes())
                data[-1] ^= 1
                (root / path.name).write_bytes(data)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    muocr._pack(root, role)
