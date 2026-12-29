# MuOCR

MuOCR detects and recognizes text in RGB and BGR images. Installing its
wheel with pip also installs the matching
[MuRuntime](https://github.com/ArtifexSoftware/MuRuntime) CPU library.
The reader works without PyMuPDF, NumPy, ONNX Runtime or OpenCV.

The wheel includes the detector (`ocr_det.mupack`) and the recognizer
(`ocr_rec.mupack`), including its character dictionary. Both packs contain
trained inference weights.

```python
from muocr import Reader

reader = Reader(threads=1)
pixels = bytes([255]) * 96 * 80 * 3
for line in reader.lines(pixels, 96, 80, format="RGB"):
    print(line.box, line.text, line.rec_score)
```

Input can be a packed byte buffer with explicit width, height and optional
row stride, or a three-dimensional uint8 buffer. Coordinates are in pixels.
Reuse a reader across images. PyMuPDF's Layout adapter borrows existing
Rust sessions with `Reader.from_sessions` to keep a single copy of each
model in a worker.

## Build

Use Python 3.10 or newer. The two inference packs live in `src/muocr/` and
are checked against SHA-256 pins before packaging. No other source checkout,
Rust compiler, ONNX export or training data is needed.

```sh
python -m pip wheel --no-deps . -w dist
python -m pip install --no-index --find-links dist --find-links /path/to/runtime-wheels muocr
python -m unittest discover -s tests
```

The platform-independent wheel depends on the matching MuRuntime wheel.
For an offline build, use `python build_wheel.py --out dist`. The optional
`--packs` or `MUOCR_PACK_DIR` override accepts only the same pinned bytes.

## License

See the [GNU Affero General Public License v3](LICENSE) included in the wheel.
