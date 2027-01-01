# MuOCR

MuOCR detects and recognizes text in RGB and BGR images. Installing its
wheel with pip also installs a compatible
[MuInfer](https://github.com/ArtifexSoftware/MuInfer) CPU library.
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
Reuse a reader across images. Hosts with their own compatible detector and
recognizer sessions can share them through `Reader.from_sessions`.

## Build

Use Python 3.10 or newer. The two inference packs live in `src/muocr/` and
are checked against SHA-256 pins before packaging. No other source checkout,
Rust compiler, ONNX export or training data is needed.

```sh
python -m pip wheel --no-deps . -w dist
python -m pip install --no-index --find-links dist --find-links /path/to/runtime-wheels muocr
python -m unittest discover -s tests
```

For a build without pip, use `python build_wheel.py --out dist`. The optional
`--packs` or `MUOCR_PACK_DIR` override accepts only the same pinned bytes.

## MuInfer compatibility

Standalone MuOCR accepts MuInfer 0.1.x (`>=0.1.0,<0.2.0`). A compatible
patch must preserve the session and OCR interfaces and run both bundled
models. Full PyMuPDF releases pin a specific version of each package.

Verify a new MuInfer wheel with `--runtime-wheel` before updating
`RUNTIME_REV` in `verify.py`. Review the model and interface requirements
before changing the supported range in `build_wheel.py`.

## Verify the installed wheel

With Python 3.11 or newer, `venv`, `ensurepip`, Git, Rust and a native linker,
run the following command from this checkout.

```sh
python verify.py
```

This fetches the public MuInfer commit pinned in `verify.py` and builds
its wheel in a temporary directory. No other checkout, package index or
previous workflow run is needed. To work offline without Git or Rust,
provide a trusted MuInfer wheel for this platform. The checksum is optional.

```sh
python verify.py --runtime-wheel PATH_TO_WHEEL --runtime-sha256 EXPECTED_SHA256
```

The check builds MuOCR from the two tracked packs and installs it into a
fresh virtual environment. Pip resolves the matching MuInfer from the
local wheel alone. Reader tests in automatic and portable modes include
detecting and reading `12345` from a fixed bitmap. Only the verified MuOCR
wheel and its SHA-256 file go to `dist/` or `--out DIR`.

In GitHub Actions, choose **Verify MuOCR** and **Run workflow** to run
`python verify.py` on one Linux or Windows x64/ARM64 runner or macOS ARM64.
The workflow runs only on request. Saving the wheel and checksum as a
one-day artifact is optional. The workflow does not publish packages.

## License

See the [GNU Affero General Public License v3](LICENSE) included in the wheel.
