"""MuOCR for decoded RGB or BGR images. Only the Python standard library is needed."""

import ctypes as ct
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import struct
import weakref

from muruntime import library

__all__ = ["Line", "Reader"]

# Bind each complete reviewed pack, including its dictionary, source identity,
# contract, and weights. The builder checks these pins before packaging.
PACKS = {
    "ocr_det": "61b24b509d085240f14e62fc10dc7b7a91e3b80828bf282eb1ae1a459d17e367",
    "ocr_rec": "df386904e4a9689489f59d1be1a494ffb8fb9c9a4e0e930cab47904932acc04a",
}


@dataclass(frozen=True)
class Line:
    box: tuple
    text: str
    det_score: float
    rec_score: float


class Image(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p),
        ("bytes", ct.c_size_t),
        ("width", ct.c_size_t),
        ("height", ct.c_size_t),
        ("stride", ct.c_size_t),
        ("format", ct.c_uint32),
    ]


class _Line(ct.Structure):
    _fields_ = [
        ("xy", ct.c_int32 * 8),
        ("text", ct.c_void_p),
        ("length", ct.c_size_t),
        ("det_score", ct.c_double),
        ("rec_score", ct.c_double),
    ]

    def copy(self):
        corners = tuple(zip(self.xy[::2], self.xy[1::2]))
        text = ct.string_at(self.text, self.length).decode() if self.length else ""
        return Line(corners, text, self.det_score, self.rec_score)


def _check(status):
    if status == -5:
        raise ValueError("Invalid image geometry or buffer length")
    if status:
        raise RuntimeError(f"MuOCR failed with MuRuntime status {status}")


def _bind(lib):
    p, s = ct.c_void_p, ct.c_size_t
    lib.muocr_v1_create.argtypes = [p, p, ct.c_char_p, s, ct.POINTER(p)]
    lib.muocr_v1_run.argtypes = [p, ct.POINTER(Image), ct.POINTER(p)]
    lib.muocr_v1_lines.argtypes = [p, ct.POINTER(ct.POINTER(_Line)), ct.POINTER(s)]
    lib.muocr_v1_result_destroy.argtypes = [p]
    lib.muocr_v1_destroy.argtypes = [p]


def model_path(role):
    """Location of a verified model supplied by this distribution."""
    if role not in PACKS:
        raise ValueError(f"Unknown OCR role {role}")
    return Path(__file__).resolve().with_name(role + ".mupack")


def _pack(root, role):
    raw = (root / (role + ".mupack")).read_bytes()
    if not raw.startswith(b"MUPACK\x01\0"):
        raise ValueError(f"Expected a MuPack v1 file for {role}")
    if sha256(raw).hexdigest() != PACKS[role]:
        raise ValueError(f"Unexpected {role} model pack SHA-256")
    # The complete pack is pinned above. Keep weights naturally aligned even
    # when the variable-length JSON header ends on an odd address.
    offset = 44 + struct.unpack_from("<I", raw, 8)[0]
    contract = json.loads(raw[44:offset])["contract"]
    abi = sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    weights = (ct.c_float * (contract["bytes"] // 4)).from_buffer_copy(raw, offset)
    return weights, abi, contract["models"][0]["metadata"]


class _Session:
    def __init__(self, lib, root, role, threads):
        self.weights, abi, self.metadata = _pack(root, role)
        self.ctx = ct.c_void_p()
        _check(
            lib.mr_v1_session_create(
                None,
                5 if role == "ocr_det" else 6,
                abi.encode(),
                self.weights,
                ct.sizeof(self.weights),
                threads,
                0,
                ct.byref(self.ctx),
            )
        )
        weakref.finalize(
            self, _release, lib.mr_v1_session_destroy, self.ctx, self.weights
        )


def _release(destroy, handle, keep_alive):
    _check(destroy(handle))


class Reader:
    """A reusable, thread-safe 0.2.4 detector and recognizer pair."""

    def __init__(self, threads=1, *, directory=None):
        if type(threads) is not int or not 1 <= threads <= 1024:
            raise ValueError("Expected 1..1024 threads")
        root = (
            Path(directory).resolve()
            if directory is not None
            else Path(__file__).resolve().parent
        )
        lib = library()
        _bind(lib)
        det = _Session(lib, root, "ocr_det", threads)
        rec = _Session(lib, root, "ocr_rec", threads)
        self._attach(lib, det, rec, rec.metadata["character"])

    @classmethod
    def from_sessions(cls, detector, recognizer):
        """Use the host’s validated pair without reloading either model."""
        det, rec = detector.rust, recognizer.rust
        if (
            det is None
            or rec is None
            or det.lib is not rec.lib
            or (det.plan, rec.plan) != (5, 6)
        ):
            raise ValueError("Expected a matching Rust OCR pair")
        if (det.pack.sha256, rec.pack.sha256) != (PACKS["ocr_det"], PACKS["ocr_rec"]):
            raise ValueError("Unexpected OCR model pair")
        # Keep the precise library that owns the borrowed handles.
        lib = det.lib
        _bind(lib)
        reader = cls.__new__(cls)
        reader._attach(
            lib, det, rec, recognizer.get_modelmeta().custom_metadata_map["character"]
        )
        return reader

    def _attach(self, lib, det, rec, characters):
        dictionary = characters.encode()
        self._lib = lib
        self._handle = ct.c_void_p()
        _check(
            lib.muocr_v1_create(
                det.ctx, rec.ctx, dictionary, len(dictionary), ct.byref(self._handle)
            )
        )
        weakref.finalize(self, _release, lib.muocr_v1_destroy, self._handle, (det, rec))

    def full_ocr(self, rgb):
        """Return the PyMuPDF4LLM callback's nonblank RGB lines."""
        return [
            ([list(point) for point in line.box], line.text, line.rec_score)
            for line in self.lines(rgb, format="RGB")
            if line.text.strip()
        ]

    def lines(self, pixels, width=None, height=None, *, stride=None, format="BGR"):
        """Read a uint8 HxWx3 buffer or packed bytes with explicit width and height."""
        view = memoryview(pixels)
        if view.format != "B" or format not in ("RGB", "BGR"):
            raise ValueError("Expected unsigned 8-bit RGB or BGR pixels")
        if view.ndim == 3 and view.shape[2] == 3:
            if (width, height, stride) != (None, None, None):
                raise ValueError("Image shape already specified by buffer")
            height, width = view.shape[:2]
        elif view.ndim != 1:
            raise ValueError("Expected HxWx3 or a flat pixel buffer")
        if any(type(i) is not int or not 1 <= i <= 2**31 - 1 for i in (width, height)):
            raise ValueError("Invalid image width or height")
        if stride is None:
            stride = 3 * width
        if type(stride) is not int or stride < 3 * width or stride > 2**63 - 1:
            raise ValueError("Invalid row stride")
        # Normalize sliced/negative-stride array views, preserving channel order.
        if not view.c_contiguous or view.readonly:
            buf = pixels if isinstance(pixels, bytes) else view.tobytes()
            address = ct.cast(ct.c_char_p(buf), ct.c_void_p).value
        else:
            if view.nbytes == 0:
                raise ValueError("Empty image")
            buf = ct.c_ubyte.from_buffer(view)
            address = ct.addressof(buf)
        image = Image(address, view.nbytes, width, height, stride, format == "RGB")
        result = ct.c_void_p()
        _check(self._lib.muocr_v1_run(self._handle, ct.byref(image), ct.byref(result)))
        try:
            rows, count = ct.POINTER(_Line)(), ct.c_size_t()
            _check(self._lib.muocr_v1_lines(result, ct.byref(rows), ct.byref(count)))
            return [rows[i].copy() for i in range(count.value)]
        finally:
            _check(self._lib.muocr_v1_result_destroy(result))
