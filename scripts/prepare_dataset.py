#!/usr/bin/env python3
"""Prepare and validate 24-bit uncompressed BMP images for the PDC pipeline.

Requirements enforced by common::ImageHandler and mpi_main.cpp:
  - Signature: 'BM'
  - Header size / pixel offset: 54 bytes
  - Bits per pixel: 24 (uncompressed RGB/BGR)
  - Positive height (bottom-up row order)
  - Width divisible by 4 (so rowBytes == width * 3 with zero stride padding)
"""

import argparse
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

SUPPORTED_EXTS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic"}


def is_canonical_bmp(path: Path) -> tuple[bool, str]:
    try:
        with open(path, "rb") as f:
            hdr = f.read(54)
        if len(hdr) < 54 or hdr[:2] != b"BM":
            return False, "not a BMP file"
        offset = struct.unpack("<I", hdr[10:14])[0]
        width, height = struct.unpack("<ii", hdr[18:26])
        bpp = struct.unpack("<H", hdr[28:30])[0]
        compression = struct.unpack("<I", hdr[30:34])[0]
        if offset != 54:
            return False, f"pixel offset is {offset} (expected 54)"
        if bpp != 24:
            return False, f"bpp is {bpp} (expected 24)"
        if compression != 0:
            return False, f"compression is {compression} (expected 0)"
        if height <= 0:
            return False, f"height is {height} (expected positive bottom-up)"
        if width <= 0 or width % 4 != 0:
            return False, f"width {width} is not divisible by 4"
        expected_size = 54 + width * height * 3
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            return False, f"size {actual_size} != expected {expected_size}"
        return True, f"{width}x{height}"
    except OSError as exc:
        return False, str(exc)


def normalize_bmp_bytes(raw_bmp: bytes) -> tuple[bytes, int, int]:
    """Convert any uncompressed 24/32-bit BMP (top-down or bottom-up) to canonical 24-bit BMP."""
    if len(raw_bmp) < 54 or raw_bmp[:2] != b"BM":
        raise ValueError("Invalid BMP signature")

    offset = struct.unpack("<I", raw_bmp[10:14])[0]
    width, signed_height = struct.unpack("<ii", raw_bmp[18:26])
    bpp = struct.unpack("<H", raw_bmp[28:30])[0]
    compression = struct.unpack("<I", raw_bmp[30:34])[0]

    if compression != 0 or bpp not in (24, 32):
        raise ValueError(f"Unsupported BMP format: bpp={bpp}, compression={compression}")

    top_down = signed_height < 0
    height = abs(signed_height)
    if width < 4 or height <= 0:
        raise ValueError(f"Image dimensions too small: {width}x{height}")

    out_width = width - (width % 4)
    src_bytes_per_px = bpp // 8
    src_stride = ((width * bpp + 31) // 32) * 4
    dst_row_bytes = out_width * 3

    pixel_data = memoryview(raw_bmp)[offset:]
    expected_min = src_stride * height
    if len(pixel_data) < expected_min:
        raise ValueError(f"Truncated BMP data: {len(pixel_data)} < {expected_min}")

    out_rows = bytearray(dst_row_bytes * height)
    for dst_y in range(height):
        src_y = (height - 1 - dst_y) if top_down else dst_y
        row_start = src_y * src_stride
        dst_start = dst_y * dst_row_bytes
        if bpp == 24:
            out_rows[dst_start : dst_start + dst_row_bytes] = pixel_data[
                row_start : row_start + dst_row_bytes
            ]
        else:
            # Drop alpha channel from 32-bit BGRA -> 24-bit BGR
            row_slice = pixel_data[row_start : row_start + out_width * 4]
            dst_idx = dst_start
            for px in range(0, out_width * 4, 4):
                out_rows[dst_idx : dst_idx + 3] = row_slice[px : px + 3]
                dst_idx += 3

    img_size = len(out_rows)
    file_size = 54 + img_size

    header = bytearray(54)
    header[0:2] = b"BM"
    struct.pack_into("<I", header, 2, file_size)
    struct.pack_into("<I", header, 10, 54)
    struct.pack_into("<I", header, 14, 40)  # BITMAPINFOHEADER size
    struct.pack_into("<i", header, 18, out_width)
    struct.pack_into("<i", header, 22, height)
    struct.pack_into("<H", header, 26, 1)   # planes
    struct.pack_into("<H", header, 28, 24)  # bpp
    struct.pack_into("<I", header, 30, 0)   # BI_RGB
    struct.pack_into("<I", header, 34, img_size)
    struct.pack_into("<i", header, 38, 2835)
    struct.pack_into("<i", header, 42, 2835)

    return bytes(header) + bytes(out_rows), out_width, height


def convert_to_canonical_bmp(src_path: Path, dst_path: Path) -> tuple[int, int]:
    ok, info = is_canonical_bmp(src_path)
    if ok:
        if src_path.resolve() != dst_path.resolve():
            shutil.copy2(src_path, dst_path)
        w_str, h_str = info.split("x")
        return int(w_str), int(h_str)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_bmp = Path(tmpdir) / "converted.bmp"
        if src_path.suffix.lower() == ".bmp":
            # Try normalizing directly first; fallback to sips if compressed/indexed
            try:
                out_bytes, w, h = normalize_bmp_bytes(src_path.read_bytes())
                dst_path.write_bytes(out_bytes)
                return w, h
            except ValueError:
                pass

        res = subprocess.run(
            ["/usr/bin/sips", "-s", "format", "bmp", str(src_path), "--out", str(tmp_bmp)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not tmp_bmp.exists():
            raise RuntimeError(f"sips failed on {src_path.name}: {res.stderr.strip()}")

        out_bytes, w, h = normalize_bmp_bytes(tmp_bmp.read_bytes())
        dst_path.write_bytes(out_bytes)
        return w, h


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert and validate dataset images as canonical 24-bit BMPs."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input directory containing raw images (default: dataset_raw/ if non-empty, else dataset/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset"),
        help="Output directory for canonical 24-bit BMPs (default: dataset/).",
    )
    parser.add_argument(
        "--include-raw-data",
        action="store_true",
        help="Also copy canonical BMPs from raw_data/ into the output directory.",
    )
    parser.add_argument(
        "--remove-originals",
        action="store_true",
        help="When converting in-place inside dataset/, remove non-BMP originals after conversion.",
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    raw_dir = Path("dataset_raw")
    if args.input is not None:
        in_dir = args.input
    elif raw_dir.exists() and any(
        p.is_file() and p.suffix.lower() in SUPPORTED_EXTS for p in raw_dir.rglob("*")
    ):
        in_dir = raw_dir
    else:
        in_dir = args.output

    if not in_dir.exists():
        print(f"Input directory does not exist: {in_dir}")
        return 1

    candidates = sorted(
        p for p in in_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )
    if args.include_raw_data and Path("raw_data").exists():
        for p in sorted(Path("raw_data").iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                candidates.append(p)

    if not candidates:
        print(f"No images found in {in_dir}. Place images in {in_dir} and re-run.")
        return 0

    converted = 0
    failed = 0
    for src in candidates:
        dst = args.output / f"{src.stem}.bmp"
        try:
            w, h = convert_to_canonical_bmp(src, dst)
            ok, msg = is_canonical_bmp(dst)
            if not ok:
                raise RuntimeError(f"Post-check failed: {msg}")
            print(f"[OK] {src.name} -> {dst} ({w}x{h})")
            converted += 1
            if (
                args.remove_originals
                and in_dir.resolve() == args.output.resolve()
                and src.resolve() != dst.resolve()
            ):
                src.unlink()
        except Exception as exc:
            print(f"[FAIL] {src.name}: {exc}")
            failed += 1

    print(f"\nPrepared {converted} image(s) in '{args.output}' ({failed} failed).")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
