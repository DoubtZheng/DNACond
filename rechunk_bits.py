from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def load_bits_1d(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8)
    bits = arr[(arr == 48) | (arr == 49)] - 48
    return bits.astype(np.uint8, copy=False)


def write_bits_2d(path: Path, bits_2d: np.ndarray) -> None:
    bits_u8 = bits_2d.astype(np.uint8, copy=False)
    buf = np.concatenate(
        [
            bits_u8 + 48,
            np.full((bits_u8.shape[0], 1), 10, dtype=np.uint8),
        ],
        axis=1,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Rechunk a 0/1 bitstream file into fixed-length lines.")
    ap.add_argument("--in_path", type=Path, required=True)
    ap.add_argument("--out_path", type=Path, required=True)
    ap.add_argument("--chunk_len", type=int, required=True)
    ap.add_argument(
        "--max_bits",
        type=int,
        default=None,
        help="If set, keep only the first max_bits (must be divisible by chunk_len).",
    )
    args = ap.parse_args()

    L = int(args.chunk_len)
    if L <= 0:
        raise SystemExit("chunk_len must be > 0")

    bits = load_bits_1d(Path(args.in_path))
    if args.max_bits is not None:
        n_keep = int(args.max_bits)
        if n_keep < 0:
            raise SystemExit("max_bits must be >= 0")
        bits = bits[:n_keep]

    if bits.size % L != 0:
        raise SystemExit(f"Bit count {bits.size} is not divisible by chunk_len={L}")

    bits_2d = bits.reshape(-1, L)
    write_bits_2d(Path(args.out_path), bits_2d)
    print(f"[OK] {args.in_path} -> {args.out_path} (n_bits={int(bits.size)}, lines={int(bits_2d.shape[0])}, L={L})")


if __name__ == "__main__":
    main()

