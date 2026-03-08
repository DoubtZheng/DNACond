from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Iterable


def iter_fastq_sequences(path: Path) -> Iterable[str]:
    """Yield sequence lines from a plain-text FASTQ file."""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        while True:
            h = f.readline()
            if not h:
                break
            seq = f.readline()
            plus = f.readline()
            qual = f.readline()
            if not qual:
                break
            if not h.startswith("@") or not plus.startswith("+"):
                continue
            yield seq.strip().upper()


def extract_60nt_segments(
    fastq_path: Path,
    keep_pattern: str = "AGATCGGAAGAGCAC",
    drop_pattern: str = "AGATCGGAA",
    len_stage1: int = 69,
    final_len: int = 60,
) -> list[str]:
    """Follow figure-nuohe_fast_mem.py filtering and slicing logic."""
    segments: list[str] = []
    total_reads = 0

    for seq in iter_fastq_sequences(fastq_path):
        total_reads += 1
        if keep_pattern and keep_pattern not in seq:
            continue
        if len(seq) < len_stage1:
            continue
        s = seq[:len_stage1]
        if drop_pattern and drop_pattern in s:
            continue
        if len(s) < final_len:
            continue
        segments.append(s[:final_len])

    print(
        f"[Filter] {fastq_path} total_reads={total_reads} kept_segments={len(segments)}"
    )
    return segments


def dna_to_bits(seq: str) -> str:
    """Same mapping as 2-create dataset.py: A/C -> 0, others -> 1."""
    return "".join("0" if base in "AC" else "1" for base in seq)


def build_dataset_bits(
    segments_60nt: list[str],
    output_path: Path,
    total: int = 100_000,
) -> None:
    """Follow 2-create dataset.py logic: sample 17 x 60nt -> 1000nt -> bits."""
    if len(segments_60nt) < 17:
        raise ValueError(
            f"Not enough 60nt segments ({len(segments_60nt)}). Need at least 17."
        )

    with output_path.open("w", encoding="utf-8") as out:
        for _ in range(int(total)):
            selected = random.sample(segments_60nt, 17)
            full_seq = "".join(selected[:16]) + selected[16][:40]  # 1000nt
            out.write(dna_to_bits(full_seq) + "\n")

    print(f"[Build ] {output_path} lines={total} line_len=1000")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Preprocess Eurofins/Microsynth FASTQ with the same logic as figure-nuohe_fast_mem.py + 2-create dataset.py"
    )
    ap.add_argument("--total", type=int, default=100_000, help="Output lines per dataset.")
    ap.add_argument("--workdir", type=Path, default=Path("."), help="Base directory.")
    args = ap.parse_args()

    workdir = args.workdir.resolve()
    sources = [
        (
            workdir / "Eurofins" / "Eurofins",
            workdir / "enrofins1.txt",  # keep user requested filename
        ),
        (
            workdir / "Microsynth1.fastq" / "Microsynth1.fastq",
            workdir / "microsynth1.txt",
        ),
        (
            workdir / "Microsynth2.fastq" / "Microsynth2.fastq",
            workdir / "microsynth2.txt",
        ),
    ]

    for src, out in sources:
        if not src.exists():
            raise FileNotFoundError(f"Input FASTQ not found: {src}")
        segments = extract_60nt_segments(src)
        build_dataset_bits(segments, out, total=int(args.total))

    print("[Done ] all outputs generated.")


if __name__ == "__main__":
    main()

