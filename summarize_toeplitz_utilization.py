from __future__ import annotations

"""
Compute a Toeplitz-hash "max usable fraction" comparison for raw vs DNACond
streams under strict seeded-extractor conditions.

We use the leftover hash lemma (2-universal hashing) upper bound:
  m_max <= floor(k - 2*log2(1/epsilon)),
where k is the min-entropy of the input block (in bits), epsilon is the
statistical distance, and Toeplitz hashing is a standard 2-universal family.

Here we plug in an empirical per-bit min-entropy lower bound H_min^{LB}
(from our attacker-based p_guess evaluation) as an entropy-rate proxy:
  k ~= H_min^{LB} * L,
for block length L (default: 1000).

Outputs:
  - Table5_toeplitz_utilization.csv
  - Table5_toeplitz_utilization.tex

Note: This is a throughput-style comparison. It does not claim a formal
information-theoretic guarantee because H_min^{LB} is attacker-dependent.
"""

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import json


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("_", r"\_")
    )


def _format_float(x: float, nd: int = 3) -> str:
    if not math.isfinite(float(x)):
        return ""
    return f"{float(x):.{int(nd)}f}"


def toeplitz_m_max(*, hmin_rate: float, block_len: int, epsilon_bits: int) -> int:
    # Conservative leftover-hash bound: m <= k - 2 log2(1/eps).
    L = int(block_len)
    if L <= 0:
        raise ValueError("block_len must be > 0")
    if int(epsilon_bits) <= 0:
        raise ValueError("epsilon_bits must be > 0")
    overhead = 2 * int(epsilon_bits)
    k = float(hmin_rate) * float(L)
    m = int(math.floor(k - float(overhead)))
    return max(0, min(m, L))


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize Toeplitz max usable fraction (raw vs DNACond).")
    ap.add_argument("--summary_json", type=Path, default=Path("attack_ablation_global_summary.json"))
    ap.add_argument("--block_len", type=int, default=1000)
    ap.add_argument("--epsilon_bits", type=int, default=64, help="epsilon = 2^{-epsilon_bits}")
    ap.add_argument(
        "--out_prefix",
        type=str,
        default="Table5_toeplitz_utilization",
        help="Output file prefix (without extension). Writes <prefix>.csv and <prefix>.tex",
    )
    args = ap.parse_args()

    data = _load_json(Path(args.summary_json))

    # Map keys to canonical display names.
    ds_items = [
        ("Eurofins", data.get("eurofins")),
        ("Microsynth1", data.get("Microsynth1")),
        ("Microsynth2", data.get("Microsynth2")),
    ]

    rows: list[dict[str, Any]] = []
    for ds_name, obj in ds_items:
        if not isinstance(obj, dict):
            raise KeyError(f"Missing dataset entry in {args.summary_json}: {ds_name}")
        h_raw = float(obj["hmin_lb_raw"])
        h_cond = float(obj["hmin_lb_debiased"])

        for stream, h in [("Raw", h_raw), ("DNACond", h_cond)]:
            m = toeplitz_m_max(hmin_rate=h, block_len=int(args.block_len), epsilon_bits=int(args.epsilon_bits))
            frac = (float(m) / float(args.block_len)) if int(args.block_len) > 0 else float("nan")
            rows.append(
                {
                    "dataset": ds_name,
                    "stream": stream,
                    "block_len": int(args.block_len),
                    "epsilon_bits": int(args.epsilon_bits),
                    "hmin_lb_rate": h,
                    "toeplitz_m_max": int(m),
                    "toeplitz_frac": frac,
                }
            )

    # CSV
    csv_path = Path(f"{args.out_prefix}.csv")
    header = ["dataset", "stream", "block_len", "epsilon_bits", "hmin_lb_rate", "toeplitz_m_max", "toeplitz_frac"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})

    # LaTeX (single-column)
    tex_path = Path(f"{args.out_prefix}.tex")
    L = int(args.block_len)
    epsb = int(args.epsilon_bits)
    out: list[str] = []
    out.append(r"\begin{table}[t]")
    out.append(r"\centering")
    out.append(
        rf"\caption{{Toeplitz-hash maximum usable fraction under strict seeded-extractor conditions "
        rf"($\epsilon=2^{{-{epsb}}}$, block length $L={L}$). "
        rf"We compute $m_{{\max}}=\lfloor H_{{\min}}^{{LB}}\cdot L - 2\log_2(1/\epsilon)\rfloor$ "
        rf"and report the utilization ratio $m_{{\max}}/L$ (based on test-only attacker-derived $H_{{\min}}^{{LB}}$).}}"
    )
    out.append(r"\label{tab:toeplitz}")
    out.append(r"\small")
    out.append(r"\setlength{\tabcolsep}{4pt}")
    out.append(r"\begin{tabular}{llrr}")
    out.append(r"\toprule")
    out.append(r"Dataset & Stream & $m_{\max}$ (bits) & $m_{\max}/L$ \\")
    out.append(r"\midrule")

    def _cell(txt: str, *, bold: bool) -> str:
        esc = _tex_escape(str(txt))
        return rf"\textbf{{{esc}}}" if bool(bold) else esc

    for r in rows:
        is_dnacond = str(r.get("stream", "")).strip() == "DNACond"
        stream_cell = r"\textbf{\textsc{DNACond}}" if is_dnacond else _tex_escape(str(r["stream"]))
        out.append(
            " & ".join(
                [
                    _tex_escape(str(r["dataset"])),
                    stream_cell,
                    _cell(str(int(r["toeplitz_m_max"])), bold=is_dnacond),
                    _cell(_format_float(float(r["toeplitz_frac"]), nd=3), bold=is_dnacond),
                ]
            )
            + r" \\"
        )
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    out.append(r"\end{table}")
    tex_path.write_text("\n".join(out) + "\n", encoding="utf-8")

    print(f"[OK] Wrote: {csv_path}, {tex_path}")


if __name__ == "__main__":
    main()
