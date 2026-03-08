# summarize_three_runs.py
from __future__ import annotations

import json
import math
from pathlib import Path

DATASETS = [
    ("Eurofins", Path("Eurofins") / "summary.json"),
    ("Microsynth1", Path("Microsynth1") / "summary.json"),
    ("Microsynth2", Path("Microsynth2") / "summary.json"),
]

DNA_COND_CSV = "DNACond"
DNA_COND_LATEX = r"\textsc{DNACond}"
DNA_COND_LATEX_BOLD = r"\textbf{\textsc{DNACond}}"


def f6(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return ""
        return f"{x:.6g}"
    return str(x)


def load_summary(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing summary.json: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing json: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    lines = [",".join(header)]
    for r in rows:
        lines.append(",".join(r))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_latex_table(
    path: Path,
    *,
    caption: str,
    label: str,
    colspec: str,
    header: list[str],
    rows: list[list[str]],
    fontsize_cmd: str = r"\small",
    tabcolsep_pt: int = 4,
) -> None:
    out: list[str] = []
    out.append(r"\begin{table}[t]")
    out.append(r"\centering")
    out.append(rf"\caption{{{caption}}}")
    out.append(rf"\label{{{label}}}")
    out.append(fontsize_cmd)
    out.append(rf"\setlength{{\tabcolsep}}{{{int(tabcolsep_pt)}pt}}")
    out.append(rf"\begin{{tabular}}{{{colspec}}}")
    out.append(r"\toprule")
    out.append(" & ".join(header) + r" \\")
    out.append(r"\midrule")
    for r in rows:
        out.append(" & ".join(r) + r" \\")
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    out.append(r"\end{table}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")

def _bold(s: str) -> str:
    return rf"\textbf{{{s}}}"


def main() -> None:
    # Table 1 (stream metrics): long format fits ACM two-column layouts.
    t1_header = [
        "Dataset",
        "Stream",
        r"$|\bar{x}-1/2|$",
        r"$\max|\rho|$ ($k\leq 32$)",
        "Lrun",
        r"$H_{\min}$ (M8)",
    ]
    t1_rows_csv: list[list[str]] = []
    t1_rows_tex: list[list[str]] = []

    # Table 2 (attacker bounds): test-only p_guess and min-entropy lower bound, long format.
    t2_header = [
        "Dataset",
        "Stream",
        r"$\hat{p}_{\mathrm{guess}}$ (test)",
        r"$H_{\min}^{LB}$ (test)",
    ]
    t2_rows_csv: list[list[str]] = []
    t2_rows_tex: list[list[str]] = []

    # Table 3 (self-mix ablation): show why deterministic XOR mixing matters.
    t3_header = [
        "Dataset",
        "Variant",
        r"$|\bar{x}-1/2|$",
        r"$\max_{k\leq 32}|\rho(k)|$",
    ]
    t3_rows_csv: list[list[str]] = []
    t3_rows_tex: list[list[str]] = []
    t3_variants = [
        ("raw", "Raw"),
        ("debiased_no_mix", "No mix"),
        ("debiased_short_shifts", "Short"),
        ("debiased_long_shifts", "Long"),
        ("debiased_full_shifts", "Full"),
    ]

    for ds_name, summary_path in DATASETS:
        s = load_summary(summary_path)
        raw = s.get("raw_metrics", {}) or {}
        deb = s.get("full_metrics", {}) or {}

        # Metrics: raw vs conditioned
        t1_rows_csv.append(
            [
                ds_name,
                "Raw",
                f6(raw.get("balance_abs")),
                f6(raw.get("autocorr_max_lag32")),
                f6(raw.get("longest_run")),
                f6(raw.get("hmin_markov8")),
            ]
        )
        t1_rows_tex.append(
            [
                ds_name,
                "Raw",
                f6(raw.get("balance_abs")),
                f6(raw.get("autocorr_max_lag32")),
                f6(raw.get("longest_run")),
                f6(raw.get("hmin_markov8")),
            ]
        )

        t1_rows_csv.append(
            [
                ds_name,
                DNA_COND_CSV,
                f6(deb.get("balance_abs")),
                f6(deb.get("autocorr_max_lag32")),
                f6(deb.get("longest_run")),
                f6(deb.get("hmin_markov8")),
            ]
        )
        t1_rows_tex.append(
            [
                ds_name,
                DNA_COND_LATEX_BOLD,
                _bold(f6(deb.get("balance_abs"))),
                _bold(f6(deb.get("autocorr_max_lag32"))),
                _bold(f6(deb.get("longest_run"))),
                _bold(f6(deb.get("hmin_markov8"))),
            ]
        )

        # Attacker-based bounds (test-only; already strongest-attacker over repeats in summary.json)
        t2_rows_csv.append([ds_name, "Raw", f6(s.get("p_guess_raw_test")), f6(s.get("hmin_lb_raw"))])
        t2_rows_tex.append([ds_name, "Raw", f6(s.get("p_guess_raw_test")), f6(s.get("hmin_lb_raw"))])

        t2_rows_csv.append([ds_name, DNA_COND_CSV, f6(s.get("p_guess_debiased_test")), f6(s.get("hmin_lb_debiased"))])
        t2_rows_tex.append(
            [
                ds_name,
                DNA_COND_LATEX_BOLD,
                _bold(f6(s.get("p_guess_debiased_test"))),
                _bold(f6(s.get("hmin_lb_debiased"))),
            ]
        )

        # Self-mix ablation (read from per-dataset ablation_metrics.json)
        ds_dir = summary_path.parent
        ablation_path = ds_dir / "ablation_metrics.json"
        abl = load_json(ablation_path)
        for key, lab in t3_variants:
            m = abl.get(key, {}) or {}
            t3_rows_csv.append(
                [
                    ds_name,
                    lab,
                    f6(m.get("balance_abs")),
                    f6(m.get("autocorr_max_lag32")),
                ]
            )
            if key == "debiased_full_shifts":
                t3_rows_tex.append(
                    [
                        ds_name,
                        _bold(lab),
                        _bold(f6(m.get("balance_abs"))),
                        _bold(f6(m.get("autocorr_max_lag32"))),
                    ]
                )
            else:
                t3_rows_tex.append(
                    [
                        ds_name,
                        lab,
                        f6(m.get("balance_abs")),
                        f6(m.get("autocorr_max_lag32")),
                    ]
                )

    write_csv(Path("Table1_metrics.csv"), t1_header, t1_rows_csv)
    write_csv(Path("Table2_hmin_attack.csv"), t2_header, t2_rows_csv)
    write_csv(Path("Table3_ablation.csv"), t3_header, t3_rows_csv)

    write_latex_table(
        Path("Table1_metrics.tex"),
        caption=r"Stream metrics (raw vs \textsc{DNACond}) on $10^8$ bits per dataset. "
        r"M8 denotes a Markov-$8$ predictor-based min-entropy estimate (bits/bit).",
        label="tab:metrics",
        colspec="llrrrr",
        header=t1_header,
        rows=t1_rows_tex,
        fontsize_cmd=r"\small",
        tabcolsep_pt=4,
    )
    write_latex_table(
        Path("Table2_hmin_attack.tex"),
        caption=r"Attacker-based test-only predictability and min-entropy lower bound (raw vs \textsc{DNACond}).",
        label="tab:hmin",
        colspec="llrr",
        header=t2_header,
        rows=t2_rows_tex,
        fontsize_cmd=r"\small",
        tabcolsep_pt=5,
    )

    write_latex_table(
        Path("Table3_ablation.tex"),
        caption=r"\textsc{DNACond} self-mix ablation (bias and short-lag autocorrelation) across datasets on $10^8$ bits. "
        r"No-mix can amplify dependence; deterministic XOR self-mix with pre-specified shifts suppresses residual structure.",
        label="tab:ablation",
        colspec="llrr",
        header=t3_header,
        rows=t3_rows_tex,
        fontsize_cmd=r"\small",
        tabcolsep_pt=5,
    )

    print(
        "[OK] Wrote: Table1_metrics.csv, Table2_hmin_attack.csv, Table3_ablation.csv, "
        "Table1_metrics.tex, Table2_hmin_attack.tex, Table3_ablation.tex"
    )


if __name__ == "__main__":
    main()
