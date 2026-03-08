from __future__ import annotations

"""
Summarize NIST STS console output (NISTresult.txt) into a compact LaTeX table.

Input:
  - NISTresult.txt (UTF-8; contains blocks for each dataset, before/after conditioning)

Outputs:
  - Table4_nist_sts.csv
  - Table4_nist_sts.tex

We treat a NIST "test family" as:
  - PASS: all reported subtests pass (no '*')
  - FAIL: any reported subtest is starred ('*')
  - NA: all subtests are '----/------' (typically excursion tests when not applicable)

For NonOverlappingTemplate, we additionally report template-level failures
(fail_count / template_count).
"""

import csv
from pathlib import Path
from typing import Any


RAW_HDR = "\u5904\u7406\u524d\u7684NIST\u7ed3\u679c"  # 处理前的NIST结果
COND_HDR = "\u5904\u7406\u540e\u7684NIST\u7ed3\u679c"  # 处理后的NIST结果


ABBR: dict[str, str] = {
    "Frequency": "Freq",
    "BlockFrequency": "BlockFreq",
    "CumulativeSums": "CumSums",
    "Runs": "Runs",
    "LongestRun": "LRun",
    "Rank": "Rank",
    "FFT": "FFT",
    "NonOverlappingTemplate": "NONT",
    "OverlappingTemplate": "OvlTpl",
    "Universal": "Univ",
    "ApproximateEntropy": "ApEn",
    "RandomExcursions": "RE",
    "RandomExcursionsVariant": "REV",
    "Serial": "Serial",
    "LinearComplexity": "LinComp",
}


def _read_lines(path: Path) -> list[str]:
    return path.read_bytes().decode("utf-8-sig", errors="replace").splitlines()


def _parse_blocks(lines: list[str]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for ln in lines:
        s = ln.strip()
        if s.endswith(RAW_HDR):
            if cur:
                blocks.append(cur)
            ds = s[: -len(RAW_HDR)].strip()
            cur = {"dataset": ds, "stage": "Raw", "lines": []}
            continue
        if s.endswith(COND_HDR):
            if cur:
                blocks.append(cur)
            ds = s[: -len(COND_HDR)].strip()
            cur = {"dataset": ds, "stage": "DNACond", "lines": []}
            continue
        if cur is not None:
            cur["lines"].append(ln.rstrip("\n"))
    if cur:
        blocks.append(cur)
    return blocks


def _parse_result_line(line: str) -> dict[str, Any] | None:
    toks = line.strip().split()
    if len(toks) < 13:
        return None
    # First 10 columns are counts (C1..C10).
    try:
        for t in toks[:10]:
            int(t)
    except Exception:
        return None

    test = toks[-1]

    idx = len(toks) - 2
    prop_star = False
    if toks[idx] == "*":
        prop_star = True
        idx -= 1
    prop = toks[idx]
    idx -= 1

    p_star = False
    if toks[idx] == "*":
        p_star = True
        idx -= 1
    pval = toks[idx]

    return {"test": test, "pval": pval, "prop": prop, "p_star": p_star, "prop_star": prop_star}


def _summarize_block(block: dict[str, Any]) -> dict[str, Any]:
    ds_raw = str(block["dataset"]).strip()
    ds_key = ds_raw.lower()
    if ds_key.startswith("eurofins"):
        dataset = "Eurofins"
    elif ds_key.startswith("microsynth1"):
        dataset = "Microsynth1"
    elif ds_key.startswith("microsynth2"):
        dataset = "Microsynth2"
    else:
        dataset = ds_raw

    groups: dict[str, list[dict[str, Any]]] = {}
    generator = ""
    for ln in block["lines"]:
        if "generator is <" in ln:
            generator = ln.strip()
        r = _parse_result_line(ln)
        if r is None:
            continue
        groups.setdefault(str(r["test"]), []).append(r)

    statuses: dict[str, str] = {}
    for t, items in groups.items():
        appl = [it for it in items if it["pval"] != "----" and it["prop"] != "------"]
        if not appl:
            statuses[t] = "NA"
        else:
            statuses[t] = "FAIL" if any(it["p_star"] or it["prop_star"] for it in appl) else "PASS"

    pass_n = sum(1 for v in statuses.values() if v == "PASS")
    fail_n = sum(1 for v in statuses.values() if v == "FAIL")
    na_n = sum(1 for v in statuses.values() if v == "NA")
    applicable = pass_n + fail_n

    nont_total = 0
    nont_fail = 0
    if "NonOverlappingTemplate" in groups:
        appl = [it for it in groups["NonOverlappingTemplate"] if it["pval"] != "----" and it["prop"] != "------"]
        nont_total = len(appl)
        nont_fail = sum(1 for it in appl if it["p_star"] or it["prop_star"])

    other_fails = [
        ABBR.get(t, t) for t, st in statuses.items() if st == "FAIL" and t != "NonOverlappingTemplate"
    ]
    other_fails = sorted(other_fails)
    other_fails_str = ", ".join(other_fails) if other_fails else "--"

    return {
        "dataset": dataset,
        "stage": block["stage"],
        "generator": generator,
        "pass": int(pass_n),
        "fail": int(fail_n),
        "na": int(na_n),
        "applicable": int(applicable),
        "nont_fail": int(nont_fail),
        "nont_total": int(nont_total),
        "other_fails": other_fails_str,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    header = [
        "dataset",
        "stage",
        "pass",
        "applicable",
        "na",
        "nont_fail",
        "nont_total",
        "other_fails",
        "generator",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
        .replace("_", r"\_")
    )


def _write_latex(path: Path, rows: list[dict[str, Any]]) -> None:
    out: list[str] = []
    out.append(r"\begin{table*}[t]")
    out.append(r"\centering")
    out.append(
        r"\caption{NIST STS summary (100 sequences; $\alpha{=}0.01$). "
        r"We report passed test families among applicable families (NA indicates excursion tests not applicable), "
        r"and the number of failing templates in \texttt{NonOverlappingTemplate}. Full logs are provided in \texttt{NISTresult.txt}.}"
    )
    out.append(r"\label{tab:nist}")
    out.append(r"\small")
    out.append(r"\setlength{\tabcolsep}{4pt}")
    out.append(r"\begin{tabular}{llrrrl}")
    out.append(r"\toprule")
    out.append(r"Dataset & Stream & Passed/App. & NA & NONT fail/total & Other failed families \\")
    out.append(r"\midrule")

    def _cell(txt: str, *, bold: bool) -> str:
        esc = _tex_escape(str(txt))
        return rf"\textbf{{{esc}}}" if bool(bold) else esc

    for r in rows:
        is_dnacond = str(r.get("stage", "")).strip() == "DNACond"
        passed_app = f"{int(r['pass'])}/{int(r['applicable'])}" if int(r["applicable"]) > 0 else f"{int(r['pass'])}/0"
        nont = f"{int(r['nont_fail'])}/{int(r['nont_total'])}" if int(r["nont_total"]) > 0 else "--"
        stage_cell = r"\textbf{\textsc{DNACond}}" if is_dnacond else _tex_escape(str(r["stage"]))
        out.append(
            " & ".join(
                [
                    _tex_escape(str(r["dataset"])),
                    stage_cell,
                    _cell(passed_app, bold=is_dnacond),
                    _cell(str(int(r["na"])), bold=is_dnacond),
                    _cell(nont, bold=is_dnacond),
                    _cell(str(r["other_fails"]), bold=is_dnacond),
                ]
            )
            + r" \\"
        )

    out.append(r"\bottomrule")
    out.append(r"\end{tabular}")
    out.append(r"\end{table*}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    src = Path("NISTresult.txt")
    if not src.exists():
        raise FileNotFoundError("Missing NISTresult.txt")

    blocks = _parse_blocks(_read_lines(src))
    if not blocks:
        raise RuntimeError("No NIST blocks found. Check headings in NISTresult.txt.")

    rows = [_summarize_block(b) for b in blocks]

    # Stable order: Eurofins, Microsynth1, Microsynth2; Raw then Cond.
    order = {"eurofins": 0, "microsynth1": 1, "microsynth2": 2}
    rows.sort(key=lambda r: (order.get(str(r["dataset"]).lower(), 99), 0 if r["stage"] == "Raw" else 1))

    _write_csv(Path("Table4_nist_sts.csv"), rows)
    _write_latex(Path("Table4_nist_sts.tex"), rows)
    print("[OK] Wrote: Table4_nist_sts.csv, Table4_nist_sts.tex")


if __name__ == "__main__":
    main()
