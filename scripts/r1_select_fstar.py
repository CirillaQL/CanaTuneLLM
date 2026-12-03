#!/usr/bin/env python3
"""R1: choose the static clock pair f* from the L1 selection sweep (rule fixed before
the runs, reviews/R1_DESIGN.md section 4.2).

Every candidate ran the same Poisson stages once with round robin and every P / D GPU
locked at its pair. A stage is met when its SLO attainment (goodput at the SLO) is at
least A_ref - tol, A_ref being CanaTune's mean attainment at that stage (275725 fill_r1-r3,
same nodes, same seeds). Outputs:
  fstar      the candidate that meets every stage with the lowest total energy (the
             deployable static clock); none meets every stage -> the fewest missed stages,
             then the lowest energy (flagged as fallback)
  fstar_b    the same rule against the baseline's attainment (reported, not run)
  oracle     per stage: the lowest-energy candidate that meets it (S-oracle, no new runs)
Picking the minimum of noisy single runs flatters the static baseline (winner's curse):
the comparison stays conservative for CanaTune.

usage: r1_select_fstar.py --results <dir with one subdir per run> --aref aref.json
         --candidate s0900_1020=900/1020 ... [--slo 600/100] [--tol-pt 0.5] --out fstar.json
"""
import argparse
import json
import sys
from pathlib import Path


def attainment(stage: dict, slo: str) -> float:
    return float(stage["by_slo"][slo]["goodput"]) if slo in stage.get("by_slo", {}) \
        else float(stage["goodput"])


def load(run_dir: Path) -> dict | None:
    p = run_dir / "bench_summary.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())["stages"]


def select(stages_by_cand: dict, ref: dict, slo: str, tol: float) -> dict:
    rows = {}
    for cand, stages in stages_by_cand.items():
        missed, energy, per = [], 0.0, {}
        for key, a_ref in ref.items():
            st = stages.get(key)
            if st is None or st.get("exit", 0) != 0:
                missed.append(key)
                per[key] = None
                continue
            a = attainment(st, slo)
            per[key] = {"attainment": a, "energy_j": st["energy_j"], "met": a >= a_ref - tol}
            energy += st["energy_j"]
            if a < a_ref - tol:
                missed.append(key)
        rows[cand] = {"missed": missed, "energy_j": energy, "stages": per}
    ok = [c for c, r in rows.items() if not r["missed"]]
    if ok:
        best, fallback = min(ok, key=lambda c: rows[c]["energy_j"]), False
    else:
        best = min(rows, key=lambda c: (len(rows[c]["missed"]), rows[c]["energy_j"]))
        fallback = True
    oracle = {}
    for key in ref:
        met = [c for c in rows if rows[c]["stages"].get(key) and rows[c]["stages"][key]["met"]]
        oracle[key] = min(met, key=lambda c: rows[c]["stages"][key]["energy_j"]) if met else None
    return {"best": best, "fallback": fallback, "oracle": oracle, "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--aref", required=True, type=Path)
    ap.add_argument("--candidate", action="append", required=True, help="run=P/D")
    ap.add_argument("--slo", default="600/100")
    ap.add_argument("--tol-pt", type=float, default=0.5)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    aref = json.loads(a.aref.read_text())
    clocks, stages = {}, {}
    for item in a.candidate:
        run, pair = item.split("=")
        s = load(a.results / run)
        if s is None:
            print(f"skip {run}: no bench_summary.json", file=sys.stderr)
            continue
        clocks[run], stages[run] = pair, s
    if not stages:
        print("no candidate finished", file=sys.stderr)
        return 1
    tol = a.tol_pt / 100.0
    c = select(stages, aref["canatune"], a.slo, tol)
    b = select(stages, aref["baseline"], a.slo, tol)
    out = {
        "rule": f"attainment >= A_ref - {a.tol_pt} pt at every stage, min total energy",
        "slo": a.slo,
        "fstar": clocks[c["best"]], "fstar_run": c["best"], "fstar_fallback": c["fallback"],
        "fstar_b": clocks[b["best"]], "fstar_b_run": b["best"], "fstar_b_fallback": b["fallback"],
        "oracle": {k: (clocks[v] if v else None) for k, v in c["oracle"].items()},
        "candidates": {run: {"clocks": clocks[run], **c["rows"][run]} for run in stages},
    }
    a.out.write_text(json.dumps(out, indent=1))
    print(f"FSTAR={out['fstar']} run={out['fstar_run']} fallback={out['fstar_fallback']} "
          f"fstar_b={out['fstar_b']}")
    for run in stages:
        r = c["rows"][run]
        print(f"  {run:14s} {clocks[run]:>10s} energy={r['energy_j']/1000:8.1f} kJ "
              f"missed={len(r['missed'])} {r['missed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
