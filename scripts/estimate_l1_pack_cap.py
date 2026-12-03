#!/usr/bin/env python3
"""Canary ablation: the operator's offline pack cap from an offline load sweep (rule fixed
before the runs, Canary消融_v2.md section 2).

Input: one baseline-mode run of the selection sweep (round robin over the four pairs, every
GPU locked at f*): the proxy's per-request log (requests.jsonl, with in_flight_at_dispatch
and arrived_wall) and bench_plan.json (the stages in order, with their request counts).

Rule, per workload (sharegpt, burstgpt):
  1. requests sorted by arrival; the stages are consecutive blocks of num_prompts requests
     (checked: the log must hold exactly the planned number of production requests);
  2. a request violates when it did not finish ok, TTFT > T_P or TPOT > T_D;
  3. buckets by in_flight_at_dispatch n (the count pack compares with pack_cap); a bucket
     with fewer than MIN_N requests is merged with the next higher ones until it has
     MIN_N (a short tail joins the last full block);
  4. blocks in ascending n: the first block whose Wilson upper bound (z = 1.28) of the
     violation rate exceeds THETA ends the safe range. cap = the largest n of the last safe
     block + 1 (pack admits a request while n < cap). No unsafe block: cap = largest
     observed n + 1, flagged right_censored (the true cap is at least this). Unsafe first
     block: cap = 1 (flagged).
cap_l1 = min over workloads. A Little's-law cross-check (highest feasible stage's per-group
rate x mean residence) is reported but not used.

usage: estimate_l1_pack_cap.py --run <dir with bench_plan.json> --requests <requests.jsonl>
         [--slo 600/100] --out l1_pack_cap.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

MIN_N = 20
THETA = 0.10
Z = 1.28
GROUPS = 4


def wilson_ucb(k: int, n: int, z: float = Z) -> float:
    if n <= 0:
        return 1.0
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + half) / den)


def violated(r: dict, ttft_slo: float, tpot_slo: float) -> bool:
    if r.get("status") != "ok" or r.get("ttft_ms") is None:
        return True
    if r["ttft_ms"] > ttft_slo:
        return True
    tpot = r.get("tpot_ms")
    return tpot is not None and tpot > tpot_slo


def split_stages(records: list[dict], plan: list[dict]) -> list[tuple[dict, list[dict]]]:
    prod = sorted((r for r in records if r.get("route") == "production"),
                  key=lambda r: r["arrived_wall"])
    total = sum(int(s["num_prompts"]) for s in plan)
    if len(prod) != total:
        raise SystemExit(f"{len(prod)} production requests in the log, the plan has {total}")
    out, i = [], 0
    for s in plan:
        n = int(s["num_prompts"])
        out.append((s, prod[i:i + n]))
        i += n
    return out


def blocks(counts: dict[int, list[int]]) -> list[dict]:
    """counts: n -> [requests, violations]; merged ascending blocks of >= MIN_N requests."""
    out, cur = [], None
    for n in sorted(counts):
        if cur is None:
            cur = {"n_lo": n, "n_hi": n, "requests": 0, "violations": 0}
        cur["n_hi"] = n
        cur["requests"] += counts[n][0]
        cur["violations"] += counts[n][1]
        if cur["requests"] >= MIN_N:
            out.append(cur)
            cur = None
    if cur is not None:
        if out:
            last = out[-1]
            last["n_hi"] = cur["n_hi"]
            last["requests"] += cur["requests"]
            last["violations"] += cur["violations"]
        else:
            out.append(cur)
    for b in out:
        b["ucb"] = round(wilson_ucb(b["violations"], b["requests"]), 4)
    return out


def workload_cap(stages: list[tuple[dict, list[dict]]], ttft: float, tpot: float) -> dict:
    counts: dict[int, list[int]] = {}
    feasible_rate, little = None, None
    for s, reqs in stages:
        k = 0
        for r in reqs:
            n = r.get("in_flight_at_dispatch")
            if n is None:
                raise SystemExit("in_flight_at_dispatch missing: proxy older than the R1 log")
            v = violated(r, ttft, tpot)
            k += v
            c = counts.setdefault(int(n), [0, 0])
            c[0] += 1
            c[1] += v
        if reqs and wilson_ucb(k, len(reqs)) <= THETA:
            res = [r["wall_time"] - r["arrived_wall"] for r in reqs if r.get("status") == "ok"]
            if res:
                feasible_rate = float(s["rate_rps"]) / GROUPS
                little = feasible_rate * sum(res) / len(res)
    bl = blocks(counts)
    flag = None
    cap = None
    for i, b in enumerate(bl):
        if b["ucb"] > THETA:
            if i == 0:
                cap, flag = 1, "first_block_unsafe"
            else:
                cap = bl[i - 1]["n_hi"] + 1
            break
    if cap is None:
        cap, flag = (bl[-1]["n_hi"] + 1 if bl else 1), "right_censored"
    return {"cap": cap, "flag": flag, "blocks": bl,
            "little_check": None if little is None else {
                "per_group_rps": feasible_rate, "in_flight": round(little, 2)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--requests", required=True, type=Path)
    ap.add_argument("--slo", default="600/100")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    ttft, tpot = (float(x) for x in a.slo.split("/"))
    plan = json.loads((a.run / "bench_plan.json").read_text())["stages"]
    records = [json.loads(line) for line in a.requests.read_text().splitlines() if line.strip()]
    records = [r for r in records if r.get("event") == "request"]
    stages = split_stages(records, plan)
    per = {}
    for w in sorted({s["workload"] for s in plan}):
        per[w] = workload_cap([(s, r) for s, r in stages if s["workload"] == w], ttft, tpot)
    cap = min(v["cap"] for v in per.values())
    out = {"rule": "Canary消融_v2.md section 2: buckets by in_flight_at_dispatch (>= 20 requests), "
                   "first Wilson UCB(z=1.28) > 0.10 ends the safe range, cap = last safe n + 1, "
                   "min over workloads",
           "slo": a.slo, "run": str(a.run), "cap_l1": cap, "workloads": per}
    a.out.write_text(json.dumps(out, indent=1))
    print(f"CAP_L1={cap} " + " ".join(f"{w}={v['cap']}({v['flag'] or 'bounded'})"
                                      for w, v in per.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
