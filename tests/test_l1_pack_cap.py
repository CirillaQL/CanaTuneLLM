import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import estimate_l1_pack_cap as est  # noqa: E402


def _run(tmp: Path, stages: list[tuple[str, float, list[tuple[int, bool]]]]) -> tuple[Path, Path]:
    """stages: (workload, rate, [(in_flight, violated), ...]) in arrival order."""
    tmp.mkdir(parents=True, exist_ok=True)
    plan, lines, t = [], [], 1000.0
    for w, rate, reqs in stages:
        plan.append({"name": f"{w}_{rate}", "workload": w, "rate_rps": rate,
                     "num_prompts": len(reqs)})
        for n, bad in reqs:
            t += 0.1
            lines.append({"event": "request", "route": "production", "status": "ok",
                          "arrived_wall": t, "wall_time": t + 10.0,
                          "in_flight_at_dispatch": n, "ttft_ms": 900.0 if bad else 300.0,
                          "tpot_ms": 50.0})
    tmp.joinpath("bench_plan.json").write_text(json.dumps({"stages": plan}))
    req = tmp / "requests.jsonl"
    req.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return tmp, req


def test_cap_ends_at_first_unsafe_block_min_over_workloads(tmp_path: Path) -> None:
    safe = [(n, False) for n in range(10) for _ in range(30)]          # n 0..9 clean
    hot = [(12, i % 3 == 0) for i in range(60)]                        # n 12: 1/3 violate
    run, req = _run(tmp_path, [("sharegpt", 1.0, safe + hot), ("burstgpt", 1.0, safe)])
    out = tmp_path / "cap.json"
    assert est.main(["--run", str(run), "--requests", str(req), "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["workloads"]["sharegpt"]["cap"] == 10            # last safe n 9, + 1
    assert r["workloads"]["burstgpt"]["flag"] == "right_censored"
    assert r["workloads"]["burstgpt"]["cap"] == 10
    assert r["cap_l1"] == 10


def test_sparse_buckets_merge_upwards_and_tail_joins_last_block() -> None:
    bl = est.blocks({0: [15, 0], 1: [10, 0], 2: [25, 0], 3: [5, 5]})
    assert [(b["n_lo"], b["n_hi"], b["requests"]) for b in bl] == [(0, 1, 25), (2, 3, 30)]


def test_request_count_must_match_plan(tmp_path: Path) -> None:
    run, req = _run(tmp_path, [("sharegpt", 1.0, [(0, False)] * 5)])
    plan = json.loads((run / "bench_plan.json").read_text())
    plan["stages"][0]["num_prompts"] = 6
    (run / "bench_plan.json").write_text(json.dumps(plan))
    with pytest.raises(SystemExit):
        est.main(["--run", str(run), "--requests", str(req), "--out", str(tmp_path / "o.json")])
