import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import r1_select_fstar as sel  # noqa: E402


def _summary(d: Path, stages: dict) -> None:
    d.mkdir(parents=True)
    d.joinpath("bench_summary.json").write_text(json.dumps({"stages": {
        k: {"energy_j": e, "goodput": g, "by_slo": {"600/100": {"goodput": g}}, "exit": 0}
        for k, (g, e) in stages.items()}}))


def test_fstar_lowest_energy_meeting_all_and_oracle(tmp_path: Path) -> None:
    _summary(tmp_path / "lo", {"a": (1.0, 10), "b": (0.80, 20)})   # misses b
    _summary(tmp_path / "mid", {"a": (1.0, 12), "b": (0.95, 25)})
    _summary(tmp_path / "hi", {"a": (1.0, 15), "b": (0.97, 30)})
    aref = tmp_path / "aref.json"
    aref.write_text(json.dumps({"canatune": {"a": 1.0, "b": 0.95},
                                "baseline": {"a": 1.0, "b": 0.97}}))
    out = tmp_path / "f.json"
    rc = sel.main(["--results", str(tmp_path), "--aref", str(aref), "--out", str(out),
                   "--candidate", "lo=900/1020", "--candidate", "mid=1080/1170",
                   "--candidate", "hi=2520/2040", "--candidate", "gone=1/1"])
    assert rc == 0
    r = json.loads(out.read_text())
    assert r["fstar"] == "1080/1170" and not r["fstar_fallback"]
    assert r["fstar_b"] == "2520/2040"
    assert r["oracle"] == {"a": "900/1020", "b": "1080/1170"}


def test_fallback_when_none_meets_every_stage(tmp_path: Path) -> None:
    _summary(tmp_path / "x", {"a": (0.5, 10), "b": (0.5, 10)})
    _summary(tmp_path / "y", {"a": (1.0, 20), "b": (0.5, 10)})
    aref = tmp_path / "aref.json"
    aref.write_text(json.dumps({"canatune": {"a": 1.0, "b": 1.0}, "baseline": {"a": 1.0, "b": 1.0}}))
    out = tmp_path / "f.json"
    sel.main(["--results", str(tmp_path), "--aref", str(aref), "--out", str(out),
              "--candidate", "x=1/1", "--candidate", "y=2/2"])
    r = json.loads(out.read_text())
    assert r["fstar"] == "2/2" and r["fstar_fallback"]
