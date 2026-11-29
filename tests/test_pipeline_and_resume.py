import json
from pathlib import Path

import pytest

from loopbench.config import load_config
from loopbench.data.generate import generate_dataset
from loopbench.data.validate import validate_dataset
from loopbench.report import build_report
from loopbench.runner import run
from loopbench.storage import load_rows

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_determinism_leakage_modes_and_report(tmp_path: Path):
    ds1 = tmp_path / "ds1"
    ds2 = tmp_path / "ds2"
    generate_dataset(ds1, seed=20261123, n_per_type=3)
    generate_dataset(ds2, seed=20261123, n_per_type=3)
    assert (ds1 / "questions.json").read_text(encoding="utf-8") == (ds2 / "questions.json").read_text(encoding="utf-8")
    val = validate_dataset(ds1, expected_images=6, expected_questions=12)
    assert val["questions"] == 12 and val["images"] == 6

    base_cfg = load_config(ROOT / "configs/mock.yaml")
    for mode in ("correct", "blank", "mismatched"):
        out_j = tmp_path / f"res_{mode}.jsonl"
        cfg = {**base_cfg, "image_mode": mode}
        res = run(cfg, ds1, out_j)
        assert res["total_questions"] == 12
        rows = load_rows(out_j)
        assert all(r["image_mode"] == mode for r in rows)

    summary = build_report(tmp_path / "res_correct.jsonl", tmp_path / "report")
    assert summary["n"] == 12
    assert (tmp_path / "report" / "summary.json").is_file()
    assert (tmp_path / "report" / "report.md").is_file()


def test_resume_and_fault_recovery(tmp_path: Path):
    ds = tmp_path / "ds"
    generate_dataset(ds, seed=20261123, n_per_type=2)
    cfg = load_config(ROOT / "configs/mock.yaml")
    out_j = tmp_path / "results.jsonl"

    r1 = run(cfg, ds, out_j)
    assert r1["total_questions"] == 8 and r1["new_rows"] == 8

    # Second run resumes cleanly with zero extra work
    r2 = run(cfg, ds, out_j)
    assert r2["total_questions"] == 8 and r2["new_rows"] == 0

    # Trailing partial/corrupt line should be salvaged and resumed
    raw_lines = out_j.read_text(encoding="utf-8").splitlines()
    out_j.write_text("\n".join(raw_lines[:-1]) + "\n{\"broken\": true", encoding="utf-8")
    r3 = run(cfg, ds, out_j)
    assert r3["total_questions"] == 8 and r3["new_rows"] == 1

    # Mid-file corruption must raise
    lines = out_j.read_text(encoding="utf-8").splitlines()
    lines[2] = "{not valid json"
    out_j.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt JSONL"):
        load_rows(out_j)
