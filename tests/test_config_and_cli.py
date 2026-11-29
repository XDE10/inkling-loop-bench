from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from loopbench.backends import TransformersBackend, create_backend
from loopbench.backends.transformers_backend import apply_loop_num_passes, parse_inkling_output
from loopbench.cli import main as cli_main
from loopbench.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_pinned_configs_and_validation_guards(tmp_path: Path):
    mock_cfg = load_config(ROOT / "configs/mock.yaml")
    assert mock_cfg["backend"] == "mock" and mock_cfg["loop_num_passes"] == 3

    smoke_cfg = load_config(ROOT / "configs/smoke.yaml")
    assert smoke_cfg["backend"] == "transformers"
    assert isinstance(create_backend(smoke_cfg), TransformersBackend)
    assert smoke_cfg["model_revision"] == "c90921bd5f78df6c8168173b9f8a3a850320c594"

    mini_cfg = load_config(ROOT / "configs/phase8_mini_mathvista.yaml")
    assert mini_cfg["model_id"] == "thinkingmachines/Inkling-2-Mini"
    assert mini_cfg["loop_num_passes"] == 3

    # Missing required fields must fail
    bad_missing = tmp_path / "missing.yaml"
    bad_missing.write_text("backend: mock\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing explicit config fields"):
        load_config(bad_missing)

    # Unpinned revision must fail for transformers runtime readiness
    bad_rev = tmp_path / "unpinned.yaml"
    bad_rev.write_text(yaml.safe_dump({**smoke_cfg, "model_revision": "main"}), encoding="utf-8")
    with pytest.raises(ValueError, match="pinning an exact model_revision"):
        create_backend(load_config(bad_rev))

    # Invalid loop depth or image mode must fail
    bad_loop = tmp_path / "bad_loop.yaml"
    bad_loop.write_text(yaml.safe_dump({**mock_cfg, "loop_num_passes": 0}), encoding="utf-8")
    with pytest.raises(ValueError, match="loop_num_passes"):
        load_config(bad_loop)

    bad_mode = tmp_path / "bad_mode.yaml"
    bad_mode.write_text(yaml.safe_dump({**mock_cfg, "image_mode": "corrupted"}), encoding="utf-8")
    with pytest.raises(ValueError, match="image_mode"):
        load_config(bad_mode)


def test_apply_loop_num_passes_and_fixed_varloop_guard():
    varloop_model = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(loop_num_passes=3, loop_config={"is_varloop": True, "num_passes": 3})),
        model=SimpleNamespace(
            language_model=SimpleNamespace(
                config=SimpleNamespace(loop_num_passes=3, loop_config={"is_varloop": True, "num_passes": 3}, total_num_hidden_layers=24)
            )
        ),
    )
    apply_loop_num_passes(varloop_model, 1)
    assert varloop_model.config.text_config.loop_num_passes == 1
    assert varloop_model.model.language_model.config.loop_num_passes == 1

    fixed_model = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(loop_config={"is_varloop": False, "num_passes": 3}, loop_num_passes=3)),
        model=SimpleNamespace(
            language_model=SimpleNamespace(
                config=SimpleNamespace(loop_config={"is_varloop": False, "num_passes": 3}, loop_num_passes=3)
            )
        ),
    )
    assert apply_loop_num_passes(fixed_model, 3) == 48
    with pytest.raises(ValueError, match="is_varloop=False"):
        apply_loop_num_passes(fixed_model, 1)


def test_parse_inkling_output_splits_thinking_and_answer():
    raw = "<|content_thinking|>Let me count bars: 4 + 3 = 7.<|end_message|><|content_text|>7<|end_message|>"
    gen_ids = [200008, 10, 11, 12, 13, 200010, 200004, 55, 200010]
    parsed = parse_inkling_output(gen_ids, tokenizer=None, raw_text=raw)
    assert parsed["text"] == "7"
    assert "count bars" in parsed["reasoning_text"]
    assert parsed["reasoning_tokens"] == 4
    assert parsed["answer_tokens"] == 1


def test_cli_doctor_and_quickstart(tmp_path: Path):
    assert cli_main(["doctor"]) == 0
    out_dir = tmp_path / "qs"
    assert cli_main(["quickstart", "--out", str(out_dir), "--n-per-type", "2"]) == 0
    assert (out_dir / "results.jsonl").is_file()
    assert (out_dir / "report" / "summary.json").is_file()
