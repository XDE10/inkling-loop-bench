"""One-pass prompt features and a calibrated two-depth request policy."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from loopbench.backends.transformers_backend import TransformersBackend, apply_loop_num_passes
from loopbench.config import validate_config_dict, validate_runtime_ready
from loopbench.online_router import fit_ridge_utility, predict_ridge_utility
from loopbench.probes import _extract_hidden_tensor


INKLING_V2_REVISION = "c90921bd5f78df6c8168173b9f8a3a850320c594"


def image_split(questions: list[dict], seed: int = 20261130) -> dict[str, list[str]]:
    """Stratify by benchmark and keep every image cluster within a split."""
    grouped = defaultdict(lambda: defaultdict(list))
    digest_sources = {}
    for q in questions:
        group = q["image_sha256"]
        if digest_sources.setdefault(group, q["source"]) != q["source"]:
            raise ValueError("Shared image across benchmarks requires a joint split group")
        grouped[q["source"]][group].append(q["question_id"])
    result = {"train": [], "calibration": [], "holdout": []}
    for source, clusters in sorted(grouped.items()):
        ordered = sorted(clusters, key=lambda g: sha256(f"{seed}:{source}:{g}".encode()).digest())
        if len(ordered) < 4:
            raise ValueError(f"Insufficient image clusters in {source}")
        holdout = max(1, round(len(ordered) * 0.25))
        calibration = max(1, round(len(ordered) * 0.25))
        for name, groups in zip(result, (ordered[holdout + calibration:], ordered[holdout:holdout + calibration], ordered[:holdout])):
            for group in groups:
                result[name].extend(sorted(clusters[group]))
    if len({q for ids in result.values() for q in ids}) != len(questions):
        raise ValueError("Split contains duplicate question IDs")
    return result


def prefill_features(model: Any, inputs: dict, projection_size: int = 32) -> np.ndarray:
    """Project terminal and mean prompt states from one full shallow forward."""
    import torch

    apply_loop_num_passes(model, 1)
    captured = []

    def capture(_module, _args, output):
        hidden = _extract_hidden_tensor(output)
        if hidden is None or hidden.ndim != 3 or hidden.shape[0] != 1:
            raise RuntimeError("Expected one batch of prompt hidden states")
        states = hidden[0].float()
        captured.append(torch.stack((states[-1], states.mean(dim=0))).cpu().numpy())

    hook = model.model.language_model.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            model(**inputs, use_cache=False, logits_to_keep=1)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError(f"Expected one captured prefill, got {len(captured)}")
    width = captured[0].shape[-1]
    rng = np.random.default_rng(2071)
    projection = rng.standard_normal((width, projection_size), dtype=np.float32) / np.sqrt(width)
    result = (captured[0] @ projection).reshape(-1)
    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite prefill features")
    return result


def _pack(model):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in model.items()}


def fit_policy(train: list[dict], calibration: list[dict]) -> dict:
    """Fit correctness and latency deltas and freeze the threshold on calibration."""
    x = np.asarray([row["features"] for row in train])
    quality = np.asarray([int(row["correct3"]) - int(row["correct2"]) for row in train])
    time_s = np.asarray([(row["ms3"] - row["ms2"]) / 1000 for row in train])
    quality_model = fit_ridge_utility(x, quality, l2=100.0)
    time_model = fit_ridge_utility(x, time_s, l2=100.0)
    cal_x = np.asarray([row["features"] for row in calibration])
    quality_scores = predict_ridge_utility(cal_x, quality_model)
    time_scores = predict_ridge_utility(cal_x, time_model)
    target = sum(row["correct3"] for row in calibration)
    fixed = {"policy": "fixed3", "correct": target, "total_ms": sum(row["ms3"] for row in calibration)}
    candidates = []

    for penalty in (0.0, 0.0005, 0.001, 0.002, 0.004):
        scores = quality_scores - penalty * time_scores
        for threshold in np.unique(scores):
            choices = np.where(scores >= threshold, 3, 2)
            if not (np.any(choices == 2) and np.any(choices == 3)):
                continue
            correct = sum(row[f"correct{d}"] for row, d in zip(calibration, choices))
            cost = sum(row[f"ms{d}"] + row["probe_ms"] for row, d in zip(calibration, choices))
            candidates.append({"policy": "prefill", "correct": int(correct), "total_ms": float(cost),
                               "penalty": penalty, "threshold": float(threshold)})
    feasible = [c for c in candidates if c["correct"] >= target]
    selected = min(candidates, key=lambda c: (max(0, target - c["correct"]), c["total_ms"]),
                   default=fixed)
    best = min([fixed, *feasible], key=lambda c: c["total_ms"])
    return {"selected": selected, "calibration_best": best, "calibration_target": target,
            "quality_model": _pack(quality_model), "time_model": _pack(time_model)}


def guarded_features(features: np.ndarray, input_tokens: int, image_tokens: int) -> np.ndarray:
    return np.r_[features, np.log1p(input_tokens), np.log1p(image_tokens)]


def guarded_prompt_features(model: Any, processor: Any, inputs: dict) -> np.ndarray:
    hidden = prefill_features(model, inputs)
    image_token = getattr(processor, "image_token_id", getattr(model.config, "image_token_id", 200054))
    ids = inputs["input_ids"]
    return guarded_features(hidden, ids.shape[-1], int((ids == image_token).sum().item()))


def guarded_scores(policy: dict, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.atleast_2d(features)
    gain = predict_ridge_utility(x, policy["quality_model"])
    cap = np.clip(predict_ridge_utility(x, policy["cap_model"]), 0.0, 1.0)
    return gain, cap


def fit_guarded_policy(train: list[dict], calibration: list[dict]) -> dict:
    """Conserve every calibration success from fixed 3 within each source."""
    x = np.asarray([r["guarded_features"] for r in train])
    gain = np.asarray([int(r["correct3"]) - int(r["correct2"]) for r in train])
    cap = np.asarray([r["capped2"] for r in train], dtype=float)
    policy = {
        "quality_model": _pack(fit_ridge_utility(x, gain, l2=100.0)),
        "cap_model": _pack(fit_ridge_utility(x, cap, l2=100.0)),
        "by_source": {},
    }
    for source in sorted({r["source"] for r in calibration}):
        rows = [r for r in calibration if r["source"] == source]
        retain = np.asarray([r["correct3"] and not r["correct2"] for r in rows])
        baseline = sum(r["ms3"] for r in rows)
        best = {"policy": "fixed3", "ms": baseline, "used_2": 0, "rescue_cases": int(retain.sum())}
        gains, caps = guarded_scores(policy, np.asarray([r["guarded_features"] for r in rows]))
        for weight in (0.0, 0.1, 0.25, 0.5, 1.0):
            scores = gains + weight * caps
            ordered = np.unique(scores)
            midpoints = (ordered[:-1] + ordered[1:]) / 2
            for threshold in (*midpoints, np.nextafter(ordered[-1], np.inf)):
                shallow = scores < threshold
                if not shallow.any() or (shallow & retain).any():
                    continue
                cost = sum(r["ms2" if use_2 else "ms3"] + r["probe_ms"] for r, use_2 in zip(rows, shallow))
                if cost < best["ms"]:
                    best = {"policy": "guarded", "ms": float(cost), "used_2": int(shallow.sum()),
                            "rescue_cases": int(retain.sum()), "weight": weight, "threshold": float(threshold)}
        policy["by_source"][source] = {**best, "calibration_n": len(rows), "fixed3_ms": baseline}
    return policy


def choose_depth(policy: dict, features: np.ndarray, source: str | None = None) -> int:
    if "by_source" in policy:
        selected = policy["by_source"].get(source, {"policy": "fixed3"})
        if selected["policy"] == "fixed3":
            return 3
        gain, cap = guarded_scores(policy, features)
        return 3 if gain[0] + selected["weight"] * cap[0] >= selected["threshold"] else 2
    selected = policy["selected"]
    if selected["policy"] == "fixed3":
        return 3
    x = np.asarray(features).reshape(1, -1)
    quality = predict_ridge_utility(x, policy["quality_model"])[0]
    time_s = predict_ridge_utility(x, policy["time_model"])[0]
    return 3 if quality - selected["penalty"] * time_s >= selected["threshold"] else 2


def load_guarded_router(path: Path) -> tuple[dict, dict]:
    artifact = json.loads(path.read_bytes())
    if artifact.get("format") != "loopbench.inkling-prefill-v2":
        raise ValueError("Expected a LoopBench Inkling prefill v2 policy artifact")
    config = validate_config_dict(artifact["config"])
    validate_runtime_ready(config)
    if (config["backend"] != "transformers"
            or config["model_id"] != "thinkingmachines/TML-d24-varloop-research"
            or config["model_revision"] != INKLING_V2_REVISION):
        raise ValueError("This policy requires the original pinned Inkling Varloop checkpoint")
    if config["reasoning_effort"] != "low" or config["max_new_tokens"] != 2048:
        raise ValueError("This policy requires the calibrated low-effort, 2048-token generation settings")
    policy = artifact["policy"]
    for name in ("quality_model", "cap_model"):
        model = policy[name]
        for key, size in (("mu", 66), ("sd", 66), ("w", 67)):
            values = np.asarray(model[key], dtype=float)
            if values.shape != (size,) or not np.isfinite(values).all() or (key == "sd" and (values <= 0).any()):
                raise ValueError(f"Invalid {name}.{key} parameters")
    for source, entry in policy["by_source"].items():
        if entry["policy"] not in ("fixed3", "guarded"):
            raise ValueError(f"Invalid source policy for {source}")
        if entry["policy"] == "guarded" and not np.isfinite([entry["threshold"], entry["weight"]]).all():
            raise ValueError(f"Non-finite source policy parameters for {source}")
    return config, policy


def run_guarded_request(image: Path, prompt: str, source: str, config: dict, policy: dict,
                        *, classify_only: bool = False, backend: TransformersBackend | None = None) -> dict:
    """Choose depth before generation and keep prompt preparation in the request timing."""
    if not image.is_file() or not prompt.strip():
        raise ValueError("A readable image and nonempty prompt are required")
    selected = policy["by_source"].get(source, {"policy": "fixed3"})
    if selected["policy"] == "fixed3" and classify_only:
        return {"source": source, "depth": 3, "routing_ms": 0.0, "model_load_ms": 0.0, "request_ms": 0.0}
    backend = backend if backend is not None else TransformersBackend()
    model, processor, model_load_s, _ = backend._get_model_and_processor(config)
    question = {"image_path": str(image.resolve()), "prompt": prompt}
    start = time.perf_counter()
    result = {"source": source, "depth": 3, "routing_ms": 0.0, "model_load_ms": model_load_s * 1000}
    inputs = backend.prepare_request(question, config, model, processor)
    if selected["policy"] == "guarded":
        probe_started = time.perf_counter()
        features = guarded_prompt_features(model, processor, inputs)
        result.update(depth=choose_depth(policy, features, source),
                      routing_ms=(time.perf_counter() - probe_started) * 1000)
    if not classify_only:
        generated = backend.generate(question, {**config, "loop_num_passes": result["depth"]}, prepared_inputs=inputs)
        if generated["effective_layers_verified"] != {2: 36, 3: 48}[result["depth"]]:
            raise RuntimeError("Model executed an unexpected number of layers")
        result.update(text=generated["text"], finish_reason=generated["finish_reason"],
                      generated_tokens=generated["total_generated_tokens"])
    result["request_ms"] = (time.perf_counter() - start) * 1000
    return result
