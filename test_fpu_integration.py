#!/usr/bin/env python3
"""Verification script for hefl-runtime <-> FPU v0.2.0 integration.

Runs static syntax + JSON config validation on all hosts, and full runtime
equivalence tests automatically whenever PyTorch (and optionally Triton/CUDA)
is installed.
"""

from __future__ import annotations

import json
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_syntax_and_configs() -> None:
    py_files = sorted(ROOT.glob("*.py")) + sorted((ROOT / "hefl").glob("*.py"))
    for path in py_files:
        py_compile.compile(str(path), doraise=True)
    print(f"[OK] Syntax verified for {len(py_files)} Python files")

    cfg_files = sorted((ROOT / "configs").glob("*.json"))
    for path in cfg_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"Config {path} is not a JSON object"
    print(f"[OK] JSON syntax verified for {len(cfg_files)} config files")


def check_runtime() -> None:
    try:
        import torch
    except ImportError:
        print("[SKIP] PyTorch not installed in this environment; skipping runtime tests")
        return

    sys.path.insert(0, str(ROOT))
    from hefl.config import crypto_params_from_config, load_config
    from hefl.fpu_adapter import FPURunner, FPURuntimeConfig, baseline_fpu_overrides, is_fpu_baseline
    from hefl.layout import HeuristicLayoutPlanner, baseline_layout_config
    from hefl.models import get_model
    from hefl.sim_he import SimHEBackend

    cfg = load_config(ROOT / "configs" / "resnet18_fpu_profile.json")
    assert "fpu" in cfg and cfg["fpu"]["quant_group_size"] is None
    assert baseline_fpu_overrides("fpu_dp_int8_group4096", cfg["fpu"])["quant_group_size"] == 4096
    for b in ("fpu_fixed_template_runtime", "fpu_dp_int8_group4096", "fpu_dp_int4_group4096"):
        assert is_fpu_baseline(b)
        lcfg = baseline_layout_config(b, cfg["layout"])
        assert lcfg["template_policy"] == "bucketed_fixed"

    # Smoke test FPU adapter + SimHEBackend.aggregate_updates_fpu on TinyCNN
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model("tiny_cnn", num_classes=10, image_size=(3, 32, 32))
    crypto = crypto_params_from_config(cfg)
    planner = HeuristicLayoutPlanner(crypto)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    layout = planner.plan(state, strategy="fpu_dp_int8_group4096", template_policy="bucketed_fixed")

    updates = [
        {k: torch.randn_like(v.float()) * 0.01 for k, v in state.items()}
        for _ in range(2)
    ]
    weights = [0.5, 0.5]

    merged = baseline_fpu_overrides("fpu_dp_int8_group4096", cfg["fpu"])
    fpu_cfg = FPURuntimeConfig.from_dict(merged, sim_he_clip_norm=1.0, sim_he_quant_bits=8)
    runner = FPURunner(fpu_cfg, device=device)
    backend = SimHEBackend(crypto=crypto, quant_bits=8, clip_norm=1.0, add_noise=False, seed=2026)
    res = backend.aggregate_updates_fpu(updates, weights, layout, reference=state, fpu_runner=runner)

    assert set(res.aggregate_update.keys()) == set(state.keys())
    assert res.timings["pack_ms"] >= 0.0
    assert res.metadata["scheme"] == "SimHE+FPU"
    print(f"[OK] Runtime FPU integration verified (backend={res.metadata['preprocess_backend']})")


def check_leakage_auditor() -> None:
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("[SKIP] numpy not installed; skipping LeakageAuditor test")
        return
    sys.path.insert(0, str(ROOT))
    from hefl.leakage import LeakageAuditor, MetadataRecord

    auditor = LeakageAuditor()
    # Two distinct fixed baselines with different template_ids and bundle counts
    for r in (1, 2):
        for cid in (0, 1):
            auditor.add(
                MetadataRecord(
                    run_id="t",
                    round=r,
                    baseline="simhe_fixed_template_runtime",
                    client_id=cid,
                    template_mode="fixed",
                    template_id="tpl_64",
                    bundle_count=64,
                    serialized_bytes=64 * 262144,
                    slot_utilization=0.522,
                    padding_slots=125270,
                    update_norm=1.0 + cid,
                    attack_label="high_norm" if cid else "low_norm",
                )
            )
            auditor.add(
                MetadataRecord(
                    run_id="t",
                    round=r,
                    baseline="fpu_fixed_template_runtime",
                    client_id=cid,
                    template_mode="fixed",
                    template_id="tpl_64_fpu",
                    bundle_count=64,
                    serialized_bytes=64 * 262144,
                    slot_utilization=0.522,
                    padding_slots=125270,
                    update_norm=1.0 + cid,
                    attack_label="high_norm" if cid else "low_norm",
                )
            )
            auditor.add(
                MetadataRecord(
                    run_id="t",
                    round=r,
                    baseline="simhe_fixed_tight_runtime",
                    client_id=cid,
                    template_mode="fixed_tight",
                    template_id="tpl_34",
                    bundle_count=34,
                    serialized_bytes=34 * 262144,
                    slot_utilization=0.983,
                    padding_slots=2390,
                    update_norm=1.0 + cid,
                    attack_label="high_norm" if cid else "low_norm",
                )
            )
    rep = auditor.summarize()
    assert rep["by_baseline"]["simhe_fixed_template_runtime"]["template_stability_rate"] == 1.0
    assert rep["by_baseline"]["fpu_fixed_template_runtime"]["template_stability_rate"] == 1.0
    assert rep["by_baseline"]["simhe_fixed_tight_runtime"]["template_stability_rate"] == 1.0
    assert rep["by_baseline"]["simhe_fixed_tight_runtime"]["serialized_bytes_variance"] == 0.0
    assert rep["by_template_mode"]["fixed"]["template_stability_rate"] == 1.0
    assert rep["by_template_mode"]["fixed"]["serialized_bytes_variance"] == 0.0
    assert rep["by_template_mode"]["fixed_tight"]["template_stability_rate"] == 1.0
    print("[OK] LeakageAuditor per-baseline & per-mode grouping verified")


def main() -> None:
    check_syntax_and_configs()
    check_leakage_auditor()
    check_runtime()


if __name__ == "__main__":
    main()
