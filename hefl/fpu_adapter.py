"""Adapter integrating the FPU (Fused Private Update) v0.2.0 GPU operator into hefl-runtime.

Supports:
- Native BF16 / FP16 / FP32 input flattening without unnecessary FP32 copies
- Persistent FPUWorkspace reuse (zero per-client allocation overhead)
- Full-dynamic CUDA Graph capture and replay (zero CPU-GPU sync)
- Online single-pass per-group quantization (quant_group_size in {1024, 2048, 4096})
- Physical INT4 (packed uint8), INT8, INT16, and float32 CKKS slot outputs
- Hardware SFU 64-bit collision-free Philox-4x32 DP noise (rng_rounds in {7, 10})
- Graceful fallback to fpu.fused_private_update_ref or pure PyTorch on CPU-only hosts
"""

from __future__ import annotations

import os
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch

from .types import LayoutPlan


def _resolve_torch_dtype(name: Optional[str]) -> torch.dtype:
    key = (name or "float32").strip().lower()
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported FPU input_dtype={name!r}; choose from float32, bfloat16, float16")
    return mapping[key]


def discover_fpu_module(fpu_repo_path: Optional[str | Path] = None) -> Optional[Any]:
    """Import the `fpu` package, searching env/sibling paths if not pip-installed."""
    try:
        import fpu  # type: ignore

        return fpu
    except ImportError:
        pass

    candidates = []
    if fpu_repo_path:
        candidates.append(Path(fpu_repo_path).expanduser().resolve())
    env_path = os.environ.get("FPU_REPO_PATH")
    if env_path:
        candidates.append(Path(env_path).expanduser().resolve())

    repo_parent = Path(__file__).resolve().parent.parent.parent
    for sibling in ("-FPU", "FPU", "fpu"):
        candidates.append(repo_parent / sibling)

    for cand in candidates:
        if (cand / "fpu" / "__init__.py").exists():
            cand_str = str(cand)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            try:
                import fpu  # type: ignore

                return fpu
            except ImportError:
                continue
    return None


@dataclass
class FPURuntimeConfig:
    """Configuration for executing FPU v0.2.0 inside hefl-runtime."""

    enabled: bool = False
    backend: str = "auto"  # "auto" | "triton_v2" | "ref" | "torch"
    input_dtype: str = "float32"  # "float32" | "bfloat16" | "float16"
    clip_norm: Optional[float] = None
    # "clip_then_weight" (standard DP-SGD: clip Δ_i to C then scale by w_i) or
    # "weight_then_clip" (matches legacy SimHEBackend: scale by w_i then clip ||w_i Δ_i||_2 <= C)
    clip_order: str = "clip_then_weight"
    noise_multiplier: float = 0.0
    quant_bits: Optional[int] = None
    quant_group_size: Optional[int] = None  # None | 1024 | 2048 | 4096
    physical_quantized_output: bool = True
    stateless_noise: bool = True
    rng_rounds: int = 10  # 10 (Philox-4x32-10) or 7 (Philox-4x32-7)
    use_cuda_graph: bool = False
    chunk_size: Optional[int] = None
    pack_block_size: int = 1024
    keep_on_gpu: bool = True
    sync_metadata: bool = True
    fpu_repo_path: Optional[str] = None

    @classmethod
    def from_dict(
        cls,
        raw: Optional[Dict[str, Any]],
        *,
        sim_he_clip_norm: Optional[float] = None,
        sim_he_quant_bits: int = 0,
    ) -> "FPURuntimeConfig":
        cfg = dict(raw or {})
        clip_norm = cfg.get("clip_norm", sim_he_clip_norm)
        clip_order = str(cfg.get("clip_order", "clip_then_weight")).strip().lower()
        if clip_order not in ("clip_then_weight", "weight_then_clip"):
            raise ValueError(f"Unsupported clip_order={clip_order!r}; choose 'clip_then_weight' or 'weight_then_clip'")
        quant_bits = cfg.get("quant_bits")
        if quant_bits is None:
            quant_bits = int(sim_he_quant_bits or 0)
        else:
            quant_bits = int(quant_bits)
        qgs = cfg.get("quant_group_size")
        if qgs is not None:
            qgs = int(qgs)
            if qgs <= 0:
                qgs = None
        chunk_size = cfg.get("chunk_size")
        if chunk_size is not None:
            chunk_size = int(chunk_size)
            if chunk_size <= 0:
                chunk_size = None
        return cls(
            enabled=bool(cfg.get("enabled", False)),
            backend=str(cfg.get("backend", "auto")).lower(),
            input_dtype=str(cfg.get("input_dtype", "float32")).lower(),
            clip_norm=float(clip_norm) if clip_norm is not None else None,
            clip_order=clip_order,
            noise_multiplier=float(cfg.get("noise_multiplier", 0.0) or 0.0),
            quant_bits=quant_bits,
            quant_group_size=qgs,
            physical_quantized_output=bool(cfg.get("physical_quantized_output", True)),
            stateless_noise=bool(cfg.get("stateless_noise", True)),
            rng_rounds=int(cfg.get("rng_rounds", 10)),
            use_cuda_graph=bool(cfg.get("use_cuda_graph", False)),
            chunk_size=chunk_size,
            pack_block_size=int(cfg.get("pack_block_size", 1024)),
            keep_on_gpu=bool(cfg.get("keep_on_gpu", True)),
            sync_metadata=bool(cfg.get("sync_metadata", True)),
            fpu_repo_path=cfg.get("fpu_repo_path"),
        )


def baseline_fpu_overrides(baseline: str, base_fpu_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return effective FPU config dict for a given baseline name."""
    cfg = dict(base_fpu_cfg or {})
    name = baseline.lower()
    if name in {
        "fpu_fixed_template_runtime",
        "fpu_fixed_tight_runtime",
        "simhe_fpu_fixed_template",
        "fpu_triton_v2",
    }:
        cfg["enabled"] = True
        cfg.setdefault("backend", "auto")
    elif name in {"fpu_int8_group4096", "fpu_dp_int8_group4096"}:
        cfg["enabled"] = True
        cfg.setdefault("backend", "auto")
        cfg["quant_bits"] = 8
        cfg["quant_group_size"] = 4096
        cfg["physical_quantized_output"] = True
        if name == "fpu_dp_int8_group4096" and not cfg.get("noise_multiplier"):
            cfg["noise_multiplier"] = 0.1
    elif name in {"fpu_int4_group4096", "fpu_dp_int4_group4096"}:
        cfg["enabled"] = True
        cfg.setdefault("backend", "auto")
        cfg["quant_bits"] = 4
        cfg["quant_group_size"] = 4096
        cfg["physical_quantized_output"] = True
        if name == "fpu_dp_int4_group4096" and not cfg.get("noise_multiplier"):
            cfg["noise_multiplier"] = 0.1
    return cfg


def is_fpu_baseline(baseline: str) -> bool:
    return baseline.lower() in {
        "fpu_fixed_template_runtime",
        "fpu_fixed_tight_runtime",
        "simhe_fpu_fixed_template",
        "fpu_triton_v2",
        "fpu_int8_group4096",
        "fpu_dp_int8_group4096",
        "fpu_int4_group4096",
        "fpu_dp_int4_group4096",
    }


def _unpack_int4_fallback(packed: torch.Tensor) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = ((packed >> 4) & 0x0F).to(torch.int8)
    hi = torch.where(hi >= 8, hi - 16, hi)
    out_shape = list(packed.shape[:-1]) + [packed.shape[-1] * 2]
    return torch.stack((lo, hi), dim=-1).reshape(*out_shape)


def dequantize_fpu_slots(
    packed_slots: torch.Tensor,
    metadata: Dict[str, Any],
    quant_bits: int,
    fpu_mod: Optional[Any] = None,
) -> torch.Tensor:
    """Convert any FPU packed_slots output (FP32 / INT16 / INT8 / packed INT4) to float32 [bundles, slots]."""
    if packed_slots.dtype == torch.float32:
        return packed_slots

    group_size = metadata.get("quant_group_size")
    group_scales = metadata.get("group_scales")
    if group_size and group_scales is not None:
        if fpu_mod is not None and getattr(fpu_mod, "dequantize_group_slots", None) is not None:
            return fpu_mod.dequantize_group_slots(
                packed_slots,
                group_scales,
                int(group_size),
                quant_bits=quant_bits,
            )
        if quant_bits == 4 and packed_slots.dtype == torch.uint8:
            q = _unpack_int4_fallback(packed_slots).float()
        else:
            q = packed_slots.float()
        flat = q.reshape(-1)
        n = flat.numel()
        scales_flat = group_scales.reshape(-1).to(device=flat.device, dtype=torch.float32)
        num_groups = (n + int(group_size) - 1) // int(group_size)
        expanded = scales_flat[:num_groups].repeat_interleave(int(group_size))[:n]
        return (flat * expanded).reshape(q.shape)

    chunk_scales = metadata.get("chunk_quant_scales")
    chunk_size = metadata.get("chunk_size")
    if chunk_scales and chunk_size:
        scales_tensor = torch.tensor(chunk_scales, device=packed_slots.device, dtype=torch.float32)
        if fpu_mod is not None and getattr(fpu_mod, "dequantize_group_slots", None) is not None:
            return fpu_mod.dequantize_group_slots(
                packed_slots,
                scales_tensor,
                int(chunk_size),
                quant_bits=quant_bits,
            )

    if quant_bits == 4 and packed_slots.dtype == torch.uint8:
        unpack_fn = getattr(fpu_mod, "unpack_int4_slots", None) if fpu_mod is not None else None
        q = (unpack_fn(packed_slots) if unpack_fn is not None else _unpack_int4_fallback(packed_slots)).float()
    else:
        q = packed_slots.float()

    stats_tensor = metadata.get("stats_tensor")
    if stats_tensor is not None:
        # Device-side stats_buf[3] = quant_scale (abs_max / qmax), stats_buf[5] = quant_active
        scale = stats_tensor[3].to(device=q.device, dtype=torch.float32)
        return q * scale

    quant_scale = float(metadata.get("quant_scale", 1.0) or 1.0)
    return q * quant_scale


@dataclass
class FPURunResult:
    """Single-client FPU execution result with separated prep vs kernel timing."""

    packed_slots: torch.Tensor
    float_slots: torch.Tensor
    flatten_h2d_ms: float
    kernel_ms: float
    dequant_ms: float
    output_bytes: int
    hbm_bytes: int
    effective_hbm_gbps: float
    backend: str
    metadata: Dict[str, Any]


class _CapturedGraphEntry:
    def __init__(
        self,
        graph: Any,
        static_flat: torch.Tensor,
        packed_out: torch.Tensor,
        group_scales_out: Optional[torch.Tensor],
        output_template: Any,
    ) -> None:
        self.graph = graph
        self.static_flat = static_flat
        self.packed_out = packed_out
        self.group_scales_out = group_scales_out
        self.output_template = output_template


class FPURunner:
    """Stateful FPU v0.2.0 runner that reuses FPUWorkspace and optional CUDA Graphs across clients/rounds."""

    def __init__(
        self,
        config: FPURuntimeConfig,
        device: Optional[torch.device] = None,
        max_cached_graphs: int = 8,
    ) -> None:
        self.config = config
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fpu_mod = discover_fpu_module(config.fpu_repo_path)
        self.workspace = None
        self._graph_cache: OrderedDict[Tuple[Any, ...], _CapturedGraphEntry] = OrderedDict()
        self._max_cached_graphs = max(1, int(max_cached_graphs))
        self.resolved_backend = self._resolve_backend()

        if self.resolved_backend == "triton_v2" and self.fpu_mod is not None and self.fpu_mod.FPUWorkspace is not None:
            self.workspace = self.fpu_mod.FPUWorkspace(self.device)

    def _resolve_backend(self) -> str:
        req = self.config.backend
        has_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        has_triton_v2 = (
            self.fpu_mod is not None
            and bool(getattr(self.fpu_mod, "_HAS_TRITON", False))
            and getattr(self.fpu_mod, "fused_private_update_triton_v2", None) is not None
        )
        has_ref = self.fpu_mod is not None and getattr(self.fpu_mod, "fused_private_update_ref", None) is not None

        if req == "triton_v2":
            if has_cuda and has_triton_v2:
                return "triton_v2"
            if has_ref:
                return "ref"
            return "torch_fallback"
        if req == "ref":
            return "ref" if has_ref else "torch_fallback"
        if req == "torch":
            return "torch_fallback"
        # "auto"
        if has_cuda and has_triton_v2:
            return "triton_v2"
        if has_ref:
            return "ref"
        return "torch_fallback"

    def _build_fpu_config(self, client_weight: float, noise_seed: Optional[int]) -> Any:
        assert self.fpu_mod is not None
        quant_bits = int(self.config.quant_bits or 0)
        use_phys = bool(self.config.physical_quantized_output) and quant_bits in (4, 8, 16)
        qgs = self.config.quant_group_size if quant_bits > 0 else None
        # When clip_norm is None (clipping disabled in SimHE config), skip clipping via fixed_clip_scale=1.0
        if self.config.clip_norm is None:
            clip_norm = 1.0
            fixed_clip_scale = 1.0
        else:
            raw_clip = float(self.config.clip_norm)
            if self.config.clip_order == "weight_then_clip" and abs(float(client_weight)) > 0.0:
                clip_norm = raw_clip / abs(float(client_weight))
            else:
                clip_norm = raw_clip
            fixed_clip_scale = None
        use_stateless = bool(self.config.stateless_noise) and self.resolved_backend == "triton_v2"
        seed = int(noise_seed) if noise_seed is not None else 2026
        # When weight_then_clip shifts clip_norm to C/|w|, preserve DP noise_std = noise_multiplier * C
        eff_noise_mult = float(self.config.noise_multiplier)
        if (
            self.config.clip_norm is not None
            and self.config.clip_order == "weight_then_clip"
            and abs(float(client_weight)) > 0.0
            and eff_noise_mult > 0.0
        ):
            eff_noise_mult = eff_noise_mult * abs(float(client_weight))
        return self.fpu_mod.FusedUpdateConfig(
            clip_norm=clip_norm,
            noise_multiplier=eff_noise_mult,
            quant_bits=quant_bits,
            physical_quantized_output=use_phys,
            client_weight=float(client_weight),
            noise_seed=seed if (eff_noise_mult > 0 or use_stateless) else None,
            stateless_noise=use_stateless,
            rng_rounds=int(self.config.rng_rounds),
            fixed_clip_scale=fixed_clip_scale,
            quant_group_size=qgs,
            chunk_size=self.config.chunk_size,
            pack_block_size=int(self.config.pack_block_size),
        )

    def _flatten_to_device(
        self,
        update: Union[Dict[str, torch.Tensor], torch.Tensor],
        target_device: torch.device,
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(update, torch.Tensor):
            t = update.detach().reshape(-1)
            if t.device != target_device or t.dtype != target_dtype:
                t = t.to(device=target_device, dtype=target_dtype, non_blocking=(target_device.type == "cuda"))
            return t.contiguous()
        parts = []
        for tensor in update.values():
            t = tensor.detach().reshape(-1)
            if t.device != target_device or t.dtype != target_dtype:
                t = t.to(device=target_device, dtype=target_dtype, non_blocking=(target_device.type == "cuda"))
            parts.append(t)
        if not parts:
            return torch.empty(0, dtype=target_dtype, device=target_device)
        return torch.cat(parts)

    def _run_triton_v2(
        self,
        flat: torch.Tensor,
        fpu_cfg: Any,
        layout: LayoutPlan,
    ) -> Tuple[Any, float, str]:
        assert self.fpu_mod is not None
        fn = self.fpu_mod.fused_private_update_triton_v2
        total_slots = layout.bundle_count * layout.slot_capacity
        quant_bits = int(fpu_cfg.quant_bits)
        use_phys = bool(fpu_cfg.physical_quantized_output)

        if use_phys and quant_bits == 4:
            out_shape = (layout.bundle_count, layout.slot_capacity // 2)
            out_dtype = torch.uint8
        elif use_phys and quant_bits == 8:
            out_shape = (layout.bundle_count, layout.slot_capacity)
            out_dtype = torch.int8
        elif use_phys and quant_bits == 16:
            out_shape = (layout.bundle_count, layout.slot_capacity)
            out_dtype = torch.int16
        else:
            out_shape = (layout.bundle_count, layout.slot_capacity)
            out_dtype = torch.float32

        qgs = fpu_cfg.quant_group_size
        num_groups = (total_slots + qgs - 1) // qgs if qgs else 0

        if self.config.use_cuda_graph and flat.numel() > 0:
            key = (
                flat.numel(),
                layout.bundle_count,
                layout.slot_capacity,
                str(flat.dtype),
                round(float(fpu_cfg.client_weight), 12),
                fpu_cfg.noise_seed,
                fpu_cfg.clip_norm,
                fpu_cfg.fixed_clip_scale,
                fpu_cfg.noise_multiplier,
                quant_bits,
                qgs,
                use_phys,
                fpu_cfg.rng_rounds,
                fpu_cfg.chunk_size,
                fpu_cfg.pack_block_size,
            )
            entry = self._graph_cache.get(key)
            if entry is None:
                static_flat = torch.empty_like(flat)
                static_flat.copy_(flat)
                packed_out = torch.empty(out_shape, dtype=out_dtype, device=self.device)
                gs_out = torch.empty(num_groups, dtype=torch.float32, device=self.device) if num_groups > 0 else None

                # Warmup on side stream before CUDA Graph capture
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        template_out = fn(
                            static_flat,
                            fpu_cfg,
                            bundle_count=layout.bundle_count,
                            slot_capacity=layout.slot_capacity,
                            measure_time=False,
                            packed_out=packed_out,
                            workspace=self.workspace,
                            group_scales_out=gs_out,
                            sync_metadata=False,
                        )
                torch.cuda.current_stream(self.device).wait_stream(stream)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    template_out = fn(
                        static_flat,
                        fpu_cfg,
                        bundle_count=layout.bundle_count,
                        slot_capacity=layout.slot_capacity,
                        measure_time=False,
                        packed_out=packed_out,
                        workspace=self.workspace,
                        group_scales_out=gs_out,
                        sync_metadata=False,
                    )
                entry = _CapturedGraphEntry(graph, static_flat, packed_out, gs_out, template_out)
                self._graph_cache[key] = entry
                if len(self._graph_cache) > self._max_cached_graphs:
                    self._graph_cache.popitem(last=False)
            else:
                self._graph_cache.move_to_end(key)
                entry.static_flat.copy_(flat)

            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()
            entry.graph.replay()
            ev_end.record()
            torch.cuda.synchronize(self.device)
            kernel_ms = float(ev_start.elapsed_time(ev_end))
            return entry.output_template, kernel_ms, "triton_v2_cuda_graph"

        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        out = fn(
            flat,
            fpu_cfg,
            bundle_count=layout.bundle_count,
            slot_capacity=layout.slot_capacity,
            measure_time=False,
            workspace=self.workspace,
            sync_metadata=self.config.sync_metadata,
        )
        ev_end.record()
        torch.cuda.synchronize(self.device)
        kernel_ms = float(ev_start.elapsed_time(ev_end))
        return out, kernel_ms, "triton_v2"

    def _run_torch_fallback(
        self,
        update: Union[Dict[str, torch.Tensor], torch.Tensor],
        client_weight: float,
        layout: LayoutPlan,
        noise_seed: Optional[int],
    ) -> Tuple[torch.Tensor, float, Dict[str, Any]]:
        """Pure-PyTorch fallback matching FPU v0.2.0 semantics (works on CPU-only machines)."""
        t0 = time.perf_counter()
        target_dev = self.device
        flat = self._flatten_to_device(update, target_dev, torch.float32)
        num_params = flat.numel()
        l2_norm = float(torch.linalg.vector_norm(flat).item()) if num_params > 0 else 0.0
        if self.config.clip_norm is not None and l2_norm > 0.0:
            eff_clip = float(self.config.clip_norm)
            if self.config.clip_order == "weight_then_clip" and abs(float(client_weight)) > 0.0:
                eff_clip = eff_clip / abs(float(client_weight))
            clip_scale = min(1.0, eff_clip / (l2_norm + 1e-8))
        else:
            clip_scale = 1.0
        x = flat * (clip_scale * float(client_weight))

        noise_std = 0.0
        if self.config.noise_multiplier > 0.0:
            base_clip = float(self.config.clip_norm) if self.config.clip_norm is not None else 1.0
            noise_std = float(self.config.noise_multiplier) * base_clip
            gen = torch.Generator(device=target_dev)
            gen.manual_seed(int(noise_seed if noise_seed is not None else 2026))
            x = x + torch.randn(x.shape, generator=gen, device=target_dev, dtype=torch.float32) * noise_std

        quant_bits = int(self.config.quant_bits or 0)
        qgs = self.config.quant_group_size if quant_bits > 0 else None
        total_slots = layout.bundle_count * layout.slot_capacity
        padded = torch.zeros(total_slots, dtype=torch.float32, device=target_dev)
        if num_params > 0:
            padded[:num_params] = x

        if quant_bits > 0:
            qmin = -(2 ** (quant_bits - 1))
            qmax = (2 ** (quant_bits - 1)) - 1
            if qgs:
                pad_groups = ((total_slots + qgs - 1) // qgs) * qgs
                work = padded
                if pad_groups > total_slots:
                    work = torch.zeros(pad_groups, dtype=torch.float32, device=target_dev)
                    work[:total_slots] = padded
                grouped = work.reshape(-1, qgs)
                abs_max = grouped.abs().amax(dim=1, keepdim=True)
                has_range = abs_max > 1e-8
                scale = torch.where(has_range, abs_max / float(qmax), torch.ones_like(abs_max))
                q = torch.round(grouped / scale).clamp(qmin, qmax)
                padded = torch.where(has_range, q * scale, torch.zeros_like(grouped)).reshape(-1)[:total_slots]
            else:
                abs_max = float(padded.abs().max().item()) if total_slots > 0 else 0.0
                if abs_max > 1e-8:
                    scale = abs_max / float(qmax)
                    padded = torch.round(padded / scale).clamp(qmin, qmax) * scale

        packed = padded.reshape(layout.bundle_count, layout.slot_capacity)
        if target_dev.type == "cuda":
            torch.cuda.synchronize(target_dev)
        kernel_ms = (time.perf_counter() - t0) * 1000.0
        logical_bytes = (num_params * quant_bits + 7) // 8 if quant_bits > 0 else total_slots * 4
        meta = {
            "l2_norm": l2_norm,
            "clip_scale": clip_scale,
            "noise_std": noise_std,
            "output_bytes": logical_bytes if self.config.physical_quantized_output and quant_bits in (4, 8, 16) else total_slots * 4,
            "hbm_bytes": num_params * 4 * 2 + total_slots * 4,
            "quant_group_size": qgs,
        }
        return packed, kernel_ms, meta

    def run(
        self,
        update: Union[Dict[str, torch.Tensor], torch.Tensor],
        client_weight: float,
        layout: LayoutPlan,
        noise_seed: Optional[int] = None,
    ) -> FPURunResult:
        """Execute FPU preprocessing + slot packing for a single client update."""
        if self.resolved_backend == "triton_v2":
            target_dtype = _resolve_torch_dtype(self.config.input_dtype)
            t_prep = time.perf_counter()
            flat = self._flatten_to_device(update, self.device, target_dtype)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            flatten_h2d_ms = (time.perf_counter() - t_prep) * 1000.0

            fpu_cfg = self._build_fpu_config(client_weight=client_weight, noise_seed=noise_seed)
            out, kernel_ms, backend_name = self._run_triton_v2(flat, fpu_cfg, layout)

            t_deq = time.perf_counter()
            float_slots = dequantize_fpu_slots(
                out.packed_slots,
                out.metadata,
                quant_bits=int(fpu_cfg.quant_bits),
                fpu_mod=self.fpu_mod,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            dequant_ms = (time.perf_counter() - t_deq) * 1000.0

            hbm_bytes = int(out.metadata.get("hbm_bytes", 0) or 0)
            output_bytes = int(out.metadata.get("output_bytes", out.packed_slots.numel() * out.packed_slots.element_size()))
            hbm_gbps = (hbm_bytes / 1e9) / (kernel_ms / 1e3) if (hbm_bytes > 0 and kernel_ms > 0) else 0.0
            return FPURunResult(
                packed_slots=out.packed_slots,
                float_slots=float_slots,
                flatten_h2d_ms=flatten_h2d_ms,
                kernel_ms=kernel_ms,
                dequant_ms=dequant_ms,
                output_bytes=output_bytes,
                hbm_bytes=hbm_bytes,
                effective_hbm_gbps=hbm_gbps,
                backend=backend_name,
                metadata=out.metadata,
            )

        if self.resolved_backend == "ref" and self.fpu_mod is not None:
            # fused_private_update_ref takes a state_dict and supports global quantization
            # If quant_group_size is requested (v0.2.0 extension), use our exact group-aware fallback.
            if self.config.quant_group_size:
                packed, kernel_ms, meta = self._run_torch_fallback(update, client_weight, layout, noise_seed)
                hbm_bytes = int(meta["hbm_bytes"])
                hbm_gbps = (hbm_bytes / 1e9) / (kernel_ms / 1e3) if kernel_ms > 0 else 0.0
                return FPURunResult(
                    packed_slots=packed,
                    float_slots=packed,
                    flatten_h2d_ms=0.0,
                    kernel_ms=kernel_ms,
                    dequant_ms=0.0,
                    output_bytes=int(meta["output_bytes"]),
                    hbm_bytes=hbm_bytes,
                    effective_hbm_gbps=hbm_gbps,
                    backend="torch_group_ref",
                    metadata=meta,
                )
            fpu_cfg = self._build_fpu_config(client_weight=client_weight, noise_seed=noise_seed)
            fpu_cfg.physical_quantized_output = False
            fpu_cfg.stateless_noise = False
            state = update if isinstance(update, dict) else {"flat": update}
            t0 = time.perf_counter()
            out = self.fpu_mod.fused_private_update_ref(
                state,
                fpu_cfg,
                bundle_count=layout.bundle_count,
                slot_capacity=layout.slot_capacity,
                device=self.device,
                measure_time=False,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            kernel_ms = (time.perf_counter() - t0) * 1000.0
            output_bytes = int(out.metadata.get("output_bytes", out.packed_slots.numel() * 4))
            hbm_bytes = int(out.metadata.get("hbm_bytes", output_bytes * 2))
            hbm_gbps = (hbm_bytes / 1e9) / (kernel_ms / 1e3) if kernel_ms > 0 else 0.0
            return FPURunResult(
                packed_slots=out.packed_slots,
                float_slots=out.packed_slots.float(),
                flatten_h2d_ms=0.0,
                kernel_ms=kernel_ms,
                dequant_ms=0.0,
                output_bytes=output_bytes,
                hbm_bytes=hbm_bytes,
                effective_hbm_gbps=hbm_gbps,
                backend="fpu_ref",
                metadata=out.metadata,
            )

        packed, kernel_ms, meta = self._run_torch_fallback(update, client_weight, layout, noise_seed)
        hbm_bytes = int(meta["hbm_bytes"])
        hbm_gbps = (hbm_bytes / 1e9) / (kernel_ms / 1e3) if kernel_ms > 0 else 0.0
        return FPURunResult(
            packed_slots=packed,
            float_slots=packed,
            flatten_h2d_ms=0.0,
            kernel_ms=kernel_ms,
            dequant_ms=0.0,
            output_bytes=int(meta["output_bytes"]),
            hbm_bytes=hbm_bytes,
            effective_hbm_gbps=hbm_gbps,
            backend="torch_fallback",
            metadata=meta,
        )
