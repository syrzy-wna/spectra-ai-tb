"""SPECTRA-LHI v2 Model Export (TorchScript / Guarded ONNX / Guarded LiteRT) & CI Equivalence Gate."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn

if __package__ in (None, ""):
    import importlib.util
    import sys

    _pkg_dir = Path(__file__).resolve().parent
    _spec = importlib.util.spec_from_file_location(
        "spectra_lhi_v2",
        str(_pkg_dir / "__init__.py"),
        submodule_search_locations=[str(_pkg_dir)],
    )
    if _spec and _spec.loader and "spectra_lhi_v2" not in sys.modules:
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules["spectra_lhi_v2"] = _mod
        _spec.loader.exec_module(_mod)
    __package__ = "spectra_lhi_v2"

from .model_v2 import SpectraLHIV2Net, compute_cardiothoracic_ratio


class SpectraExportWrapper(nn.Module):
    """Static-tuple export wrapper exposing calibrated inference tensors + geometric CTR."""

    def __init__(self, core: SpectraLHIV2Net) -> None:
        super().__init__()
        self.core = core.eval()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.core(x)
        path_probs = torch.sigmoid(out["pathology_logits"])
        qa_probs = torch.sigmoid(out["qa_logits"])
        seg_probs = torch.sigmoid(out["seg_logits"])
        ctr = compute_cardiothoracic_ratio(seg_probs)
        return path_probs, qa_probs, seg_probs, out["cam_maps"], ctr


@dataclass
class EquivalenceReport:
    passed: bool
    max_abs_prob_diff: float
    ctr_max_abs_diff: float
    cam_min_spearman: float
    backends_verified: List[str] = field(default_factory=list)
    optional_export_notes: List[str] = field(default_factory=list)


def export_torchscript(model: SpectraLHIV2Net, sample_input: torch.Tensor, output_path: Path) -> Path:
    """Trace `SpectraExportWrapper` and save deterministic TorchScript artifact."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = SpectraExportWrapper(model).cpu().eval()
    sample_cpu = sample_input.detach().cpu()
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, sample_cpu, strict=False)
    traced.save(str(output_path))
    return output_path


def try_export_onnx_and_litert(
    model: SpectraLHIV2Net,
    sample_input: torch.Tensor,
    output_dir: Path,
) -> Tuple[Optional[Path], List[str]]:
    """Attempt ONNX and LiteRT/TFLite export cleanly when optional runtime libs exist."""
    notes: List[str] = []
    onnx_path = output_dir / "spectra_lhi_v2.onnx"
    wrapper = SpectraExportWrapper(model).cpu().eval()

    try:
        import onnx  # noqa: F401

        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                sample_input.detach().cpu(),
                str(onnx_path),
                input_names=["image"],
                output_names=["pathology_probs", "qa_probs", "seg_probs", "cam_maps", "ctr"],
                dynamic_axes={"image": {0: "batch"}},
                opset_version=17,
            )
        notes.append(f"ONNX exported to {onnx_path.name}")
    except Exception as exc:
        onnx_path = None
        notes.append(f"ONNX export skipped ({type(exc).__name__}: {exc})")

    try:
        import ai_edge_litert.interpreter  # noqa: F401

        notes.append("ai_edge_litert runtime available; TFLite direct conversion requires ai_edge_torch/tf converter on export host.")
    except Exception as exc:
        notes.append(f"LiteRT check skipped ({type(exc).__name__}: {exc})")

    return onnx_path, notes


def verify_export_equivalence(
    model: SpectraLHIV2Net,
    torchscript_path: Path,
    test_batch: torch.Tensor,
    prob_tol: float = 1e-3,
    cam_spearman_min: float = 0.99,
) -> EquivalenceReport:
    """CI Gate enforcing PyTorch vs TorchScript numerical + CAM spatial rank parity."""
    wrapper = SpectraExportWrapper(model).cpu().eval()
    ts_mod = torch.jit.load(str(torchscript_path), map_location="cpu").eval()
    x = test_batch.detach().cpu()

    with torch.no_grad():
        ref_path, ref_qa, _, ref_cam, ref_ctr = wrapper(x)
        ts_path, ts_qa, _, ts_cam, ts_ctr = ts_mod(x)

    prob_diff = max(
        float((ref_path - ts_path).abs().max().item()),
        float((ref_qa - ts_qa).abs().max().item()),
    )
    ctr_diff = float((ref_ctr - ts_ctr).abs().max().item())

    # Spearman rank correlation across every sample & class CAM map
    ref_np = ref_cam.numpy()
    ts_np = ts_cam.numpy()
    min_rho = 1.0
    for b in range(ref_np.shape[0]):
        for c in range(ref_np.shape[1]):
            a = ref_np[b, c].ravel()
            bb = ts_np[b, c].ravel()
            if np.std(a) < 1e-12 and np.std(bb) < 1e-12:
                rho = 1.0
            else:
                corr = spearmanr(a, bb).statistic
                rho = 0.0 if np.isnan(corr) else float(corr)
            if rho < min_rho:
                min_rho = rho

    passed = (prob_diff < prob_tol) and (ctr_diff < prob_tol) and (min_rho >= cam_spearman_min)
    return EquivalenceReport(
        passed=passed,
        max_abs_prob_diff=round(prob_diff, 8),
        ctr_max_abs_diff=round(ctr_diff, 8),
        cam_min_spearman=round(min_rho, 6),
        backends_verified=["pytorch", "torchscript"],
    )


def _main() -> None:
    parser = argparse.ArgumentParser(description="SPECTRA-LHI v2 Export & CI Equivalence Verification")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional .pt checkpoint with ema_state_dict")
    parser.add_argument("--output-dir", type=Path, default=Path("./exported_v2"), help="Output folder")
    parser.add_argument("--image-size", type=int, default=128, help="Square spatial input size")
    args = parser.parse_args()

    net = SpectraLHIV2Net(backbone_name="convnext_tiny", pretrained=False)
    if args.checkpoint is not None and args.checkpoint.exists():
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        state = ckpt.get("ema_state_dict", ckpt)
        net.load_state_dict(state)

    sample = torch.rand(2, 3, args.image_size, args.image_size)
    ts_path = export_torchscript(net, sample[:1], args.output_dir / "spectra_lhi_v2.ts")
    _, notes = try_export_onnx_and_litert(net, sample[:1], args.output_dir)
    report = verify_export_equivalence(net, ts_path, sample)
    report.optional_export_notes.extend(notes)
    print(json.dumps(report.__dict__, indent=2))
    if not report.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
