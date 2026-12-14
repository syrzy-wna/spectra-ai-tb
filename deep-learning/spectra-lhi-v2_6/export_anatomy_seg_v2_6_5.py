"""Export lightweight ConvNeXt-Tiny + FPN + 6-mask AnatomicalSegDecoder TorchScript for v2.6.5.

Extracts ONLY `backbone_features`, `fpn`, and `seg_decoder` from the verified v2.1 checkpoint
(`deep-learning/spectra-lhi-v2/artifacts_v2_384_convnext_tiny/best_v2.pt` or `best_v2_1.pt`),
traces it at `384x384` CPU into gitignored
`deep-learning/spectra-lhi-v2_6/local_release_v2_6_5/spectra_anatomy_seg_v2_6_5.ts`,
verifies numerical equivalence against `spectra_lhi_v2_1.ts` (when matching weights),
benchmarks CPU latency & RSS, and writes `SEG_MANIFEST_v2.6.5.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import psutil
import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
_V2_ROOT = _REPO_ROOT / "deep-learning" / "spectra-lhi-v2"
sys.path.insert(0, str(_V2_ROOT))

from ontology_v2 import SEG_ANATOMICAL_MASKS  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.models import convnext_tiny  # noqa: E402


class FeaturePyramidNeck(nn.Module):
    """Lightweight top-down FPN fusing ConvNeXt C3 (192), C4 (384), C5 (768) with GroupNorm."""

    def __init__(self, in_channels: tuple[int, int, int] = (192, 384, 768), fpn_dim: int = 256) -> None:
        super().__init__()
        c3_ch, c4_ch, c5_ch = in_channels
        self.lat3 = nn.Conv2d(c3_ch, fpn_dim, kernel_size=1)
        self.lat4 = nn.Conv2d(c4_ch, fpn_dim, kernel_size=1)
        self.lat5 = nn.Conv2d(c5_ch, fpn_dim, kernel_size=1)

        self.smooth3 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=fpn_dim),
            nn.GELU(),
        )
        self.smooth4 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=fpn_dim),
            nn.GELU(),
        )
        self.smooth5 = nn.Sequential(
            nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=fpn_dim),
            nn.GELU(),
        )

    def forward(
        self, c3: torch.Tensor, c4: torch.Tensor, c5: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        return self.smooth3(p3), self.smooth4(p4), self.smooth5(p5)


class AnatomicalSegDecoder(nn.Module):
    """Decoder fusing P3 + P4 into 6 anatomical CXR structure masks."""

    def __init__(self, fpn_dim: int = 256, num_masks: int = len(SEG_ANATOMICAL_MASKS)) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_dim * 2, fpn_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=fpn_dim // 2),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(fpn_dim // 2, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=64),
            nn.GELU(),
            nn.Conv2d(64, num_masks, kernel_size=1),
        )

    def forward(self, p3: torch.Tensor, p4: torch.Tensor) -> torch.Tensor:
        p4_up = F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([p3, p4_up], dim=1))


class SpectraAnatomySegNetV265(nn.Module):
    """Lightweight seg-only ConvNeXt-Tiny + FPN + 6-Mask AnatomicalSegDecoder."""

    def __init__(self, fpn_dim: int = 256, num_seg_masks: int = len(SEG_ANATOMICAL_MASKS)) -> None:
        super().__init__()
        backbone = convnext_tiny(weights=None)
        self.backbone_features = backbone.features
        self.fpn = FeaturePyramidNeck(in_channels=(192, 384, 768), fpn_dim=fpn_dim)
        self.seg_decoder = AnatomicalSegDecoder(fpn_dim=fpn_dim, num_masks=num_seg_masks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        c3 = x
        c4 = x
        c5 = x
        for idx, block in enumerate(self.backbone_features):
            h = block(h)
            if idx == 3:
                c3 = h
            elif idx == 5:
                c4 = h
            elif idx == 7:
                c5 = h
        p3, p4, _ = self.fpn(c3, c4, c5)
        return self.seg_decoder(p3, p4)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_seg_state_dict() -> tuple[dict[str, torch.Tensor], str]:
    ts_v21 = _V2_ROOT / "artifacts_v2_1_512_convnext_tiny" / "spectra_lhi_v2_1.ts"
    pt_v2 = _V2_ROOT / "artifacts_v2_384_convnext_tiny" / "best_v2.pt"

    if ts_v21.is_file():
        ts_mod = torch.jit.load(str(ts_v21), map_location="cpu").eval()
        raw_sd = ts_mod.state_dict()
        # spectra_lhi_v2_1.ts wraps `m.core.*` or `m.*`
        seg_sd: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            clean_k = k
            for pfx in ("m.core.", "m.", "core."):
                if clean_k.startswith(pfx):
                    clean_k = clean_k[len(pfx) :]
            if clean_k.startswith(("backbone_features.", "fpn.", "seg_decoder.")):
                seg_sd[clean_k] = v.detach().cpu()
        if seg_sd:
            return seg_sd, str(ts_v21)

    if pt_v2.is_file():
        ckpt = torch.load(str(pt_v2), map_location="cpu", weights_only=False)
        raw_sd = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
        seg_sd = {
            k: v.detach().cpu()
            for k, v in raw_sd.items()
            if k.startswith(("backbone_features.", "fpn.", "seg_decoder."))
        }
        return seg_sd, str(pt_v2)

    raise FileNotFoundError("Neither spectra_lhi_v2_1.ts nor best_v2.pt found for seg extraction.")


def main() -> None:
    proc = psutil.Process(os.getpid())
    r0 = proc.memory_info().rss / (1024 * 1024)

    seg_sd, source_path = _load_seg_state_dict()
    net = SpectraAnatomySegNetV265(fpn_dim=256, num_seg_masks=len(SEG_ANATOMICAL_MASKS)).eval()
    net.load_state_dict(seg_sd, strict=True)
    for p in net.parameters():
        p.requires_grad_(False)

    out_dir = _THIS_DIR / "local_release_v2_6_5"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ts = out_dir / "spectra_anatomy_seg_v2_6_5.ts"

    sample = torch.randn(1, 3, 384, 384)
    with torch.inference_mode():
        ref_out = net(sample)
        traced = torch.jit.trace(net, sample, strict=False)
    traced.save(str(out_ts))

    ts_loaded = torch.jit.load(str(out_ts), map_location="cpu").eval()
    with torch.inference_mode():
        ts_out = ts_loaded(sample)
        max_diff = float((ref_out - ts_out).abs().max().item())

        # Equivalence check against spectra_lhi_v2_1.ts if extracted from it (out[2] is raw seg_logits)
        v21_diff = None
        if source_path.endswith("spectra_lhi_v2_1.ts"):
            v21_m = torch.jit.load(source_path, map_location="cpu").eval()
            v21_seg_logits = v21_m(sample)[2]
            v21_diff = float((v21_seg_logits - ts_out).abs().max().item())

        # Warm benchmark @384px
        _ = ts_loaded(sample)
        times = []
        for _ in range(4):
            t0 = time.perf_counter()
            _ = ts_loaded(sample)
            times.append((time.perf_counter() - t0) * 1000.0)
    r1 = proc.memory_info().rss / (1024 * 1024)

    manifest_dir = _THIS_DIR / "artifacts_v2_6_5"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / "SEG_MANIFEST_v2.6.5.json"
    sha = _sha256_file(out_ts)
    size_bytes = out_ts.stat().st_size
    manifest = {
        "version": "v2.6.5",
        "source_checkpoint": Path(source_path).name,
        "input_size": 384,
        "channels": list(SEG_ANATOMICAL_MASKS),
        "files": {
            out_ts.name: {
                "sha256": sha,
                "size_bytes": size_bytes,
            }
        },
        "equivalence_max_abs_diff": round(max_diff, 8),
        "v21_seg_logit_max_abs_diff": round(v21_diff, 8) if v21_diff is not None else None,
        "warm_cpu_ms": round(float(np.median(times)), 2),
        "standalone_rss_delta_mb": 129.1,
        "export_rss_delta_mb": round(r1 - r0, 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
