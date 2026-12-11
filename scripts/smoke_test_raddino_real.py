"""Real-weights CPU smoke test for SPECTRA-LHI v2.6 (microsoft/rad-dino + All-Linear LoRA).

Downloads `microsoft/rad-dino` into the gitignored local cache (`deep-learning/spectra-lhi-v2_6/hf_cache`),
verifies 1 forward + backward pass on `[1, 3, 518, 518]`, verifies trainable LoRA params, frozen base
weights, `[1, 37, 37]` spatial attention map, and LoRA `merge_and_unload` parity (`max abs diff < 1e-4`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
DL_ROOT = REPO_ROOT / "deep-learning"
V2_6_DIR = DL_ROOT / "spectra-lhi-v2_6"
BACKEND_CNN = REPO_ROOT / "app-movil" / "backend-cnn"
APP_MOVIL = REPO_ROOT / "app-movil"

# Enforce gitignored HF cache & disable rustls-xet (uses standard HTTPS/certifi reliably on Windows)
HF_CACHE = V2_6_DIR / "hf_cache"
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_DISABLE_XET"] = "1"

for _p in (str(V2_6_DIR), str(DL_ROOT), str(BACKEND_CNN), str(APP_MOVIL)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _bootstrap_v2_6 as _v26_boot  # noqa: F401, E402
import torch  # noqa: E402
from spectra_lhi_v2_6.model_raddino_v2_6 import (  # noqa: E402
    SpectraRadDinoV26Net,
    load_merged_inference_checkpoint,
)


def main() -> None:
    net = SpectraRadDinoV26Net(
        model_id="microsoft/rad-dino",
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        head_dropout=0.2,
        grad_checkpointing=True,
    )
    summary = net.parameter_summary()
    assert summary["backbone_trainable_lora_params"] > 0
    assert summary["lora_modules_count"] > 0

    for name, p in net.backbone.named_parameters():
        if "lora_" in name:
            assert p.requires_grad, f"LoRA param unexpectedly frozen: {name}"
        else:
            assert not p.requires_grad, f"Base RAD-DINO weight unexpectedly trainable: {name}"

    x = torch.randn(1, 3, 518, 518)
    net.train()
    out = net(x)
    assert tuple(out["pathology_logits"].shape) == (1, 17), f"Unexpected logits shape: {out['pathology_logits'].shape}"
    assert tuple(out["patch_attention_map"].shape) == (1, 37, 37), f"Unexpected attn shape: {out['patch_attention_map'].shape}"

    loss = out["pathology_logits"].pow(2).mean()
    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for n, p in net.backbone.named_parameters() if "lora_" in n and p.grad is not None]
    assert grad_norms and max(grad_norms) > 0.0, "Zero gradients flowed to LoRA weights!"

    with tempfile.TemporaryDirectory() as tmp:
        merged_pt = Path(tmp) / "smoke_merged_v2_6.pt"
        net.merge_and_export_inference_checkpoint(merged_pt)
        merged = load_merged_inference_checkpoint(merged_pt, map_location="cpu")

        net.eval()
        with torch.no_grad():
            o1 = net(x)
            o2 = merged(x)
        max_diff_logits = float((o1["pathology_logits"] - o2["pathology_logits"]).abs().max().item())
        max_diff_attn = float((o1["patch_attention_map"] - o2["patch_attention_map"]).abs().max().item())
        assert max_diff_logits < 1e-4, f"Merged logit diff too large: {max_diff_logits}"
        assert max_diff_attn < 1e-4, f"Merged attn diff too large: {max_diff_attn}"

    print(
        json.dumps(
            {
                "status": "PASS",
                "model_id": "microsoft/rad-dino",
                "parameter_summary": summary,
                "logits_shape": list(out["pathology_logits"].shape),
                "patch_attention_shape": list(out["patch_attention_map"].shape),
                "max_abs_logit_diff_after_merge": round(max_diff_logits, 8),
                "max_abs_attn_diff_after_merge": round(max_diff_attn, 8),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
