"""Package SPECTRA-LHI v2 + v2.1 Colab Pro L4 Kit without modifying v2 production kit."""

from __future__ import annotations

from pathlib import Path
import zipfile

V2_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = V2_ROOT / "colab_bundle"
OUT_ZIP = BUNDLE_DIR / "spectra_lhi_v2_1_colab_kit.zip"

V2_CORE_FILES = [
    "__init__.py",
    "calibrate_bayes.py",
    "dataset_curate.py",
    "dicom_windowing_and_cr_restore.py",
    "export_verify.py",
    "losses_v2.py",
    "model_v2.py",
    "ontology_v2.py",
    "prepare_real_dataset.py",
    "requirements.txt",
    "train_real_v2.py",
    "artifacts_v2_384_convnext_tiny/training_report_v2.json",
    "artifacts_v2_384_convnext_tiny/calibrator_v2.npz",
    "tests/test_pipeline_v2.py",
    "tests/test_pipeline_v2_1.py",
]

V2_1_FILES = [
    "v2_1/__init__.py",
    "v2_1/losses_v2_1.py",
    "v2_1/model_v2_1.py",
    "v2_1/augment_v2_1.py",
    "v2_1/prepare_dataset_v2_1.py",
    "v2_1/train_v2_1.py",
    "v2_1/evaluate_v2_1_gate.py",
    "v2_1/build_colab_kit_v2_1.py",
    "v2_1/SPECTRA_LHI_v2_1_Colab_L4.ipynb",
]


def build_kit(out_zip: Path = OUT_ZIP) -> Path:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in V2_CORE_FILES + V2_1_FILES:
            src = V2_ROOT / rel
            if not src.exists():
                raise FileNotFoundError(f"Missing kit file: {src}")
            zf.write(src, arcname=rel)
    return out_zip


if __name__ == "__main__":
    p = build_kit()
    print(f"[OK] Built v2.1 Colab kit -> {p} ({p.stat().st_size} bytes)")
