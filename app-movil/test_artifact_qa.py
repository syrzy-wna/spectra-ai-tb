"""Regresi QA artifak ECG: CXR bersih tidak diberi amaran; perkakasan sebenar tetap dikesan.
Jalankan: python test_artifact_qa.py  (dari folder app-movil)
"""
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "backend-cnn", "server.py"), encoding="utf-8").read()
start = src.index("def _extract_thorax_roi")
end = src.index("def _generate_annotated_cxr")
ns = {"cv2": cv2, "np": np, "os": os}
exec(src[start:end], ns)


def has_artifact(rgb):
    t, _, _ = ns["_extract_thorax_roi"](rgb)
    c = ns["_clean_radiograph_rgb"](t)
    oh, ow = c.shape[:2]
    b = cv2.resize(c, (max(540, min(880, int(round(ow * 720 / max(1, oh))))), 720), interpolation=cv2.INTER_CUBIC)
    _, _, ya, yd, xs, _, _ = ns["_segment_anatomical_lungs"](b)
    return ns["_assess_cxr_quality_and_artifacts"](b, ya, yd, xs)["has_artifact"]


def load(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)


fails = []
for cls in ("normal", "tb"):
    files = sorted(glob.glob(os.path.join(HERE, "..", "dataset", "test", cls, "*.png")))[:50]
    n = sum(has_artifact(load(p)) for p in files)
    print(f"dataset/test/{cls}: {n}/{len(files)} flagged")
    if n:
        fails.append(cls)

hw_dir = os.path.join(HERE, "..", "deep-learning", "spectra-lhi-v2", "raw_datasets", "nih14_subset", "images")
for fn in ("00000013_000.jpg", "00000013_033.jpg", "00000032_039.jpg"):
    p = os.path.join(hw_dir, fn)
    if os.path.exists(p):
        ok = has_artifact(load(p))
        print(f"hardware {fn}: flagged={ok}")
        if not ok:
            fails.append(fn)

print("LULUS" if not fails else f"GAGAL: {fails}")
sys.exit(1 if fails else 0)
