"""Shared package bootstrapper mapping hyphenated directories (`spectra-lhi-v2`, `spectra-lhi-v2_2`, `spectra-lhi-v2_6`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def ensure_spectra_v26_packages() -> None:
    v2_6_dir = Path(__file__).resolve().parent
    dl_root = v2_6_dir.parent
    v2_dir = dl_root / "spectra-lhi-v2"
    v2_2_dir = dl_root / "spectra-lhi-v2_2"
    repo_root = dl_root.parent

    for p in (str(repo_root), str(dl_root), str(v2_dir), str(v2_2_dir), str(v2_6_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    for pkg_name, pkg_dir in (
        ("spectra_lhi_v2", v2_dir),
        ("spectra_lhi_v2_2", v2_2_dir),
        ("spectra_lhi_v2_6", v2_6_dir),
    ):
        if pkg_name not in sys.modules and (pkg_dir / "__init__.py").exists():
            spec = importlib.util.spec_from_file_location(
                pkg_name,
                str(pkg_dir / "__init__.py"),
                submodule_search_locations=[str(pkg_dir)],
            )
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[pkg_name] = mod
                spec.loader.exec_module(mod)


ensure_spectra_v26_packages()
