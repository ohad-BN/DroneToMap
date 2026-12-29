"""Where the C++/CUDA engine is. Apart from native_engine, so that the server can ask without loading the trainer."""
from __future__ import annotations

import os
from pathlib import Path


def engine_path() -> Path:
    """The engine built by native/build.ps1; D2M_NATIVE_BUILD overrides the build directory."""
    return Path(os.environ.get("D2M_NATIVE_BUILD", r"C:\d2m_cache\native_build")) / "bin" / "d2m.exe"
