"""Where the C++/CUDA engine is. Apart from native_engine, so that the server can ask without loading the trainer."""
from __future__ import annotations

import os
from pathlib import Path

from d2m.config import default_cache_dir


def engine_path() -> Path:
    """The engine built by native/build.ps1; D2M_NATIVE_BUILD overrides the build directory."""
    build = Path(os.environ.get("D2M_NATIVE_BUILD") or default_cache_dir() / "native_build")
    return build / "bin" / ("d2m.exe" if os.name == "nt" else "d2m")
