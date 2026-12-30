"""Which graphics cards Spirula can use here, and what to tell the user about them."""
from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from d2m.spirula.release import SpirulaUnavailable, program_path, unsupported_reason

# "0   Intel(R) Graphics    integrated     7.8 G uuid:8680...  ok"
_ROW = re.compile(r"^\s*\d+\s+(?P<name>.+?)\s{2,}(?P<kind>\S+)\s+(?P<gb>[\d.]+)\s*G\s+(?P<uuid>uuid:\S+)\s+(?P<status>.+?)\s*$")
_REAL = ("discrete", "integrated")  # a software renderer also answers to Vulkan, hundreds of times too slowly

SMALL_VRAM_GB = 3.5
SMALL_RAM_GB = 7.5


@dataclass(frozen=True)
class Gpu:
    name: str
    kind: str
    memory_gb: float
    uuid: str
    usable: bool
    problem: str | None = None


@dataclass
class SpirulaCheck:
    """``unknown`` is the state before the program was downloaded: only it can say which cards it accepts."""

    level: Literal["ok", "slow", "unsupported", "unknown"]
    message: str
    installed: bool
    gpus: list[Gpu] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_devices(text: str) -> list[Gpu]:
    gpus = []
    for line in text.splitlines():
        row = _ROW.match(line)
        if row:
            problem = None if row["status"] == "ok" else row["status"]
            if problem is None and row["kind"] not in _REAL:
                problem = "not a graphics card, only a slow stand-in for one"
            gpus.append(Gpu(row["name"], row["kind"], float(row["gb"]), row["uuid"], problem is None, problem))
    return gpus


def list_gpus(program: Path) -> list[Gpu]:
    try:
        result = subprocess.run(
            [str(program), "sam", "devices", "--lang", "en"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SpirulaUnavailable(f"Spirula Studio does not start on this computer ({exc}).") from exc
    gpus = parse_devices(result.stdout)
    if not gpus and result.returncode != 0:
        said = (result.stderr or result.stdout).strip().splitlines()
        hint = " Its Linux version is built on Ubuntu 24.04; older systems may lack the libraries it needs." if platform.system() == "Linux" else ""
        raise SpirulaUnavailable(f"Spirula Studio does not start on this computer: {said[-1] if said else 'no reason given'}.{hint}")
    return gpus


def judge(gpus: list[Gpu], ram_gb: float = 0.0) -> SpirulaCheck:
    """What the best card found means for the user."""
    usable = [g for g in gpus if g.usable]
    if not usable:
        found = "; ".join(f"{g.name}: {g.problem}" for g in gpus) or "none was found"
        return SpirulaCheck(
            "unsupported",
            f"This computer cannot train a model: it has no suitable graphics card ({found}). "
            "A card with Vulkan 1.2 is needed. If yours is from the last few years, updating its driver may help.",
            True, gpus,
        )
    apple = platform.system() == "Darwin"
    best = max(usable, key=lambda g: (g.kind == "discrete", g.memory_gb))
    warnings = []
    if best.kind == "integrated" and not apple:
        warnings.append(f"{best.name} is built into the processor, not a separate card, so training will take much longer.")
    elif best.memory_gb < SMALL_VRAM_GB:
        warnings.append(f"{best.name} has only {best.memory_gb:g} GB of memory, so training may stop for lack of it.")
    if 0 < ram_gb < SMALL_RAM_GB:
        warnings.append(f"This computer has only {ram_gb:.0f} GB of memory.")
    if warnings:
        return SpirulaCheck("slow", " ".join(warnings) + " Choose Fast and a short part of the flight.", True, gpus)
    return SpirulaCheck("ok", f"Runs on {best.name}.", True, gpus)


_cached: tuple[str, float, SpirulaCheck] | None = None


def check(ram_gb: float = 0.0) -> SpirulaCheck:
    """The verdict for this computer. The cards are asked for once per run of the server."""
    global _cached
    program = program_path()
    if program is None:
        reason = None if os.environ.get("D2M_SPIRULA") else unsupported_reason()
        if reason:
            return SpirulaCheck("unsupported", reason, False)
        return SpirulaCheck("unknown", "Spirula Studio is downloaded the first time it is used (about 90 MB).", False)
    if _cached and _cached[:2] == (str(program), ram_gb):
        return _cached[2]
    try:
        result = judge(list_gpus(program), ram_gb)
    except SpirulaUnavailable as exc:
        return SpirulaCheck("unsupported", str(exc), True)
    _cached = (str(program), ram_gb, result)
    return result
