"""Path safety, extension validation, and strict JSON hygiene helpers (M7)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi.responses import JSONResponse

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")


class PathSecurityError(ValueError):
    """Raised when a user-supplied filename or relative path violates safety rules."""


def sanitize_filename(filename: str) -> str:
    """Validate a single filename segment strictly without silently stripping traversal."""
    if not isinstance(filename, str) or not filename:
        raise PathSecurityError("Filename must be a non-empty string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in filename):
        raise PathSecurityError("Filename contains control characters.")
    if "/" in filename or "\\" in filename or ":" in filename:
        raise PathSecurityError("Filename must not contain path separators or drive prefixes.")
    if filename in {".", ".."} or ".." in filename:
        raise PathSecurityError("Filename must not contain parent-directory traversal segments.")
    if filename.startswith("._"):
        raise PathSecurityError("macOS AppleDouble sidecar filenames ('._*') are not permitted.")
    if not _SAFE_NAME_RE.fullmatch(filename):
        raise PathSecurityError(
            f"Filename '{filename}' contains disallowed characters or exceeds maximum length."
        )
    return filename


def validate_osv_extension(filename: str) -> str:
    """Validate filename safety and enforce a '.osv' / '.OSV' file extension."""
    clean = sanitize_filename(filename)
    if not clean.lower().endswith(".osv"):
        raise PathSecurityError(f"Only '.OSV' files are accepted (got '{clean}').")
    if len(clean) <= 4:
        raise PathSecurityError("Filename must have a stem before '.OSV'.")
    return clean


def resolve_safe_child(root: Path, name: str, *, allow_nested: bool = False) -> Path:
    """Resolve a user-supplied relative name strictly inside ``root``."""
    if not isinstance(name, str) or not name:
        raise PathSecurityError("Path name must be a non-empty string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise PathSecurityError("Path contains control characters.")
    if name.startswith(("/", "\\")) or ":" in name:
        raise PathSecurityError("Absolute paths and drive prefixes are not permitted.")

    if allow_nested:
        normalized = name.replace("\\", "/")
        parts = normalized.split("/")
        if any(not part for part in parts):
            raise PathSecurityError("Path contains empty segments.")
        safe_parts = [sanitize_filename(part) for part in parts]
        rel = Path(*safe_parts)
    else:
        rel = Path(sanitize_filename(name))

    root_resolved = root.resolve()
    candidate = (root_resolved / rel).resolve()
    if candidate == root_resolved or not candidate.is_relative_to(root_resolved):
        raise PathSecurityError("Resolved path escapes the allowed directory.")
    return candidate


def reject_nan_json(obj: Any) -> Any:
    """Validate that ``obj`` serializes cleanly as strict RFC 8259 JSON (no NaN/Infinity)."""
    json.dumps(obj, allow_nan=False)
    return obj


class StrictJSONResponse(JSONResponse):
    """JSONResponse that strictly rejects NaN, Infinity, and -Infinity values."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
