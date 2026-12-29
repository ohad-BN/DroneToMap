"""Notes pinned to points of a scene: ``notes.json`` next to the model."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

NOTES_FILE = "notes.json"


class Note(BaseModel):
    """One note. ``pos`` is in the scene's east, north, up metres."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    id: str = Field(min_length=1, max_length=64)
    pos: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    text: str = Field(min_length=1, max_length=500)


class NotesFile(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: str = "1.0"
    notes: Annotated[list[Note], Field(max_length=500)] = []


def load_notes(run_dir: Path | str) -> NotesFile:
    path = Path(run_dir) / NOTES_FILE
    return NotesFile.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else NotesFile()


def write_notes(notes: NotesFile, run_dir: Path | str) -> None:
    """Replace the file in one step, so a crash cannot leave half of it."""
    handle, name = tempfile.mkstemp(prefix=".notes.", suffix=".tmp", dir=run_dir)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as f:
            f.write(notes.model_dump_json(indent=2))
        os.replace(name, Path(run_dir) / NOTES_FILE)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
