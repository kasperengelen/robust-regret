"""
MIT License

Copyright (c) 2026 Kasper Engelen, Sebastian Junges, Marnix Suilen, Guillermo A.
Pérez.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the “Software”), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
import os
import time
from collections.abc import Callable
from pathlib import Path

ProgressCallback = Callable[[int, int], None]

_MIN_WRITE_INTERVAL_S = 1.0


def progress_dir(stage_directory: Path) -> Path:
    return stage_directory / ".progress"


def worker_progress_path(stage_directory: Path, worker_id: str) -> Path:
    return progress_dir(stage_directory) / worker_id


def read_progress(path: Path) -> tuple[int, int] | None:
    try:
        content = path.read_text()
    except FileNotFoundError:
        return None
    parts = content.split()
    if len(parts) != 2:
        return None
    try:
        done, total = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    return done, total


class FileProgressReporter:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._tmp_path = path.with_name(f"{path.name}.tmp")
        self._last_write_time: float | None = None

    def __call__(self, done: int, total: int) -> None:
        now = time.monotonic()
        is_final = done >= total
        if (
            not is_final
            and self._last_write_time is not None
            and now - self._last_write_time < _MIN_WRITE_INTERVAL_S
        ):
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._tmp_path.write_text(f"{done} {total}\n")
        os.replace(self._tmp_path, self._path)
        self._last_write_time = now

    def cleanup(self) -> None:
        self._path.unlink(missing_ok=True)
        self._tmp_path.unlink(missing_ok=True)
