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
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path


def timings_dir(stage_directory: Path) -> Path:
    return stage_directory / ".timings"


def worker_timing_path(stage_directory: Path, worker_id: str) -> Path:
    return timings_dir(stage_directory) / f"{worker_id}.json"


@dataclass(frozen=True)
class WorkerTiming:
    worker_id: str
    wall_seconds: float
    cpu_seconds: float
    start_epoch: float
    end_epoch: float


class StageTimer:
    def __init__(self, stage_directory: Path, worker_id: str) -> None:
        self._path = worker_timing_path(stage_directory, worker_id)
        self._worker_id = worker_id
        self._perf_start: float | None = None
        self._cpu_start: float | None = None
        self._epoch_start: float | None = None

    def __enter__(self) -> "StageTimer":
        self._perf_start = time.perf_counter()
        self._cpu_start = time.process_time()
        self._epoch_start = time.time()
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if exc_type is not None:
            return
        assert self._perf_start is not None
        assert self._cpu_start is not None
        assert self._epoch_start is not None
        end_epoch = time.time()
        record = WorkerTiming(
            worker_id=self._worker_id,
            wall_seconds=time.perf_counter() - self._perf_start,
            cpu_seconds=time.process_time() - self._cpu_start,
            start_epoch=self._epoch_start,
            end_epoch=end_epoch,
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_name(f"{self._path.name}.tmp")
        tmp_path.write_text(
            json.dumps(
                {
                    "worker_id": record.worker_id,
                    "wall_seconds": record.wall_seconds,
                    "cpu_seconds": record.cpu_seconds,
                    "start_epoch": record.start_epoch,
                    "end_epoch": record.end_epoch,
                }
            )
        )
        os.replace(tmp_path, self._path)


def read_worker_timing(path: Path) -> WorkerTiming | None:
    try:
        content = path.read_text()
    except FileNotFoundError:
        return None
    try:
        data = json.loads(content)
        return WorkerTiming(
            worker_id=str(data["worker_id"]),
            wall_seconds=float(data["wall_seconds"]),
            cpu_seconds=float(data["cpu_seconds"]),
            start_epoch=float(data["start_epoch"]),
            end_epoch=float(data["end_epoch"]),
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def read_stage_timings(stage_directory: Path) -> list[WorkerTiming]:
    directory = timings_dir(stage_directory)
    if not directory.is_dir():
        return []
    records = (read_worker_timing(path) for path in sorted(directory.glob("*.json")))
    return [record for record in records if record is not None]


@dataclass(frozen=True)
class StageTimingReport:
    stage: str
    num_workers: int
    total_wall_seconds: float
    total_cpu_seconds: float
    stage_wall_seconds: float


def summarize_stage(stage: str, workers: list[WorkerTiming]) -> StageTimingReport:
    if not workers:
        raise ValueError("summarize_stage requires at least one worker timing.")
    return StageTimingReport(
        stage=stage,
        num_workers=len(workers),
        total_wall_seconds=sum(w.wall_seconds for w in workers),
        total_cpu_seconds=sum(w.cpu_seconds for w in workers),
        stage_wall_seconds=(
            max(w.end_epoch for w in workers) - min(w.start_epoch for w in workers)
        ),
    )
