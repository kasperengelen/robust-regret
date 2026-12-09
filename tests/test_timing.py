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
import time
from pathlib import Path

import pytest

from robust_regret.timing import (
    StageTimer,
    WorkerTiming,
    read_stage_timings,
    read_worker_timing,
    summarize_stage,
    timings_dir,
    worker_timing_path,
)

_SLEEP_SECONDS = 0.05


def test_stage_timer_sleep_has_wall_time_but_near_zero_cpu_time(tmp_path: Path) -> None:
    with StageTimer(tmp_path, "worker-a"):
        time.sleep(_SLEEP_SECONDS)

    record = read_worker_timing(worker_timing_path(tmp_path, "worker-a"))
    assert record is not None
    assert record.wall_seconds >= _SLEEP_SECONDS
    assert record.wall_seconds < _SLEEP_SECONDS + 1.0
    assert record.cpu_seconds < _SLEEP_SECONDS / 2


def test_stage_timer_busy_loop_advances_cpu_time(tmp_path: Path) -> None:
    with StageTimer(tmp_path, "worker-b"):
        total = 0
        for i in range(2_000_000):
            total += i * i
    assert total > 0

    record = read_worker_timing(worker_timing_path(tmp_path, "worker-b"))
    assert record is not None
    assert record.cpu_seconds > 0.0


def test_stage_timer_writes_nothing_on_exception(tmp_path: Path) -> None:
    try:
        with StageTimer(tmp_path, "worker-c"):
            raise ValueError("essential task failed")
    except ValueError:
        pass

    assert read_worker_timing(worker_timing_path(tmp_path, "worker-c")) is None


def test_worker_timing_roundtrip(tmp_path: Path) -> None:
    with StageTimer(tmp_path, "worker-d"):
        pass

    record = read_worker_timing(worker_timing_path(tmp_path, "worker-d"))
    assert record is not None
    assert record.worker_id == "worker-d"
    assert record.wall_seconds >= 0.0
    assert record.cpu_seconds >= 0.0
    assert record.end_epoch >= record.start_epoch


def test_read_worker_timing_missing_file_returns_none(tmp_path: Path) -> None:
    assert read_worker_timing(tmp_path / "does-not-exist.json") is None


def test_read_worker_timing_corrupt_file_returns_none(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.json"
    path.write_text("not valid json{{{")
    assert read_worker_timing(path) is None


def test_read_stage_timings_missing_directory_returns_empty(tmp_path: Path) -> None:
    assert read_stage_timings(tmp_path) == []


def test_read_stage_timings_skips_corrupt_records(tmp_path: Path) -> None:
    with StageTimer(tmp_path, "good-worker"):
        pass
    timings_dir(tmp_path).mkdir(parents=True, exist_ok=True)
    (timings_dir(tmp_path) / "bad-worker.json").write_text("{not json")

    workers = read_stage_timings(tmp_path)
    assert [w.worker_id for w in workers] == ["good-worker"]


def test_summarize_stage_sums_totals_and_spans_the_workers(tmp_path: Path) -> None:
    workers = [
        WorkerTiming(
            worker_id="w0", wall_seconds=2.0, cpu_seconds=1.5, start_epoch=100.0, end_epoch=102.0
        ),
        WorkerTiming(
            worker_id="w1", wall_seconds=3.0, cpu_seconds=2.5, start_epoch=101.0, end_epoch=104.0
        ),
    ]

    report = summarize_stage("eval-candidates", workers)

    assert report.stage == "eval-candidates"
    assert report.num_workers == 2
    assert report.total_wall_seconds == 5.0
    assert report.total_cpu_seconds == 4.0
    assert report.stage_wall_seconds == 4.0


def test_summarize_stage_rejects_empty_worker_list() -> None:
    with pytest.raises(ValueError, match="at least one"):
        summarize_stage("split-cells", [])
