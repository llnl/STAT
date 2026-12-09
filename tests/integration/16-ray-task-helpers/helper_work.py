# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Pure Python work for a Ray worker's child process or secondary thread."""

import json
import sys
import time
from pathlib import Path
from ray_test_sync import publish_ready, wait_for_start


def sum_chunk(start, count):
    total = 0.0
    for value in range(start, start + count):
        if "9" not in str(value):
            total += 1.0 / value
    return total


def run_work(marker, seconds, task, start_file=None):
    # Only the running helper creates a readiness marker.
    publish_ready(marker)

    # The runner releases all helpers for this phase once they are ready.
    wait_for_start(start_file)

    deadline = time.monotonic() + seconds
    chunks, total = 0, 0.0
    while time.monotonic() < deadline:
        total += sum_chunk(1 + (task * 100 + chunks) * 50_000, 50_000)
        chunks += 1
    return task, chunks, total


def child_compute(*args):
    return run_work(*args)


def thread_compute(*args):
    return run_work(*args)


if __name__ == "__main__":
    marker, seconds, task, *start = sys.argv[1:]
    print(json.dumps(child_compute(Path(marker), int(seconds), int(task), *start)))
