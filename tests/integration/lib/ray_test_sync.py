# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Readiness and start signals shared by the Ray test workloads."""

import time
from pathlib import Path


def publish_ready(path, record=""):
    """Publish the complete record so the runner never reads a partial write."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(record)
    temporary.replace(path)


def wait_for_start(path, timeout=120):
    """Wait for the runner to release the workload; skip the gate when not set."""
    if path is None:
        return

    path = Path(path)
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {path}")
        time.sleep(0.05)
