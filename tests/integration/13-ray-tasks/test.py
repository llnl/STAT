# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Ordinary Ray tasks; no actors, helper threads or subprocesses."""

import argparse
import os
import socket
import time

import ray
from ray_test_sync import wait_for_start


@ray.remote(num_cpus=1)
def compute(task, seconds, start_file):
    # Report the running worker, not the driver that submitted the task.
    print(f"READY task={task} host={socket.gethostname()} pid={os.getpid()}", flush=True)

    # Start the short compute window together even if Ray starts later on another node.
    wait_for_start(start_file)

    deadline = time.monotonic() + seconds
    iterations = 0
    while time.monotonic() < deadline:
        iterations += 1
    return task, iterations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=20, help="compute time per task")
    parser.add_argument("--workers", type=int, default=4, help="concurrent tasks per driver")
    parser.add_argument("--start-file", help="wait for the runner to release the tasks")
    args = parser.parse_args()

    if min(args.seconds, args.workers) < 1:
        parser.error("--seconds and --workers must be positive")

    # Each Slurm rank starts its own local Ray instance and numbers its tasks uniquely.
    first_task = int(os.environ.get("SLURM_PROCID", "0")) * args.workers
    ray.init(address="local", num_cpus=args.workers, num_gpus=0, include_dashboard=False)

    try:
        print(f"DRIVER host={socket.gethostname()} pid={os.getpid()}", flush=True)
        jobs = [compute.remote(first_task + i, args.seconds, args.start_file) for i in range(args.workers)]

        for task, iterations in ray.get(jobs):
            print(f"DONE task={task} iterations={iterations}", flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
