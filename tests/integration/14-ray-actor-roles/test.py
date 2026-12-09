# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Sample two Ray actor roles and their child process and thread stacks.

One actor pair on a node:
    Python driver [application process]: submits actor calls and waits in ray.get
    `-- raylet [Ray runtime process]: starts and supervises actors
        |-- Trainer [Ray actor process]: runs train_step
        |   |-- monitor_progress [thread in the actor]
        |   `-- prepare_batch [ordinary child process]
        `-- Generator [Ray actor process]: runs generate
            |-- monitor_progress [thread in the actor]
            `-- prepare_batch [ordinary child process]

Each actor waits for its batch subprocess. Once all subprocesses report READY,
the runner releases them together and samples while they are still active.
"""

import argparse
import os
import subprocess
import sys
import threading
import time

from ray_test_sync import wait_for_start


def prepare_batch(seconds, task, role, start_file):
    # Signal readiness from the child, then wait for all actors to reach this point.
    print(f"READY task={task} role={role}", flush=True)
    wait_for_start(start_file)
    time.sleep(seconds)


def monitor_progress(done):
    done.wait()


def run_batch(task, role, seconds, start_file):
    # Keep the monitor thread active while the batch subprocess runs.
    done = threading.Event()
    monitor = threading.Thread(target=monitor_progress, args=(done,))
    monitor.start()
    try:
        # Unlike the monitor, the batch helper runs in a separate OS process.
        subprocess.run([sys.executable, __file__, "child", str(seconds), str(task), role, start_file], check=True)
    finally:
        done.set()
        monitor.join()

    return task, role


class Trainer:
    def train_step(self, task, seconds, start_file):
        return run_batch(task, "trainer", seconds, start_file)


class Generator:
    def generate(self, task, seconds, start_file):
        return run_batch(task, "generator", seconds, start_file)


def main():
    import ray

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, help="trainer/generator pairs per node")
    parser.add_argument("--seconds", type=int, default=45)
    parser.add_argument("--start-file", required=True)
    args = parser.parse_args()

    # One local driver per Slurm rank; task IDs are unique across nodes.
    first_task = 2 * args.workers * int(os.environ.get("SLURM_PROCID", "0"))
    ray.init(address="local", num_cpus=2 * args.workers, num_gpus=0, include_dashboard=False)
    try:
        # Wrap the classes as Ray actor types; each instance reserves one Ray CPU slot.
        trainer = ray.remote(num_cpus=1)(Trainer)
        generator = ray.remote(num_cpus=1)(Generator)
        actors, jobs = [], []

        # Keep actor handles alive until the driver receives every result.
        for task in range(first_task, first_task + 2 * args.workers, 2):
            # Create separate worker processes and queue method calls without waiting.
            t, g = trainer.remote(), generator.remote()
            actors.extend([t, g])
            jobs.append(t.train_step.remote(task, args.seconds, args.start_file))
            jobs.append(g.generate.remote(task + 1, args.seconds, args.start_file))

        # ray.get() blocks the driver here while actor methods run on the workers.
        for task, role in ray.get(jobs):
            print(f"DONE task={task} role={role}", flush=True)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    if sys.argv[1:2] == ["child"]:
        prepare_batch(int(sys.argv[2]), *sys.argv[3:])
    else:
        main()
