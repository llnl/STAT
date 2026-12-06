# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Sample Ray function tasks that delegate the actual calculation.

    Driver waits in ray.get()
    `-- Ray worker runs compute()
        |-- Child phase: Python subprocess runs child_compute()
        `-- Thread phase: thread in the worker runs thread_compute()

The same calculation runs in two separate phases, not in both helpers at once.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Each task's host/PID is evidence, even when Ray considers the log lines duplicates.
os.environ["RAY_DEDUP_LOGS"] = "0"

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


@ray.remote
def compute(task, seconds, evidence_dir, mode, gated):
    directory = Path(evidence_dir)
    marker = directory / f"{mode}-{task}.ready"
    start = str(directory / f"{mode}.start") if gated else None
    if mode == "child":
        command = [
            sys.executable, str(directory / "helper_work.py"),
            str(marker), str(seconds), str(task),
        ]
        if start:
            command.append(start)
        return json.loads(subprocess.check_output(command))

    # Ray workers may start outside the directory shared by the driver and helpers.
    sys.path.insert(0, evidence_dir)
    try:
        from helper_work import thread_compute
    finally:
        sys.path.pop(0)
    with ThreadPoolExecutor(1, thread_name_prefix="ray-compute") as pool:
        return pool.submit(thread_compute, marker, seconds, task, start).result()


def wait_for_nodes(expected):
    deadline = time.monotonic() + 60
    while True:
        nodes = sorted(node["NodeID"] for node in ray.nodes() if node["Alive"])
        if len(nodes) == expected:
            return nodes
        if len(nodes) > expected or time.monotonic() >= deadline:
            raise RuntimeError(f"expected {expected} Ray nodes, found {len(nodes)}")
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, choices=(1, 2), required=True)
    parser.add_argument("--seconds", type=int, default=35)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wait-for-capture", action="store_true", help="wait for the runner to release each phase")
    parser.add_argument("--phase", choices=("child", "thread"))
    args = parser.parse_args()
    if args.workers < args.nodes or args.seconds < 1:
        parser.error("require at least one worker per node and a positive duration")
    if args.nodes == 1:
        ray.init(address="local", num_cpus=args.workers,
                 num_gpus=0, include_dashboard=False)
    else:
        ray.init(address="auto")
    nodes = wait_for_nodes(args.nodes)
    directory = str(Path(__file__).resolve().parent)
    driver = dict(host=socket.gethostname(), pid=os.getpid(), cpus=len(os.sched_getaffinity(0)))
    print("DRIVER", json.dumps(driver), flush=True)
    for mode in ([args.phase] if args.phase else ("child", "thread")):
        jobs = []
        for task in range(args.workers):
            node = nodes[task % len(nodes)]
            placement = NodeAffinitySchedulingStrategy(node, soft=False)
            on_node = compute.options(scheduling_strategy=placement)
            jobs.append(on_node.remote(task, args.seconds, directory, mode, args.wait_for_capture))
        print("DONE", mode, json.dumps(ray.get(jobs)), flush=True)
    ray.shutdown()


if __name__ == "__main__":
    main()
