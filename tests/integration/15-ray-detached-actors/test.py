# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Find actors after their creating driver exits.

    Existing Ray cluster
    `-- raylet
        `-- DetachedWorker actor processes (survive both driver connections)

    Creator: starts named actors, records their PIDs, then exits.
    Sampler: finds those actors by name and runs work() while STAT attaches.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import ray
from ray_test_sync import publish_ready, wait_for_start


@ray.remote(num_cpus=1)
class DetachedWorker:
    def pid(self):
        return os.getpid()

    def work(self, task, seconds, start_file):
        # Detached actor stdout may not reach the second driver.
        publish_ready(Path(start_file).with_name(f"ready-{task}"), f"task={task} pid={os.getpid()}\n")
        wait_for_start(start_file)
        time.sleep(seconds)


def create(names):
    # The Ray head started before the drivers, so pass the helper path to the actors.
    runtime_env = {"env_vars": {"PYTHONPATH": os.environ["PYTHONPATH"]}}
    actors = [DetachedWorker.options(name=name, lifetime="detached", runtime_env=runtime_env).remote()
              for name in names]
    for task, pid in enumerate(ray.get([actor.pid.remote() for actor in actors])):
        print(f"CREATED task={task} pid={pid}", flush=True)


def sample(names, seconds, start_file):
    actors = [ray.get_actor(name) for name in names]
    try:
        ray.get([actor.work.remote(task, seconds, start_file) for task, actor in enumerate(actors)])
        print("DONE detached actors", flush=True)
    finally:
        for actor in actors:
            ray.kill(actor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("create", "sample"))
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seconds", type=int, default=20)
    parser.add_argument("--start-file")
    args = parser.parse_args()

    if args.mode == "sample" and not args.start_file:
        parser.error("sample requires --start-file")

    # Both drivers connect to the same test cluster and use a run-specific namespace.
    if args.mode == "sample":
        context = ray.init(address="local", namespace=args.namespace, num_cpus=args.workers,
                           include_dashboard=False)
    else:
        ray.init(address="auto", namespace=args.namespace)
    names = [f"worker-{task}" for task in range(args.workers)]

    try:
        if args.mode == "create":
            create(names)
        else:
            env = dict(os.environ, RAY_ADDRESS=context.address_info["address"])
            command = [
                sys.executable, __file__, "create",
                "--namespace", args.namespace,
                "--workers", str(args.workers),
            ]
            output = subprocess.check_output(command, env=env, text=True)
            print(output, end="", flush=True)

            # Check the original actor PIDs once the creator has exited.
            created = set(output.splitlines())
            for task, name in enumerate(names):
                pid = ray.get(ray.get_actor(name).pid.remote())
                if f"CREATED task={task} pid={pid}" not in created:
                    raise RuntimeError(f"Detached actor {name} changed after its creator exited")

            sample(names, args.seconds, args.start_file)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
