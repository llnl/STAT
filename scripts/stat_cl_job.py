# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Resolve scheduler job IDs for local stat-cl.

Slurm provides an existing launcher PID. Flux needs a debug helper in the
application's allocation, which must stay alive until STAT detaches.
"""

import json
import os
import shlex
import signal
import subprocess
import sys

from remote.stat_client_connection import resolve_flux_job
from remote.stat_server_helpers import is_local_host, jobid_to_hostname_pid, select_scheduler, running_jobs


def list_jobs(scheduler, allocation):
    """Print running jobs in the selected scheduler or Flux allocation."""
    try:
        if allocation:
            command = [sys.executable, __file__, "--list-jobs"]
            os.execvp("flux", ["flux", "proxy", "--", allocation, "exec " + shlex.join(command)])
        print(json.dumps(running_jobs(scheduler), indent=2))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print("stat-cl: %s" % exc, file=sys.stderr)
        return 1


def attach_job(jobid, scheduler, allocation, command):
    """Run STATbin with a Slurm launcher or a temporary Flux debug helper."""
    try:
        if scheduler not in ("auto", "slurm", "flux"):
            raise ValueError("Unknown scheduler %s (expected auto, slurm, or flux)" % scheduler)

        scheduler = select_scheduler(scheduler)
        if scheduler == "flux":
            if not allocation:
                job = resolve_flux_job(running_jobs("flux")["jobs"], jobid)
                allocation, jobid = job.get("allocation"), job["jobid"]

            if allocation:
                # The debug helper must be created in the instance that owns the application.
                inner = [sys.executable, __file__, "--sample-flux", jobid] + command
                os.execvp("flux", ["flux", "proxy", "--", allocation, "exec " + shlex.join(inner)])
            return sample_flux(command, jobid)

        host, _, pids = jobid_to_hostname_pid("slurm", jobid, "ssh")
        if not pids:
            raise RuntimeError("No running launcher found for job %s. Retry after the workload step starts."
                               % jobid)

        if len(pids) != 1:
            targets = ", ".join("%s:%s" % (host, pid) for pid in pids)
            raise RuntimeError("Multiple launchers found for job %s. Attach by launcher PID: %s"
                               % (jobid, targets))

        target = str(pids[0]) if is_local_host(host) else "%s:%s" % (host, pids[0])
        os.execvp(command[0], command + [target])

    except (OSError, RuntimeError, ValueError) as exc:
        print("stat-cl: %s" % exc, file=sys.stderr)
        return 1


def sample_flux(command, jobid):
    """Keep the read-only helper alive until STATbin finishes."""
    from remote.stat_server_flux import FluxDebugHelper

    helper = FluxDebugHelper(jobid)
    stat = None

    def terminate(signum, frame):
        if stat is None:
            raise SystemExit(128 + signum)
        stat.terminate()

    # keep ownership of the helper even if the wrapper receives SIGTERM.
    old_term = signal.signal(signal.SIGTERM, terminate)
    try:
        helper.start()
        with subprocess.Popen(command + [str(helper.pid)]) as stat:
            result = stat.wait()
        return result if result >= 0 else 128 - result
    finally:
        try:
            helper.close()
        finally:
            signal.signal(signal.SIGTERM, old_term)


if __name__ == "__main__":
    if sys.argv[1:] == ["--list-jobs"]:
        print(json.dumps(running_jobs("flux", recursive=False), indent=2))
        sys.exit(0)
    try:
        sys.exit(sample_flux(sys.argv[3:], sys.argv[2]))
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit("stat-cl: %s" % exc)
