# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Launch and sample the two-rank MPI ring through Remote Connect."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def main(prefix, results):
    run_dir = results / "create"
    graph_dir = run_dir / "stat_results"
    run_dir.mkdir()

    # Use the same launcher as the lifecycle checks. Rank 1 stalls for 30 seconds.
    workload = [
        "/usr/bin/orterun", "--oversubscribe", "--bind-to", "none", "-n", "2",
        str(results / "mpi_ringtopo"), "30",
    ]

    ssh_options = shlex.split(os.environ.get("STAT_TEST_REMOTE_SSH_OPTIONS", ""))
    cli = [
        str(prefix / "bin/stat-cl"),
        "--remote-login", os.environ["STAT_TEST_REMOTE_LOGIN"],
        "--remote-prefix", str(prefix),
        *("--ssh-option=" + option for option in ssh_options),
    ]

    status = json.loads(subprocess.check_output(cli + ["--status"], timeout=30))
    assert status["architecture_compatible"] is True, status

    # Loopback SSH and the local CLI inspect the same installation on the same host.
    if os.environ["STAT_TEST_REMOTE_LOGIN"].endswith("@127.0.0.1"):
        local = json.loads(subprocess.check_output([cli[0], "--status"], timeout=30))
        assert status["ptrace"] == local["ptrace"], (status, local)
        assert status["ptrace"]["scope"] == int(Path("/proc/sys/kernel/yama/ptrace_scope").read_text()), status

    # Give the ranks time to enter the ring before collecting one snapshot.
    sampling = ["--output-dir", str(graph_dir), "--sleep", "2", "--traces", "1", "--with-line"]
    with (run_dir / "stdout.json").open("w") as stdout:
        subprocess.run(cli + sampling + ["--create"] + workload, stdout=stdout, check=True, timeout=90)

    response = json.loads((graph_dir / "response.json").read_text())
    attach, detach = response["attach"], response["detach"]
    assert attach["mode"] == "launch", attach
    assert detach["state"] == "detached", detach


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
