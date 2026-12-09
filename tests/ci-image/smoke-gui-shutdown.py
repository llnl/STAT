# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Check that a paused target resumes after the native or Remote Connect GUI exits.

CI runs each case under Xvfb with a fresh echo process:

- Ping the target, then attach the GUI to its PID.
- Wait for a stopped target and a sampled graph. The remote client saves a copy
  of the graph it displayed, so this check also covers the SSH round trip.
- Send SIGINT or SIGTERM to the native GUI. For Remote Connect, close the
  window normally or kill only the client to exercise server cleanup on EOF.
- Check the GUI exit status, wait for TracerPid to reach zero, and ping again.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path
import os
import select
import shlex
import signal
import subprocess
import sys
import time


ECHO_TARGET = """import sys
for line in sys.stdin:
    print(line, end="", flush=True)
"""


@contextmanager
def running_process(command, **kwargs):
    """Reap the test process even if a check fails while it is stopped."""
    with subprocess.Popen(command, **kwargs) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.kill()


def check_reply(target, message):
    """Send one line and require the target to echo that same line."""
    target.stdin.write(message)
    target.stdin.flush()

    readable, _, _ = select.select([target.stdout], [], [], 5)
    if not readable or target.stdout.readline() != message:
        raise RuntimeError(f"Target did not echo {message!r}")


def proc_status_field(pid, field):
    """Read the first value of a field in the target's Linux process status."""
    status = Path("/proc", str(pid), "status")
    for line in status.read_text().splitlines():
        if line.startswith(field + ":"):
            return line.split()[1]
    raise RuntimeError(f"Missing {field} in {status}")


def wait_for_paused_sample(gui, target_pid, directory, graph_pattern):
    """Wait until the GUI has produced a graph and Linux shows the target stopped."""
    deadline = time.monotonic() + 30

    while time.monotonic() < deadline:
        if gui.poll() is not None:
            raise RuntimeError(f"GUI exited before sampling ({gui.returncode})")

        # the kernel reports a tracing stop as 't' and a signal stop as 'T'.
        stopped = proc_status_field(target_pid, "State") in ("t", "T")
        if stopped and any(directory.glob(graph_pattern)):
            return
        time.sleep(0.1)

    raise RuntimeError("GUI did not sample and pause the target")


def check_shutdown(command, action, graph_pattern):
    """Attach to a responsive target, sample it, exit the GUI, and verify detach and resume."""
    directory = Path(action)
    directory.mkdir()

    with running_process(
        [sys.executable, "-c", ECHO_TARGET],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as target:
        # establish that the target can reply before a debugger attaches.
        check_reply(target, b"before attach\n")

        with running_process([*command, "-I", str(target.pid)], cwd=directory) as gui:
            wait_for_paused_sample(gui, target.pid, directory, graph_pattern)

            if action == "close":
                # let the GTK driver close the window through its normal event handler.
                (directory / "close-window").touch()
            else:
                gui.send_signal(signal.Signals[action])

            expected = -signal.SIGKILL if action == "SIGKILL" else 0
            if gui.wait(timeout=15) != expected:
                raise RuntimeError(
                    f"GUI exited with status {gui.returncode} after {action}, expected {expected}"
                )

        # after abrupt client death, the SSH server still needs time to detach.
        deadline = time.monotonic() + 20
        while proc_status_field(target.pid, "TracerPid") != "0":
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Target still has a tracer after {action}")
            time.sleep(0.1)

        # a fresh reply proves the target can run after detach.
        check_reply(target, b"after shutdown\n")
        print(f"PASS: {action} released the sampled target and it replied")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="installed stat-gui")
    parser.add_argument(
        "--remote", action="store_true", help="use the configured CI loopback SSH server"
    )
    args = parser.parse_args()

    executable = args.executable.resolve()
    if args.remote:
        driver = Path(__file__).with_name("remote-gui-window.py").resolve()
        command = [
            sys.executable, str(driver),
            "--remote-login", os.environ["STAT_TEST_REMOTE_LOGIN"],
            "--remote-prefix", str(executable.parents[1]),
        ]
        ssh_options = shlex.split(os.environ.get("STAT_TEST_REMOTE_SSH_OPTIONS", ""))
        command.extend("--ssh-option=" + option for option in ssh_options)

        for action in ("close", "SIGKILL"):
            check_shutdown(command, action, "displayed.2D.dot")
    else:
        for action in ("SIGINT", "SIGTERM"):
            check_shutdown([executable], action, "stat_results/*/*.2D.dot")
