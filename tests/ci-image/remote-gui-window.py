# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Drive the installed Remote Connect GUI from its GTK event loop under Xvfb."""

from pathlib import Path
import runpy
import shutil
import sys

from gi.repository import GLib


def observe_window():
    viewer = sys.modules.get("STATview")
    window = getattr(viewer, "window", None)
    if window is None or not window.get_mapped():
        return True
    if not window.attached or window.remote_busy:
        return True

    graph = window.get_current_graph()
    if not graph or not graph.cur_filename or window.remote.state != "paused":
        return True

    # publish the displayed sample before the parent checks the target and requests shutdown.
    sample = Path("displayed.2D.dot")
    if not sample.exists():
        shutil.copyfile(graph.cur_filename, sample)

    if Path("close-window").exists():
        window.close()
        return False

    return True


GLib.timeout_add(100, observe_window)
sys.argv.insert(1, "gui")
runpy.run_module("STATmain", run_name="__main__")

# normal close clears the session ID after the server acknowledges detach.
if Path("close-window").exists():
    session = sys.modules["STATview"].window.remote
    if session.session_id is not None:
        raise SystemExit("Remote GUI closed without an acknowledged detach")
