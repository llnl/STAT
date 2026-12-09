# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Find application processes behind a launcher without sampling the runtime itself.

A launcher's process tree can contain the user program, its workers, and services.
Walking the whole tree samples too much; sampling just the launcher can miss the workers.
For each attach target, this module identifies the primary processes to sample and
the service subtrees to skip with --with-children. The PyStack sampler handles child
traversal, thread selection, and stack collection.

Example: a training driver starts Ray locally (illustrative PIDs):
    100  Python driver
    |-- 101  DataLoader worker
    |-- 102  Ray dashboard
    `-- 103  raylet
        |-- 104  ray::Trainer.train
        |   `-- 105  checkpoint writer
        `-- 106  ray::IDLE

By default we want 100 and 104: the driver requesting training and the actor doing it.
With --with-children, also sample 101 under the driver and 105 under the actor. Stop
at 102 and 103 when walking children: 104 is already a primary target, and 106 is an
idle pool process. The -w flag adds threads within selected PIDs, not more processes.

If only some Ray PIDs are recognized, only those become primary targets: a graph
can show the driver but miss an actor. If none are recognized, STAT uses ordinary
PyStack discovery for this launcher (including its process tree with --with-children).
That fallback does not search the whole job and can miss reparented workers.

Ray is the first runtime handled here. Discovery uses Linux procfs evidence and
does not import Ray or contact its cluster.

Torchrun discovery still lives in stat_py_stack.py; its launcher-specific rules can
move here in a future change.
"""

import os
import re

import stat_pystack_process_tree as process_tree


def _ray_core_process(pid, kind):
    """Check whether this PID hosts Ray's CoreWorker in the requested role.

    CoreWorker is the Ray component inside a driver (submits work) or a worker
    (executes it). Check open filenames, not log contents: worker 104 must hold
    python-core-worker-<id>_104.log. Child 105 can inherit that file, but the
    PID won't match. When Ray logs to stderr, identify CoreWorker by its live
    threads instead; the caller checks the process's position in the tree for
    its role. False means neither signal confirmed a CoreWorker.
    """
    # For "NSpid: 42000 104", inspect host PID 42000's FDs but match 104 in the filename.
    status = process_tree._read_text_file("/proc/%d/status" % pid)
    ids = re.search(r"^NSpid:\s*([\d \t]+)$", status, re.M)
    ns_pid = ids[1].split()[-1] if ids else str(pid)

    # A forked loader (101 above) can inherit the driver's log, but not its PID in the filename.
    pattern = "python-core-" + kind + r"-[0-9a-f]+_" + ns_pid + r"\.log"

    try:
        with os.scandir("/proc/%d/fd" % pid) as fds:
            for fd in fds:
                try:
                    if re.fullmatch(pattern, os.path.basename(os.readlink(fd.path))):
                        return True
                except OSError:
                    # A descriptor can close between listing it and reading its link.
                    continue
    except OSError:
        pass
    # CoreWorker starts these threads even without file logging; forked children
    # do not inherit them. Linux truncates worker.user_obj_freed_callback to 15 bytes.
    try:
        with os.scandir("/proc/%d/task" % pid) as tasks:
            missing = {"worker.io", "worker.user_obj"}
            for task in tasks:
                missing.discard(process_tree._read_text_file(task.path + "/comm").strip())
                if not missing:
                    return True
    except OSError:
        pass
    return False


def _ray_service(pid, entrypoint):
    """Recognize services launched beside the raylet, not arbitrary user-script arguments."""

    entry = entrypoint(process_tree.read_argv(pid))

    if not entry:
        return False
    kind, name = entry

    if kind == "executable":
        return os.path.basename(name) == "gcs_server"
    services = ("ray.autoscaler._private.monitor", "ray.dashboard.dashboard",
                "ray._private.log_monitor", "ray.util.client.server")

    # The same Python service can start as a module (-m) or by its script path.
    if kind == "module":
        return name in services
    return any(name.endswith("/" + module.replace(".", "/") + ".py") for module in services)


def _exclusive_raylets(root, snapshot):
    """Find local raylets owned by the attach target's user on an assumed exclusive node."""
    try:
        uid = os.stat("/proc/%d" % root).st_uid
    except OSError:
        return []

    matches = []
    # Snapshot keys are parents. A raylet with workers appears here regardless of its own parent.
    for pid in snapshot:
        if os.path.basename(process_tree.read_exe(pid)) != "raylet":
            continue
        try:
            if os.stat("/proc/%d" % pid).st_uid == uid:
                matches.append(pid)
        except OSError:
            continue
    return sorted(matches)


def discover_targets(root, snapshot, is_python, entrypoint, children, *, assume_exclusive_alloc=True):
    """Return primary (PID, role) pairs and subtree boundaries for this attach target.

    When scoped discovery misses the raylet, a Ray driver or service in the target
    tree permits a same-user node search. Pass assume_exclusive_alloc=False on shared nodes.
    """
    tree, raylets = process_tree.target_supervisors(root, snapshot, "raylet")
    if not raylets and assume_exclusive_alloc:
        # A neighboring raylet alone cannot establish that the attach target uses Ray.
        if any(_ray_service(p, entrypoint) or (is_python(p) and _ray_core_process(p, "driver"))
               for p in tree):
            raylets = _exclusive_raylets(root, snapshot)
    if not raylets:
        return [], set()

    workers, runtime = [], set()

    for raylet in raylets:
        runtime.update(process_tree.descendants_for_snapshot(raylet, snapshot))
        # Promote the actor (104), not its child (105) or the idle pool worker (106).
        for p in snapshot.get(raylet, ()):
            argv = process_tree.read_argv(p)
            if (argv and argv[0].strip().startswith("ray::") and argv[0].strip() != "ray::IDLE"
                    and process_tree.read_ppid(p) == raylet and is_python(p)
                    and _ray_core_process(p, "worker")):
                workers.append(p)

    # Look for the driver on the launcher side, outside the raylet's worker pool.
    targets = [(p, "ray:driver") for p in tree if p not in runtime
               and is_python(p) and _ray_core_process(p, "driver")]
    targets.extend((p, "ray:worker") for p in workers)

    # Prune the dashboard (102) and raylet (103) from the driver's walk; 104 gets its own walk.
    boundaries = set(raylets)
    if children:
        boundaries.update(p for p in tree if p not in runtime and _ray_service(p, entrypoint))

    return targets, boundaries
