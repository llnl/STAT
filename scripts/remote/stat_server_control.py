#!/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Dispatch discovery and session requests without importing native STAT on the login host."""

import os
import platform
import pwd
import re
import socket
import subprocess
import sys

from stat_build_info import (
    LAUNCHMON_ENGINE, TRUSTED_DEBUGGERS,
    CUDA_QUICK, GIT_COMMIT, GIT_DIRTY, INSTALLATION_ARCHITECTURE, STAT_VERSION, SUPPORTED_BACKENDS,
)
from remote import stat_server_helpers as attach_helper


def _tracing_binary(path):
    """Report the file grant, leaving it unknown if getcap cannot inspect the executable."""
    info = {"path": path, "cap_sys_ptrace": None}
    if not os.path.isfile(path):
        return info

    try:
        result = subprocess.run(
            ["getcap", path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=2,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return info

    # getcap can report errors on stderr with a successful exit status.
    if not result.stderr:
        grants = result.stdout[len(path):].split()
        info["cap_sys_ptrace"] = any(
            "cap_sys_ptrace" in names.split(",") and "e" in flags and "p" in flags
            for names, _, flags in (grant.partition("=") for grant in grants)
        )
    return info


def ptrace_status():
    """Inspect this host only. File capabilities alone cannot guarantee a successful attach."""
    try:
        with open("/proc/sys/kernel/yama/ptrace_scope") as policy:
            scope = int(policy.read())
    except (OSError, ValueError):
        scope = None

    engine = os.environ.get("STAT_LMON_LAUNCHMON_ENGINE_PATH")
    if not engine and os.environ.get("LMON_PREFIX"):
        engine = os.path.join(os.environ["LMON_PREFIX"], "bin", "launchmon")

    return {
        "scope": scope,
        "trusted_debuggers": TRUSTED_DEBUGGERS,
        "launchmon": _tracing_binary(engine or LAUNCHMON_ENGINE),
        "statd": _tracing_binary(_statd_path()),
    }


def _statd_path():
    return os.path.join(os.environ.get("exec_prefix", sys.exec_prefix), "bin", "STATD")


def installation_architecture():
    """Report the configured host CPU and check the installed daemon against the running host."""
    result = {
        "host_architecture": platform.machine(),
        "installation_architecture": INSTALLATION_ARCHITECTURE,
        "architecture_compatible": None,
    }

    statd = _statd_path()
    try:
        proc = subprocess.run(
            ["readelf", "-h", "/proc/self/exe", statd],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            universal_newlines=True, check=True, timeout=5,
            env=dict(os.environ, LC_ALL="C"),
        )
    except (OSError, subprocess.SubprocessError):
        return result

    # Compare the actual ELF headers independently of how the two CPU names are spelled.
    machines = re.findall(r"^\s*Machine:\s*(.+)$", proc.stdout, re.MULTILINE)
    if len(machines) == 2:
        result["architecture_compatible"] = machines[0] == machines[1]

    return result


class StatRemoteError(Exception):
    """Describe a remote operation failure with actionable context.

    The server turns this error into a response; session cleanup remains the
    responsibility of the caller.
    """

    def __init__(self, code, message, phase=None, context=None):
        Exception.__init__(self, message)
        self.code = code
        self.message = message
        self.phase = phase
        self.context = context or {}

    def to_dict(self):
        """Return the error fields consumed by the JSON protocol layer."""
        return {
            "code": self.code,
            "message": self.message,
            "phase": self.phase,
            "context": self.context,
        }


def _bool(params, key, default=False):
    """Read a boolean option, accepting the existing textual true values."""
    value = params.get(key, default)
    if isinstance(value, str):
        return value.lower() in ("1", "true", "yes", "on")
    return bool(value)


def _str(params, key, default=""):
    """Read a string option, treating None as the default."""
    value = params.get(key, default)
    if value is None:
        return default
    return str(value)


def _scheduler(params):
    """Translate scheduler selection failures into protocol parameter errors."""
    try:
        return attach_helper.select_scheduler(_str(params, "scheduler", "auto"))
    except ValueError as exc:
        raise StatRemoteError("invalid_scheduler", str(exc), "resolve") from exc


class DiscoveryController:
    """Serve scheduler and installation queries with the login host's Python."""

    def health(self):
        """Read build metadata and compare architectures without loading native libraries."""
        return dict(self._health(SUPPORTED_BACKENDS, CUDA_QUICK), **installation_architecture())

    def _health(self, backends, cuda_quick):
        """Report the build identity and scheduler visible in this server environment."""
        info = attach_helper.scheduler_info()
        info.update(hostname=socket.gethostname(), user=pwd.getpwuid(os.geteuid()).pw_name,
                    stat_version=STAT_VERSION, git_commit=GIT_COMMIT, git_dirty=GIT_DIRTY,
                    supported_backends=list(backends), cuda_quick=cuda_quick, ptrace=ptrace_status())
        return info

    def jobs_list(self, params):
        """List the current user's running jobs for the Attach dialog."""
        try:
            return attach_helper.running_jobs(_str(params, "scheduler", "auto"), _bool(params, "recursive", True))
        except (ValueError, RuntimeError) as exc:
            raise StatRemoteError("job_list_failed", str(exc), "list") from exc

    def jobs_steps(self, params):
        """List running Slurm steps for a job or the current user."""
        from remote.stat_server_slurm import list_slurm_steps

        jobid = _str(params, "jobid")
        try:
            if jobid:
                return {"steps": list_slurm_steps(jobid)}
            user = pwd.getpwuid(os.geteuid()).pw_name
            return {"steps": list_slurm_steps(user=user)}
        except RuntimeError as exc:
            raise StatRemoteError("job_steps_failed", str(exc), "list", {"jobid": jobid}) from exc

    def jobs_step_command(self, params):
        """Read one launcher's command after checking that its step still exists."""
        step_id = _str(params, "step_id")
        if not step_id:
            raise StatRemoteError("invalid_params", "step_id is required", "resolve")

        steps = self.jobs_steps(params)["steps"]
        step = next((step for step in steps if step["id"] == step_id), None)

        # Both cases tell the GUI to clear the selected launcher.
        if step is None or step["pid"] is None:
            raise StatRemoteError(
                "launcher_unavailable", "Slurm step %s has no running launcher. Refresh the job steps." % step_id,
                "resolve",
            )

        return {"command": attach_helper.slurm_step_command(step)}

    def jobs_resolve(self, params):
        """Resolve a scheduler job into launcher host, PIDs and command lines."""
        jobid = _str(params, "jobid")
        if not jobid:
            raise StatRemoteError("invalid_params", "jobid is required", "resolve")
        scheduler = _scheduler(params)
        if scheduler == "flux":
            raise StatRemoteError("unsupported_operation", "Use sessions.attach with a Flux job ID", "resolve")
        try:
            if scheduler == "slurm":
                job = attach_helper.resolve_slurm_job(jobid, step_id=params.get("step_id"),
                                                      placement=_bool(params, "placement"))
                if not job["pids"]:
                    raise StatRemoteError("job_resolve_failed", "No running launcher found for job %s. "
                                          "Retry after the workload step starts." % jobid, "resolve", {"jobid": jobid})
                return job
            remote_host, launcher_exe, pids = attach_helper.jobid_to_hostname_pid(
                scheduler, jobid, "ssh")
        except RuntimeError as exc:
            raise StatRemoteError("launcher_lookup_failed", str(exc), "resolve",
                                  {"jobid": jobid}) from exc

        if remote_host is None or not pids:
            raise StatRemoteError(
                "job_resolve_failed", "No running launcher found for job %s. Retry after the workload step starts." % jobid,
                "resolve", {"jobid": jobid})
        processes = attach_helper.get_remote_process_details(
            "ssh",
            remote_host,
            pids,
        )
        return {
            "remote_host": remote_host,
            "launcher_exe": launcher_exe,
            "pids": pids,
            "processes": processes,
        }

    def close_session(self):
        """Discovery never owns an application that needs detaching."""

    def dispatch(self, method, params, progress=None):
        """Serve the same discovery requests on login hosts and sampling hosts."""
        params = params or {}
        if method == 'server.shutdown':
            self.close_session()
            return {'shutdown': True}
        if method == "health":
            return self.health()
        if method == "jobs.list":
            return self.jobs_list(params)
        if method == "jobs.steps":
            return self.jobs_steps(params)
        if method == "jobs.step_command":
            return self.jobs_step_command(params)
        if method == "jobs.resolve":
            return self.jobs_resolve(params)
        if method == "sessions.attach":
            raise StatRemoteError("discovery_only", "Start the STAT server process on a sampling host.", "attach")
        raise StatRemoteError("unknown_method", "Unknown method %s" % method)
