# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Choose where to run stat-gui-server when attaching to a Slurm job.

Slurm can be queried from a login host whose CPU architecture differs from
the compute nodes. For example, an x86-64 login host can report a job
running on AArch64 nodes, where an AArch64 STAT installation can run.
The GUI and CLI use SSH through the login host to start STAT on a suitable node
in the allocation and send attach and sampling requests there.
"""

from remote.stat_client_connection import StatRemoteClient


def check_launcher(job, jobid, host, pid):
    """Check that Slurm still lists the launcher host and PID selected in the GUI."""
    if job['remote_host'] != host or pid not in job['pids']:
        raise RuntimeError(
            'Launcher %s:%s is no longer listed for job %s. Refresh Process List.'
            % (host, pid, jobid)
        )


def resolve_on_login(client, jobid, selected_launcher=None, step_id=None):
    """Resolve the Slurm job and return a connected STAT client for its launcher host.

    When given a step ID, resolve that step before verifying the launcher's host and PID.
    If the connection fails and the launcher is outside the allocation, try the first
    allocated node. Report both errors if that attempt also fails.
    """

    def connect(host):
        """Start STAT over SSH through the login host and check its health reply."""
        candidate = StatRemoteClient.ssh(
            client.remote_login,
            client.remote_command,
            client.ssh_options,
            client.remote_prefix,
            client.remote_server_host if host == client.remote_health["hostname"] else host,
            diagnostic=client.diagnostic,
        )

        # The SSH client starts the server on its first health request.
        try:
            candidate.ensure_remote_server()
            return candidate
        except Exception:
            candidate.close()
            raise

    params = {'scheduler': 'slurm', 'jobid': jobid, 'placement': True}
    if step_id:
        params['step_id'] = step_id
    job = client.request('jobs.resolve', params)
    launcher = job['remote_host']
    if selected_launcher is not None:
        check_launcher(job, jobid, *selected_launcher)

    try:
        return connect(launcher)
    except Exception as launcher_error:
        if job.get('fallback_error'):
            raise RuntimeError(f"{launcher}: {launcher_error}. {job['fallback_error']}") from launcher_error
        fallback = job.get('fallback_host')
        if not fallback:
            raise
        try:
            return connect(fallback)
        except Exception as node_error:
            raise RuntimeError(
                f'Cannot start STAT for job {jobid}. '
                f'{launcher}: {launcher_error}. {fallback}: {node_error}'
            ) from node_error
