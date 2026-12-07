#!/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Use Remote Connect from stat-cl to sample applications on the cluster.

Connection options:
    --remote-login USER@HOST       Required hostname to SSH to the cluster head node.
    --remote-prefix PREFIX         STAT installation prefix path on the cluster head node.
    --flux-allocation ID           In case of Flux jobs, Flux instance to use for flux proxy.
    --ssh-option ARG               Extra SSH argument (only needed for non-default SSH config).
    --remote-server-host HOST      Optional second SSH hop from the remote login (only needed to connect with compute nodes directly).

Use --list-jobs to discover applications and --status to query server capabilities.
Attach by job ID, launcher PID, or --serial for a serial process.

Dyninst is the default backend. Use --backend pystack on a PyStack-enabled
server. PyStack supports --native for C/C++ frames and --with-children for
descendant processes.

Use the native stat-cl sampling options. --attach-job defaults to --scheduler auto.
When both flux and squeue are available, the server selects Flux if flux uptime
succeeds and Slurm otherwise. Use --scheduler to choose explicitly.
Use --flux-allocation to enter a nested Flux instance.

Examples using the installed CLI:
    stat-cl --remote-login user@cluster --status
    stat-cl --remote-login user@server --remote-prefix /opt/stat \\
        --backend dyninst --serial 12345
    stat-cl --remote-login user@login-host \\
        --attach-job JOBID --scheduler slurm --backend pystack --native --with-children \\
        --traces 2 --output-dir ./job-samples
    stat-cl --remote-login user@login-host --flux-allocation ALLOCATION_ID \\
        --attach-job APPLICATION_JOB_ID --scheduler flux --traces 2

Sampling prints the local and remote result locations as JSON. Use --response-detail paths for session details and graph paths,
or --response-detail full for the full response including DOT text. The client saves response.json and DOT files under
./stat_results/run-* by default. Use --output-dir DIR to select an exact directory.
"""

from __future__ import print_function

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import datetime

from remote.stat_cl_options import add_connection_arguments
from remote.stat_client_connection import StatRemoteClient, StatRemoteClientError, resolve_flux_job
from remote.stat_client_slurm import resolve_on_login


def build_client(args, discovery=False):
    """Create the SSH client using the selected server command or installation prefix."""
    command = StatRemoteClient.command_for_prefix(args.remote_prefix) if args.remote_prefix else "stat-gui-server"
    return StatRemoteClient.ssh(
        args.remote_login, command, ssh_options=args.ssh_option, remote_prefix=args.remote_prefix,
        remote_server_host=args.remote_server_host, flux_allocation=args.flux_allocation, discovery=discovery)


def print_json(data, output_dir=None, stdout_data=None):
    """Save the full response when requested, then print the selected JSON view."""
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if output_dir:
        with open(os.path.join(output_dir, "response.json"), "w") as stream:
            stream.write(text)
    if stdout_data is not None and stdout_data is not data:
        text = json.dumps(stdout_data, indent=2, sort_keys=True) + "\n"
    print(text, end="")


def sampling_response_for_stdout(response, detail, server_host):
    """Format the Remote Connect result independently of diagnostic verbosity."""
    if detail in (None, "summary"):
        sample = response["samples"][0] if response["samples"] else response["merged"]
        return {
            "output_dir": response["output_dir"],
            "remote_host": server_host,
            "remote_output_dir": sample.get("out_dir") or os.path.dirname(sample["dot_filename"]),
            "response_file": os.path.join(response["output_dir"], "response.json"),
        }
    if detail == "full":
        return response

    def without_dot_text(graph):
        return {key: value for key, value in graph.items() if key != "dot_text"}

    details = dict(response)
    details["samples"] = [without_dot_text(sample) for sample in response["samples"]]
    if "merged" in response:
        details["merged"] = without_dot_text(response["merged"])
    return details


def create_output_dir(requested_dir):
    """Create a client output directory, choosing a unique run directory by default."""
    if requested_dir:
        path = os.path.abspath(requested_dir)
        os.makedirs(path, exist_ok=True)
        return path

    root = os.path.abspath("stat_results")
    os.makedirs(root, exist_ok=True)

    # the random suffix prevents collisions between runs started in the same second.
    prefix = datetime.now().strftime("run-%Y%m%d-%H%M%S-")
    return tempfile.mkdtemp(prefix=prefix, dir=root)


def write_dot(output_dir, result):
    """Save returned DOT text in the client run directory."""
    dot_text = result.get("dot_text")
    if not dot_text:
        return None

    # preserve STAT filenames, but never use a server filesystem path on the client.
    path = os.path.join(output_dir, os.path.basename(result["dot_filename"]))
    with open(path, "w") as stream:
        stream.write(dot_text)
    return path


def common_sample_params(args):
    """Translate shared CLI sampling options into server request parameters."""
    # keep protocol field names separate from the user-facing CLI option names.
    params = {
        "cli_sampling": True,
        "backend": args.backend,
        "gdb_path": args.gdb_path,
        "cuda_quick": args.cuda_quick,
        "with_threads": args.with_threads,
        "with_device_threads": args.with_device_threads,
        "native": args.native,
        "with_children": args.with_children,
        "sample_type": args.sample_type,
        "num_retries": args.num_retries,
        # retry frequency is measured in microseconds.
        "retry_freq": args.retry_freq,
        "max_threads_per_daemon": args.max_threads_per_daemon,
    }
    params.update(python_trace=args.python_trace, with_openmp=args.with_openmp,
                  cp_policy=args.cp_policy, daemons_per_node=args.daemonspernode,
                  verbosity=args.verbosity, output_job_id=args.output_job_id,
                  tool_daemon_path=args.tool_daemon_path, filter_path=args.filter_path,
                  communication_nodes=args.nodes, nodes_file=args.nodesfile)

    if len(args.frame_details) > 1:
        params["frame_details"] = args.frame_details

    if args.countrep:
        params["edge_type"] = "count and representative"
    if args.procs is not None:
        params["comm_procs_per_node"] = args.procs

    for kind, value in (("depth", args.depth), ("max fanout", args.fanout), ("custom", args.usertopology)):
        if value is not None:
            params.update(topology_type=kind, topology=str(value))

    if args.logdir:
        params["log_dir"] = args.logdir
        params["use_mrnet_printf"] = args.mrnetprintf
        for component in args.log:
            key = {"FE": "frontend", "BE": "backend"}.get(component, component.lower())
            params["log_" + key] = True
    return params


def add_listing_arguments(parser):
    """Register the scheduler preference for job listing."""
    parser.add_argument("--scheduler", choices=("slurm", "flux"),
                         help="scheduler to list (default: detect the scheduler on the server)")


def wants_job_list(argv):
    """Recognize a GUI listing request before loading GTK."""
    if "--" in argv:
        argv = argv[:argv.index("--")]
    listing = {"--list-jobs", "list-jobs"}
    if listing.isdisjoint(argv):
        return False

    # let the GUI parser consume its option values, including a host or path named list-jobs.
    from remote.stat_client_gui import add_gui_arguments
    parser = argparse.ArgumentParser(add_help=False)
    add_gui_arguments(parser, version=None)
    gui, remaining = parser.parse_known_args(argv)

    if gui.create is not None or gui.serial is not None:
        return False
    return not listing.isdisjoint(remaining)


def gui_list_jobs(argv, prog="stat-gui"):
    """List remote jobs without loading GTK."""
    parser = argparse.ArgumentParser(prog=prog + " --list-jobs", description="List running remote jobs as JSON.")
    parser.add_argument("listing_command", nargs="?", choices=("list-jobs",), help=argparse.SUPPRESS)
    parser.add_argument("--list-jobs", action="store_true", help=argparse.SUPPRESS)
    add_connection_arguments(parser)
    add_listing_arguments(parser)
    parser.set_defaults(command="list-jobs")
    return run_command(parser.parse_args(argv), parser)


def main(argv=None):
    """Run the shared stat-cl entry point with these arguments."""
    from remote.stat_cl_entry import run
    return run(sys.argv[1:] if argv is None else argv)


def collect_samples(client, args, params, output_dir):
    """Attach, save the requested graphs, and detach before returning the response."""
    # Delay attachment to an existing application while it is still running.
    if args.sleep and not args.create:
        time.sleep(args.sleep)

    attach_result = client.request("sessions.attach", params)
    session_id = attach_result["session_id"]
    outputs = {"attach": attach_result, "samples": [], "output_dir": output_dir}

    try:
        # A newly launched application starts paused and must resume before the delay.
        if args.create:
            client.request("sessions.resume", {"session_id": session_id})
            if args.sleep:
                time.sleep(args.sleep)

        # Collect the full trace sequence in one server request.
        result = client.request(
            "sessions.sample_cli",
            dict(
                params,
                session_id=session_id,
                num_traces=args.samples,
                trace_frequency_ms=args.trace_frequency,
                comprehensive=args.comprehensive,
                individual=args.sampleindividual,
            ),
        )
        outputs.update(result)

        if "merged" in outputs:
            outputs["merged"]["local_dot"] = write_dot(output_dir, outputs["merged"])

        for result in outputs["samples"]:
            result["local_dot"] = write_dot(output_dir, result)

    except Exception as sample_error:
        # Report the sampling error even when releasing the application also fails.
        try:
            client.request("sessions.detach", {"session_id": session_id})
        except Exception as cleanup_error:
            if isinstance(sample_error, StatRemoteClientError):
                sample_error.error["cleanup_error"] = str(cleanup_error)
            else:
                raise RuntimeError("%s. Detach failed: %s" % (sample_error, cleanup_error)) from sample_error
        raise

    outputs["detach"] = client.request("sessions.detach", {"session_id": session_id})
    return outputs


def run_command(args, parser):
    """Run one parsed command and close its SSH connection."""
    job_target = args.command == "sample" and args.jobid is not None
    discovery = not args.flux_allocation and (args.command in ("status", "version", "list-jobs") or job_target)
    client = build_client(args, discovery=discovery)
    output_dir = None

    try:
        if args.command == "list-jobs":
            scheduler = args.scheduler or ("flux" if args.flux_allocation else "auto")
            if args.flux_allocation and scheduler != "flux":
                parser.error("--flux-allocation requires Flux job listing")

            # A scoped Flux connection starts the native server inside the allocation.
            if not client.discovery and args.remote_prefix:
                client.check_remote_prefix_architecture(args.remote_prefix)
            print_json(client.request("jobs.list", {"scheduler": scheduler, "recursive": not args.flux_allocation}))
            return 0

        client.ensure_remote_server()
        if args.command == "version":
            print("STAT-" + client.remote_health["stat_version"])
            return 0

        if args.command == "status":
            print_json(client.remote_health)
            return 0

        params = common_sample_params(args)

        if args.jobid is not None:
            scheduler = args.scheduler
            if scheduler == "auto":
                detected = client.remote_health.get("scheduler")
                if detected in ("flux", "slurm"):
                    scheduler = detected

            if scheduler == "flux" and not args.flux_allocation:
                rows = client.request("jobs.list", {"scheduler": "flux"})["jobs"]
                job = resolve_flux_job(rows, args.jobid)
                allocation, args.jobid = job.get('allocation'), job['jobid']

                args.flux_allocation = allocation

            # Job browsing uses the host Python. Start native STAT only after locating the target.
            if client.discovery:
                if scheduler == "slurm" and not args.remote_server_host:
                    server = resolve_on_login(client, args.jobid)
                else:
                    server = build_client(args)
                client.close()
                client = server
                client.ensure_remote_server()

            params.update({"mode": "jobid", "jobid": args.jobid, "scheduler": scheduler})
        elif args.create:
            params.update(mode="launch", argv=args.create)
        elif args.serial:
            params.update({"mode": "serial", "processes": args.serial})
        else:
            host, pid = args.pid
            params.update({"mode": "attach", "pid": pid})
            if host:
                params["remote_host"] = host

        # prepare local storage before attaching so a directory error cannot pause the job.
        output_dir = create_output_dir(args.output_dir)

        outputs = collect_samples(client, args, params, output_dir)
        display = sampling_response_for_stdout(outputs, args.response_detail, client.remote_health["hostname"])
        print_json(outputs, output_dir, stdout_data=display)
    except StatRemoteClientError as exc:
        print_json({"ok": False, "error": exc.error}, output_dir)
        return 1
    except OSError as exc:
        print_json({"ok": False, "error": {"message": str(exc)}})
        return 1
    except RuntimeError as exc:
        print_json({"ok": False, "error": {"message": str(exc)}}, output_dir)
        return 1
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
