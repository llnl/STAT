# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Entry point for stat-cl in both native and standalone pip installations.

Local sampling uses STATbin from the local STAT installation. Remote Connect sends
the parsed options over SSH to the STAT server and can run from a standalone client.
"""

import os
import shlex
import subprocess
import sys


def has_remote_login_option(argv):
    """Check for --remote-login among STAT options, ignoring target arguments."""
    from remote.stat_cl_options import split_target_args

    options, _ = split_target_args(argv)
    if "--" in options:
        options = options[:options.index("--")]
    return any(arg == "--remote-login" or arg.startswith("--remote-login=") for arg in options)


def run(argv, native_binary=None, direct=False):
    """Parse stat-cl options and run the command locally or through Remote Connect."""
    from remote.stat_cl_options import native_settings, parse_options

    features = None
    if native_binary and not has_remote_login_option(argv):
        # Query the binary that will sample, so optional flags match that build.
        try:
            output = subprocess.check_output([native_binary, "--cli-features"], text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit("Cannot read CLI features from %s: %s" % (native_binary, exc)) from exc
        features = output.strip().split(", ")

    args, parser = parse_options(argv, features, direct)

    if args.remote_login:
        from remote.stat_client_cli import run_command

        return run_command(args, parser)

    if args.command == "version":
        if native_binary:
            from stat_build_info import STAT_VERSION, VERSION_SUFFIX
            print("STAT-" + STAT_VERSION + VERSION_SUFFIX)
            return 0
        from importlib.metadata import version
        print("STAT-" + version("stat-gui"))
        return 0

    if args.command == "status":
        if not native_binary:
            parser.error("--status requires a native STAT installation or --remote-login")
        if args.flux_allocation:
            parser.error("--flux-allocation with --status requires --remote-login")

        from remote.stat_client_cli import print_json
        from remote.stat_server_control import DiscoveryController

        print_json(DiscoveryController().health())
        return 0

    if not native_binary:
        parser.error("local sampling requires a native STAT installation on PATH; use --remote-login for Remote Connect")

    from stat_cl_job import attach_job, list_jobs

    if args.command == "list-jobs":
        return list_jobs(args.scheduler, args.flux_allocation)

    if args.backend == "gdb" and args.gdb_path:
        os.environ["STAT_GDB"] = args.gdb_path

    command = [native_binary] + native_settings(args, shlex.join(["STATbin" if direct else "stat-cl"] + argv))
    if args.jobid is not None:
        return attach_job(args.jobid, args.scheduler, args.flux_allocation, command)
    if args.flux_allocation:
        parser.error("--flux-allocation requires --attach-job or --list-jobs in local mode")

    # Append the target last so application arguments keep their original order.
    if args.create is not None:
        command.extend(["-C"] + args.create)
    elif args.serial is not None:
        command.extend(["-I"] + args.serial)
    else:
        host, pid = args.pid
        command.append("%s:%s" % (host, pid) if host else str(pid))

    os.execvp(native_binary, command)


def main():
    """Use the native installation's environment for local work from a pip entry point."""
    from shutil import which

    argv = sys.argv[1:]
    if argv in (["--version"], ["-V"], ["--help"], ["-h"]):
        return run(argv)

    binary = which("STATbin")
    if binary and not has_remote_login_option(argv):
        driver = os.path.join(os.path.dirname(binary), "STAT")
        if os.path.isfile(driver):
            os.execv(driver, [driver, "cl"] + argv)
    return run(argv)
