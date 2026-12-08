# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Define the stat-cl command line for local and Remote Connect sampling.

Both clients consume the same parsed options. The native client passes resolved
settings to STATbin, while the Remote Connect client maps them to session requests.
"""

import argparse
import re
import sys


def split_target_args(argv):
    """Keep everything after -C or -I, including a literal --, out of STAT's parser."""
    for index, arg in enumerate(argv):
        if arg == "--":
            break

        option, equals, first = arg.partition("=")
        if option in ("--create", "--serial"):
            return argv[:index] + [option], ([first] if equals else []) + argv[index + 1:]

        # A target flag may follow other switches in the same token, e.g. -iC.
        match = re.fullmatch(r"(-[vqPmiocwWyaAxSMUGQK]*[CI])(.*)", arg)
        if match:
            suffix = match[2]
            return argv[:index] + [match[1]], ([suffix] if suffix else []) + argv[index + 1:]

    return argv, None


def positive(value):
    """Parse a positive integer that fits in a native signed 32-bit field."""
    number = int(value)
    if not 1 <= number <= 0x7fff_ffff:
        raise argparse.ArgumentTypeError("expected an integer from 1 to 2147483647")
    return number


def unsigned(value):
    """Parse a nonnegative integer that fits in a native unsigned 32-bit field."""
    number = int(value)
    if not 0 <= number <= 0xffff_ffff:
        raise argparse.ArgumentTypeError("expected an integer from 0 to 4294967295")
    return number


def launcher_pid(target):
    """Split a launcher PID into an optional host and a positive process ID."""
    host, separator, pid = target.partition(":")
    if not separator:
        host, pid = "", target

    if (separator and not host) or not pid.isascii() or not pid.isdigit() or not 0 < int(pid) <= 0x7fffffff:
        raise argparse.ArgumentTypeError("expected a positive PID or HOST:PID")
    return host, int(pid)


def serial_process(target):
    """Validate the PID portion and retain the full serial target for STAT."""
    launcher_pid(target.split("@", 1)[-1])
    return target


class SelectSampling(argparse.Action):
    """Preserve native ordering: a detail or trace count after -c selects ordinary sampling."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, self.const if self.nargs == 0 else values)
        namespace.comprehensive = self.dest == "comprehensive"
        if self.dest == "sample_type":
            # Each detail flag sets a bit in the native sample type.
            namespace.frame_details += (self.const,)


class SelectTopology(argparse.Action):
    """Use the last topology flag, including an explicit reset to automatic."""

    def __call__(self, parser, namespace, values, option_string=None):
        namespace.autotopo = False
        namespace.depth = namespace.fanout = namespace.usertopology = None
        setattr(namespace, self.dest, self.const if self.nargs == 0 else values)


class LegacyOptions:
    """Keep the accepted older spellings and their usage notice together."""

    def __init__(self):
        self.replacements = {}

    def add(self, group, short, name, *, legacy=None, **kwargs):
        """Register the short flag and both long spellings on the same argparse action.

        For example, `--sample-individual` also accepts `--sampleindividual`.
        Pass `legacy="dysectapi_batch"` for `--dysect-api-batch` to preserve
        the underscore in the original spelling.
        """
        if legacy is None:
            legacy = name[2:].replace("-", "")
        kwargs.setdefault("dest", legacy)
        spelling = "--" + legacy
        group.add_argument(short, name, spelling, **kwargs)
        self.replacements[spelling] = name

    def report_first(self, stat_args):
        """Report one older spelling from the STAT arguments, in command-line order."""
        for arg in stat_args:
            if arg == "--":
                break
            spelling = arg.partition("=")[0]
            if spelling in self.replacements:
                replacement = self.replacements[spelling]
                print(
                    f"INFO: Options like {spelling} have been renamed. Use {replacement} in this case. "
                    "See 'stat-cl --help'.",
                    file=sys.stderr,
                )
                return


def add_connection_arguments(parser, required=True):
    """Register SSH connection and Flux allocation options."""
    parser.add_argument("--remote-login", required=required, help="SSH login host for Remote Connect")
    parser.add_argument("--remote-prefix", help="STAT installation prefix on the cluster")
    parser.add_argument("--remote-server-host", help="start the server on this host via the login host")
    parser.add_argument("--ssh-option", action="append", default=[], help="SSH option or value (repeatable)")
    parser.add_argument("--flux-allocation", help="Flux allocation containing the application")


def add_queries(parser):
    """Register the mutually exclusive read-only commands."""
    commands = parser.add_mutually_exclusive_group()
    for option in ("--status", "--list-jobs", "--version"):
        names = ("-V", option) if option == "--version" else (option,)
        commands.add_argument(*names, dest="command", action="store_const", const=option[2:])


def add_sampling_options(parser, features, direct, add_legacy_option):
    """Register sample modes and the backends available to this invocation."""
    sample = parser.add_argument_group("Sampling")

    # Local builds report their backends.
    # With Remote Connect, the server checks the requested backend at attach time.
    choices = ["dyninst"]
    if features is None or "pystack" in features:
        choices.append("pystack")
        sample.add_argument(
            "-K", "--pystack",
            dest="backend",
            action="store_const",
            const="pystack",
            help="use the PyStack backend",
        )

    if features is None or "gdb" in features:
        choices.append("gdb")
        sample.add_argument(
            "-G", "--gdb",
            dest="backend",
            action="store_const",
            const="gdb",
            help="use the GDB backend",
        )

        sample.add_argument("--gdb-path", help="GDB or CUDA-GDB executable on the sampling host")
        sample.add_argument(
            "-W", "--with-device-threads",
            action="store_true",
            help="include GPU device stacks with a CUDA-GDB-like debugger",
        )
        add_legacy_option(
            sample, "-Q", "--cuda-quick",
            dest="cuda_quick",
            action=SelectSampling,
            nargs=0,
            const=True,
            help="collect only the top CUDA device frame (requires --with-device-threads)",
        )

    parser.set_defaults(cuda_quick=False, gdb_path=None, with_device_threads=False)
    sample.add_argument("--backend", choices=choices, help="stack collection backend")

    sample.add_argument("--native", action="store_true", help="include native frames with PyStack")
    sample.add_argument(
        "--with-children",
        action="store_true",
        help="include descendants with Dyninst or PyStack",
    )

    add_legacy_option(
        sample, "-w", "--with-threads",
        dest="with_threads",
        action="store_true",
        help="sample host helper threads as well as the main thread",
    )

    add_legacy_option(
        sample, "-y", "--python-trace",
        dest="python_trace",
        action="store_true",
        help="decode legacy CPython interpreter frames with Dyninst",
    )

    # Keep the OpenMP spelling accepted even when this build leaves it out of help.
    openmp_help = "translate OpenMP stacks to logical application frames"
    add_legacy_option(
        sample, "-o", "--with-openmp",
        dest="with_openmp",
        action="store_true",
        help=openmp_help if features is None or "openmp" in features else argparse.SUPPRESS,
    )

    add_legacy_option(
        sample, "-U", "--count-rep",
        action="store_true",
        help="retain the count and one representative per edge",
    )

    # The last mode, detail, or trace-count option determines whether sampling is comprehensive.
    sample.add_argument(
        "-c", "--comprehensive",
        action=SelectSampling,
        nargs=0,
        const=True,
        help="collect four detail views and an accumulated function-only graph (default)",
    )

    for short, name, detail in [
        ("-P", "--with-pc", "function and pc"),
        ("-m", "--with-module-offset", "module offset"),
        ("-i", "--with-line", "function and line"),
    ]:
        add_legacy_option(
            sample, short, name,
            dest="sample_type",
            action=SelectSampling,
            nargs=0,
            const=detail,
        )

    sample.add_argument(
        "-t", "--traces",
        dest="samples",
        type=positive,
        action=SelectSampling,
        default=10,
        help="number of ordinary traces; overrides an earlier --comprehensive",
    )

    add_legacy_option(
        sample, "-S", "--sample-individual",
        action="store_true",
        help="save each snapshot in addition to the final graph",
    )

    add_legacy_option(
        sample, "-T", "--trace-freq",
        dest="trace_frequency",
        type=unsigned,
        default=100,
        metavar="MS",
        help="run time between ordinary snapshots in milliseconds (default: 100)",
    )

    # Direct STATbin calls default to zero retries. The stat-cl wrapper defaults to five.
    sample.add_argument(
        "-r", "--retries",
        dest="num_retries",
        type=unsigned,
        default=0 if direct else 5,
        help="number of stack-walk retries (default: 5)",
    )

    add_legacy_option(
        sample, "-R", "--retry-freq",
        dest="retry_freq",
        type=unsigned,
        default=100,
        metavar="US",
        help="delay between native stack-walk retries in microseconds (default: 100)",
    )

    add_legacy_option(
        sample, "-H", "--max-daemon-threads",
        dest="max_threads_per_daemon",
        type=positive,
        default=512,
        help="thread tracking capacity per daemon",
    )

    sample.add_argument(
        "-s", "--sleep",
        type=positive,
        default=0,
        metavar="SECONDS",
        help="seconds to run before attach or after launch",
    )


def add_topology_options(parser, add_legacy_option):
    """Register communication tree shape and daemon placement."""
    topology = parser.add_argument_group("Communication tree")

    add_legacy_option(
        topology, "-a", "--auto-topo",
        action=SelectTopology,
        nargs=0,
        const=True,
        help="select communication tree shape automatically",
    )

    topology.add_argument("-d", "--depth", type=positive, action=SelectTopology, help="communication tree depth")
    add_legacy_option(
        topology, "-f", "--fan-out",
        type=positive,
        action=SelectTopology,
        help="maximum children per tree node",
    )

    add_legacy_option(
        topology, "-u", "--user-topology",
        action=SelectTopology,
        help="communication nodes per tree layer, separated by dashes",
    )

    add_legacy_option(
        topology, "-A", "--app-nodes",
        dest="cp_policy",
        action="store_const",
        const="share app nodes",
        help="allow communication processes on application nodes",
    )

    topology.add_argument(
        "-x", "--exclusive",
        dest="cp_policy",
        action="store_const",
        const="exclusive",
        help="use separate communication nodes",
    )

    topology.add_argument("-n", "--nodes", help="list of communication nodes")
    add_legacy_option(
        topology, "-N", "--nodes-file",
        help="file of communication nodes on the frontend host",
    )

    topology.add_argument(
        "-p", "--procs",
        type=positive,
        help="maximum communication processes per node",
    )

    add_legacy_option(
        topology, "-z", "--daemons-per-node",
        type=positive,
        default=1,
        help="STAT daemons per application node",
    )


def add_output_options(parser, add_legacy_option):
    """Register result paths and diagnostic settings."""
    output = parser.add_argument_group("Results and diagnostics")

    add_legacy_option(
        output, "-j", "--job-id",
        dest="output_job_id",
        help="include this ID in the frontend results directory name",
    )

    output.add_argument(
        "-D", "--daemon",
        dest="tool_daemon_path",
        help="path to the STAT daemon on the cluster",
    )

    output.add_argument(
        "-F", "--filter",
        dest="filter_path",
        help="path to the MRNet filter library on the cluster",
    )

    output.add_argument(
        "-l", "--log",
        choices=("FE", "BE", "CP", "SW", "SWERR"),
        action="append",
        default=[],
        help="enable diagnostics for this component (repeatable)",
    )

    add_legacy_option(output, "-L", "--log-dir", help="log directory on the frontend host")
    add_legacy_option(
        output, "-M", "--mrnet-printf",
        action="store_true",
        help="use MRNet printing for diagnostic logs",
    )

    output.add_argument(
        "-v", "--verbose",
        dest="verbosity",
        action="store_const",
        const="full",
        help="enable full diagnostics",
    )

    output.add_argument(
        "-q", "--quiet",
        dest="verbosity",
        action="store_const",
        const="error",
        help="show only errors",
    )

    # Remote Connect result formatting is independent of diagnostic verbosity.
    output.add_argument(
        "--response-detail",
        choices=("summary", "paths", "full"),
        help="level of detail in Remote Connect JSON output",
    )

    output.add_argument("--output-dir", help="client directory for downloaded graphs and response.json")


def parse_options(argv, features=None, direct=False):
    """Parse the CLI and leave application arguments after -C or -I intact."""
    parser = argparse.ArgumentParser(
        prog="stat-cl",
        allow_abbrev=False,
        description="Sample locally or use Remote Connect with --remote-login.",
    )
    add_connection_arguments(parser, required=False)
    add_queries(parser)

    parser.set_defaults(
        command="sample",
        backend="dyninst",
        sample_type="function only",
        frame_details=(),
        comprehensive=not direct,
        verbosity="stdout",
        cp_policy="none" if direct else "share app nodes",
    )

    parser.add_argument("--scheduler", choices=("auto", "slurm", "flux"))

    targets = parser.add_mutually_exclusive_group()
    targets.add_argument(
        "--attach-job",
        dest="jobid",
        metavar="JOBID",
        help="sample an application by scheduler job ID",
    )

    targets.add_argument(
        "-I", "--serial",
        nargs=argparse.REMAINDER,
        metavar="PROCESS",
        help="attach directly to one or more processes",
    )

    targets.add_argument(
        "-C", "--create",
        nargs=argparse.REMAINDER,
        metavar="ARG",
        help="launch the remaining command and its arguments",
    )

    targets.add_argument("pid", nargs="?", type=launcher_pid, metavar="[HOST:]PID")

    legacy = LegacyOptions()
    add_sampling_options(parser, features, direct, legacy.add)
    add_topology_options(parser, legacy.add)
    add_output_options(parser, legacy.add)

    if features is None or "dysect" in features:
        # Recognize the native flags in Remote Connect mode so we can explain the local-only restriction.
        native_help = features is not None
        legacy.add(
            parser, "-X", "--dysect-api",
            metavar="SESSION",
            help="run the specified DySect session" if native_help else argparse.SUPPRESS,
        )

        legacy.add(
            parser, "-b", "--dysect-api-batch",
            legacy="dysectapi_batch",
            type=positive,
            metavar="SECONDS",
            help="set the DySect batch timeout" if native_help else argparse.SUPPRESS,
        )

        legacy.add(
            parser, "-Y", "--dysect-api-arg",
            legacy="dysectapi_arg",
            action="append",
            help=argparse.SUPPRESS,
        )

    # Parse only STAT options so a launched command can use its own flags and literal --.
    stat_args, target_args = split_target_args(argv)
    args = parser.parse_args(stat_args)

    # Validate serial targets and pass the launched command its original arguments.
    if target_args is not None:
        if args.serial is not None:
            try:
                args.serial = [serial_process(target) for target in target_args]
            except argparse.ArgumentTypeError as exc:
                parser.error(str(exc))
        else:
            args.create = target_args

    if args.remote_login and any(
        getattr(args, name, None) is not None
        for name in ("dysectapi", "dysectapi_batch", "dysectapi_arg")
    ):
        parser.error("Remote Connect does not support DySect. Run stat-cl directly on the cluster.")

    has_target = any(value is not None for value in (args.jobid, args.pid, args.serial, args.create))
    if args.command == "sample" and not has_target:
        parser.error("specify a launcher PID, --attach-job, --serial or --create")

    if args.command != "sample":
        # Once the target boundary is known, reject unrelated flags on read-only queries.
        query = argparse.ArgumentParser(prog=parser.prog, allow_abbrev=False)
        add_queries(query)
        add_connection_arguments(query, required=False)
        if args.command == "list-jobs":
            query.add_argument("--scheduler", choices=("auto", "slurm", "flux"))
        query.parse_args(argv)

    if args.jobid == "":
        parser.error("--attach-job requires a job ID")
    if args.create == [] or args.serial == []:
        parser.error("--create and --serial require a target")

    if args.native and args.backend != "pystack":
        parser.error("--native requires --backend pystack")
    if args.with_children and args.backend == "gdb":
        parser.error("--with-children requires the Dyninst or PyStack backend")

    if args.gdb_path is not None and (args.backend != "gdb" or not args.gdb_path.strip()):
        parser.error("--gdb-path requires a nonempty path and --backend gdb")
    if args.with_device_threads and args.backend != "gdb":
        parser.error("--with-device-threads requires --backend gdb")
    if args.cuda_quick and not args.with_device_threads:
        parser.error("--cuda-quick requires --with-device-threads")

    if args.scheduler and args.jobid is None and args.command != "list-jobs":
        parser.error("--scheduler requires --attach-job or --list-jobs")
    if args.flux_allocation and args.scheduler == "slurm":
        parser.error("--flux-allocation requires Flux")

    # An allocation ID identifies Flux even when the scheduler was left on auto.
    args.scheduler = "flux" if args.flux_allocation else args.scheduler or "auto"

    if not args.remote_login and (
        args.remote_prefix or args.remote_server_host or args.ssh_option or args.output_dir or args.response_detail
    ):
        parser.error("SSH connection and download options require --remote-login")

    legacy.report_first(stat_args)
    return args, parser


def native_settings(args, invocation):
    """Serialize resolved settings for STATbin; option order has already been applied."""
    pairs = [
        ("r", args.num_retries),
        ("R", args.retry_freq),
        ("T", args.trace_frequency),
        ("t", args.samples),
        ("H", args.max_threads_per_daemon),
        ("z", args.daemonspernode),
        ("backend", args.backend),
    ]

    # Omit unset overrides so STATbin keeps its native defaults.
    for key, value in (
        ("j", args.output_job_id),
        ("D", args.tool_daemon_path),
        ("F", args.filter_path),
        ("s", args.sleep),
        ("p", args.procs),
        ("N", args.nodesfile),
        ("n", args.nodes),
        ("L", args.logdir),
        ("d", args.depth),
        ("f", args.fanout),
        ("u", args.usertopology),
        ("X", getattr(args, "dysectapi", None)),
        ("b", getattr(args, "dysectapi_batch", None)),
    ):
        if value:
            pairs.append((key, value))

    pairs.extend(("Y", value) for value in getattr(args, "dysectapi_arg", None) or [])
    pairs.extend(("l", value) for value in args.log)

    # STATbin expects a key/value pair even for a flag without an argument.
    for key, enabled in (
        ("S", args.sampleindividual),
        ("native", args.native),
        ("children", args.with_children),
        ("w", args.with_threads),
        ("W", args.with_device_threads),
        ("o", args.with_openmp),
        ("y", args.python_trace),
        ("U", args.countrep),
        ("M", args.mrnetprintf),
        ("Q", args.cuda_quick),
        ("P", "function and pc" in args.frame_details),
        ("m", "module offset" in args.frame_details),
        ("i", "function and line" in args.frame_details),
        ("c", args.comprehensive),
        ("v", args.verbosity == "full"),
        ("q", args.verbosity == "error"),
    ):
        if enabled:
            pairs.append((key, ""))

    if args.cp_policy != "none":
        pairs.append(("x" if args.cp_policy == "exclusive" else "A", ""))

    return ["--resolved-settings", invocation] + [str(item) for pair in pairs for item in pair] + ["--"]
