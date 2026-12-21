# Using the stat-cl Command

## Description

STAT (the Stack Trace Analysis Tool) is a highly scalable, lightweight tool that gathers and merges stack traces from all of the processes of a parallel application.  After running the ` stat-cl ` command, STAT will create a stat\_results directory in your current working directory.  This directory will contain a subdirectory, based on your parallel application's executable name, with the merged stack traces in DOT format.

```{include} stat_options.md
:heading-offset: 1
```

```{include} stat_example.md
:heading-offset: 1
```

(attaching-to-applications-with-restricted-ptrace-permissions)=
## Attaching to Applications with Restricted ptrace Permissions

On some Linux clusters, debuggers such as GDB and STAT cannot attach to an already running process, even when
you own it. If an attachment fails with `Operation not permitted`, `stat-cl --status` shows the local tracing policy and
the permissions on the installed executables. For example, inside a Slurm allocation you can compare the current host
with one allocated compute node.

```bash
stat-cl --status
srun -N1 -n1 stat-cl --status
```

The `hostname` field identifies the host that answered. On a host with restricted tracing and no additional permissions,
the `ptrace` section might look like this:

```json
{
  "hostname": "compute-01",
  "ptrace": {
    "scope": 1,
    "trusted_debuggers": {
      "gdb": ["/usr/bin/gdb", "/usr/local/cuda/bin/cuda-gdb"],
      "pystack": ["/opt/pystack/bin/pystack"]
    },
    "launchmon": {"path": "/opt/launchmon/bin/launchmon", "cap_sys_ptrace": false},
    "statd": {"path": "/opt/stat/bin/STATD", "cap_sys_ptrace": false}
  }
}
```

The `scope` value comes from `sysctl kernel.yama.ptrace_scope`. A value of `1` normally restricts tracing to descendants of
the debugger or processes that explicitly authorize it. With a value of `0`, the usual Linux permission checks apply and
you can use STAT without any further changes. Your cluster support team can advise which debugging options are available.
See [Configuring Tracing Permissions](#configuring-tracing-permissions) for the `cap_sys_ptrace` settings.

(configuring-tracing-permissions)=
### Configuring Tracing Permissions

When you attach to a running parallel job like MPI, the LaunchMON engine attaches to `mpirun` or `srun` on the launcher
host to find the ranks. The STAT daemon (`STATD`) samples the ranks on each compute node. If tracing is restricted on the
launcher or compute hosts, the corresponding executable may need additional permission.

The following diagram shows where `CAP_SYS_PTRACE` is used during a job attach:

```text
stat-cl
└── launchmon  [CAP_SYS_PTRACE]
    ├── Attach to the running mpirun or srun process
    └── STATD  [CAP_SYS_PTRACE on each compute node]
        ├── Dyninst (runs inside STATD)
        ├── GDB
        └── PyStack
```

In this setup, `launchmon` and `STATD` receive `CAP_SYS_PTRACE` through file capabilities. When `STATD` starts GDB or PyStack,
it passes the capability to that debugger. STAT records the allowed debugger paths at build time. This setup assumes a
trusted, read-only installation for the executables and their dependencies. Cluster administrators can review
`scripts/stat_debugger.py` in the STAT source tree to see how STAT validates debugger paths, restricts the launch environment,
and passes the capability to the debugger. Based on it, they can decide whether the permission grant fits their site's security
policy.

This example assumes `/opt/launchmon` and `/opt/stat` are on a filesystem shared by the launcher and compute hosts. The
commands grant and verify the capability once on each shared executable. The example assumes neither file has existing
capabilities because `setcap` replaces the existing set:

```bash
# LaunchMON engine that attaches to mpirun or srun
sudo setcap cap_sys_ptrace=ep /opt/launchmon/bin/launchmon
getcap /opt/launchmon/bin/launchmon

# STAT daemon that samples application ranks
sudo setcap cap_sys_ptrace=ep /opt/stat/bin/STATD
getcap /opt/stat/bin/STATD
```

Each `getcap` command should show the executable path followed by `cap_sys_ptrace=ep`. Neither `stat-cl` nor the application
needs additional privileges.

When a non-root `STATD` forwards this capability, `ptrace.trusted_debuggers` in `stat-cl --status` lists the absolute
paths it accepts for each backend. In the example above, you can switch from GDB to CUDA-GDB with
`--gdb-path /usr/local/cuda/bin/cuda-gdb`. The GUI accepts the same path. STATD rejects unlisted paths and bare
command names before starting the debugger.

If a debugger executable you need is missing, your administrator can add it at build time with `--with-trusted-debuggers`
for the GDB backend. PyStack uses only the executable selected with `--with-pystack`.

```{include} stat_pystack.md
:heading-offset: 1
```
