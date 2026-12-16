# PyStack: CLI launch and direct attach

A small Python workload stays in `main()` → `sampled_wait()` and prints a completion record after sampling.
It needs only Python. All variants omit `-i` to collect function-only Python stacks without child or thread sampling:

- `launch`: `stat-cl -K -C <launcher> <python> ...` creates the MPI or Slurm job through LaunchMON. This checks that
  selecting PyStack preserves launch mode. `ATTACH_SETTLE_SECONDS` gives Python time to start before the first sample.
- `serial`: start one Python process, then use `stat-cl -K -I <pid>` without a job launcher. Under Slurm this process runs
  on the batch node; the configured `PYTHON` must exist there. The surrounding allocation does not set its rank count.

- `slurm-wrapper`: start the same Python program under Bash with `RANK` unset and attach to the running `srun` launcher.
  Bash waits for Python and stays registered as the Slurm task. PyStack uses the inherited `SLURM_PROCID` to find the Python
  process and collects Python and native frames without child sampling. Select this Slurm-only variant explicitly with
  `run-tests.sh --config CONFIG --stat 04:slurm-wrapper`. For a two-node run with two tasks per node, set `NODES=2` and
  `TEST_RANKS_04=4` in the profile.

The container profile runs both variants directly in Docker and, with `--enroot`, inside the bundled Enroot image.
The serial variant starts Enroot locally, sharing the target PID namespace with STAT. Slurm's `SRUN_OPTIONS` apply to the
launch and wrapper variants. Serial attachment does not use `srun` or its Pyxis options.

## Restricted ptrace attachment

On a Linux system with `ptrace_scope=1`, the optional `04:ptrace` variant reuses the serial workload
and its graph checks. The test requires an administrator-configured `STATD` with `cap_sys_ptrace=ep` and the
`getcap` utility. Run it as an ordinary non-root user without `CAP_SYS_PTRACE`, as the CI job does.
The test leaves the installation and system policy unchanged.

```bash
bash tests/integration/run-tests.sh --config tests/integration/config-local-cluster.sh --stat 04:ptrace
```

## Checks

The launch and wrapper variants default to two ranks. Serial always has one. Every snapshot must contain the connected application
path for every expected rank. Completion records establish that the workload continued after STAT detached.
All variants require function names only and reject nonempty source or line attributes other than Graphlib's
`(null)` placeholders. This also keeps function-only output compatible with older STATview installations.
`--plain` checks workload completion without invoking STAT.

```json checks:default
{
  "stdout": {
    "forbidden": ["Traceback", "OpenMPI Python rank registration failed"],
    "counts": [
      {"pattern": "PYTHON_READY rank=\\d+(?![0-9])", "count": "num_ranks"},
      {"pattern": "PYTHON_DONE rank=\\d+(?![0-9])", "count": "num_ranks"}
    ]
  },
  "pystack": {
    "forbidden": ["\\b(?:source|line)\\s*=\\s*\"(?!\\(null\\)\")[^\"]+\""],
    "each_sample": [
      {
        "paths_any": [["<module>", "main", "sampled_wait"]],
        "attribute": "pcount",
        "source": "ranks",
        "count": "num_ranks"
      }
    ]
  }
}
```

[Check syntax](../TEST-CHECKS-FORMAT.md) explains the fields and wildcard matching.
