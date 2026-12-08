# STAT integration tests

Integration tests check native and Python application stacks with local MPI, Slurm, or Flux. The container profile runs
ranks in Docker or nested Enroot; a Slurm site profile can also select Pyxis.
Tests 01–03 form the default matrix; select the remaining tests explicitly.
The numbered order progresses from basic sampling to nested workloads:

| Test | Checks |
| --- | --- |
| [01 MPI ring](01-mpi-ring/README.md) | Stalled rank 1 and waiting peers, including exact rank membership. |
| [02 MPI recursion](02-mpi-recursion/README.md) | Exact recursive frame depth and source information for each rank. |
| [03 MPI/OpenMP](03-mpi-openmp/README.md) | Main-thread paths and complete OpenMP teams, with and without thread sampling. |
| [04 Python CLI](04-python-cli-modes/README.md) | Launch and direct attachment. |
| [05 mpi4py](05-mpi4py/README.md) | MPI Python rank discovery. |
| [06 Python multiprocessing](06-python-multiprocessing/README.md) | Parent and child process stacks. |
| [07 Native PyTorch](07-pytorch-native-compute/README.md) | Python paths into native multiplication. |
| [08 Standalone torchrun](08-torchrun-standalone/README.md) | Local worker ranks without MPI. |
| [09 Distributed PyTorch](09-torchrun-pytorch/README.md) | Training and all-reduce worker paths. |
| [10 PyTorch DataLoader](10-pytorch-multiprocessing/README.md) | Child processes and application threads. |
| [11 Nested launchers](11-pytorch-nested-launch/README.md) | Rank discovery beneath wrappers and torchrun. |
| [17 MPI child processes](17-mpi-child-processes/README.md) | Dyninst parent and child stacks, exact process counts, and child cleanup after detach. |

Each README contains executable JSON expectations. The shared validator checks every
snapshot for rank coverage, connected call paths and expected process/thread counts.
See [check syntax](TEST-CHECKS-FORMAT.md) to change an expectation or recheck saved results.

### Ray workloads

Tests [13](13-ray-tasks/README.md) through [16](16-ray-task-helpers/README.md) exercise tasks, actor roles,
detached actors and task helpers. For a scheduler-free run, install Ray in the workload Python environment
and set `PYTHON` in the local profile to that interpreter. The CI image includes Ray in `/opt/stat-workloads`
for both Docker and Enroot.

```bash
python3 -m venv ray-venv
ray-venv/bin/python -m pip install ray==2.60.1
PYTHON="$PWD/ray-venv/bin/python" bash tests/integration/run-tests.sh \
  --config tests/integration/config-local-cluster.sh 13 14 15 16
```

Use `--plain` to check workload completion or select a single capture such as `16:child-children`.
For Slurm, use the Slurm profile with one node for the full matrix. Tests 13 and 14 also support one driver per node
across multiple nodes. Reserve at least two CPUs per worker slot for test 14, which runs two actors per slot.

## Docker and Enroot

Build the dependency image and install the checkout using the commands in
[the CI image README](../ci-image/README.md). Then run the suite from the checkout root:

```bash
docker run --rm --user 1000:1000 --cap-add SYS_PTRACE --shm-size=256m \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  -e HOME=/tmp -e ENROOT_DATA_PATH=/tmp/enroot/data \
  -e ENROOT_CACHE_PATH=/tmp/enroot/cache -e ENROOT_RUNTIME_PATH=/tmp/enroot/run \
  -v "$PWD:/workspace:ro" -v "$results:/results" stat-ci:deps \
  bash /workspace/tests/integration/run-tests.sh
```

Add `--enroot` to run the same selected tests and variants with application ranks in nested containers.
Without `--enroot`, the application ranks run directly in the outer Docker container. The flag changes where ranks run;
it does not select or skip any tests.
The default matrix has four scenarios: ring, recursion, OpenMP processes and OpenMP threads.
Each uses two samples and waits for successful application completion after detachment.
`--plain` runs the workloads and stdout checks without STAT. Select a subset with `01 02`
or `03:threads`. `--dry-run` lists the selected scenarios without starting programs.

The host must allow ptrace and unprivileged user namespaces, as described in the CI README.

## Python CLI launch and direct attach

[Test 04](04-python-cli-modes/README.md) checks PyStack through `stat-cl -K -C` and `stat-cl -K -I` with a small Python
workload. Select `04` for both variants, or `04:launch` / `04:serial`. It needs no PyTorch or GPU.

## mpi4py launch and attachment

[Test 05](05-mpi4py/README.md) checks MPI rank discovery with a small mpi4py workload. Select `05` for both variants,
or `05:launch` / `05:attach`. With the local profile, it runs through `mpirun` directly without Slurm or torchrun.

## Native PyTorch computation

[Test 07](07-pytorch-native-compute/README.md) repeatedly multiplies CPU tensors to check native ATen frames below
Python application frames. Select `07` with the same launcher and container options as the other Python tests.

## Standalone torchrun

[Test 08](08-torchrun-standalone/README.md) starts a local CPU/Gloo worker group without MPI or Slurm launchers and
attaches to torchrun with `stat-cl -K -I`. Test 08 runs in both Docker and Enroot CI selections.

For Slurm/Pyxis, set `SRUN_OPTIONS` to the image and mount arguments in the site profile. Workload executables must exist
inside that image. `STAT_DOT_TREE` can select a call-tree utility when testing an older STAT installation.

With no test selection, both modes use 01–03. CI explicitly selects **01–11 and 17** in CPU mode
for both Docker and Enroot.
The corresponding commands inside the outer Docker container are:

```bash
# Application ranks directly in Docker.
bash /workspace/tests/integration/run-tests.sh 01 02 03 04 05 06 07 08 09 10 11 17

# The same application scenarios inside nested Enroot containers.
bash /workspace/tests/integration/run-tests.sh --enroot 01 02 03 04 05 06 07 08 09 10 11 17
```

The runner prints the execution profile, sampling mode, rank-container mode and resolved scenario list before running.
Add `--dry-run` to either command to inspect that selection without starting workloads.

The runner records each selected scenario separately and reports all failures
at the end of the matrix.
Python/PyTorch scenarios with readiness records wait for every worker before attaching STAT, with a 90-second startup limit.

## Native tests with Flux

Tests 01–03 can be run in a Flux allocation. Start an interactive allocation and run the suite in the shell it opens:

```bash
flux alloc -N2 -n4
NODES=2 bash tests/integration/run-tests.sh --config tests/integration/config-flux-cluster.sh
```

To reuse an existing allocation from the login node, run `flux jobs`. Find the row for your allocation
and use its `JOBID` in place of `ALLOCATION_ID` below:

```bash
NODES=2 flux proxy ALLOCATION_ID bash tests/integration/run-tests.sh \
  --config tests/integration/config-flux-cluster.sh
```

## Remote Connect integration

From the checkout root on the workload host, run the native tests through remote connect feature as:

```bash
export STAT_PREFIX=/path/to/stat-install
export STAT_TEST_REMOTE_LOGIN=user@localhost
bash tests/integration/run-tests.sh --config tests/integration/config-local-cluster.sh --remote 01 02 03
```

With Ray installed in the workload Python environment, use `--remote 13 15` to check Ray task and detached actor sampling over SSH.

CI step 3.7 runs scenario 12 directly to check the Remote Connect session lifecycle, including detach, shutdown, and client EOF.

### Flux test with Remote Connect

If Flux scheduler is available, one can run tests 01–03 with remote connect with Flux.
From the checkout root on the Flux login host, replace `ALLOCATION_ID` with the two-node allocation's `JOBID`
as shown in [Native tests with Flux](#native-tests-with-flux).

```bash
allocation=ALLOCATION_ID
NODES=2 STAT_TEST_FLUX_ALLOCATION="$allocation" flux proxy "$allocation" \
  bash tests/integration/run-tests.sh --config tests/integration/config-flux-cluster.sh --remote
```
