(ray-support)=
# Ray Support: Process Discovery and Sampling

## Overview

[Ray](https://github.com/ray-project/ray) is a distributed execution framework used for model training, inference,
and data processing. A Ray cluster runs on one or more compute nodes. On each node, a process called the
**raylet** starts and manages the local **worker processes** that execute application code.

The application's Python **driver** can start a local cluster or connect to an existing one. When the driver
submits a **task**, a worker on one of the nodes runs the remote function. When the driver creates an **actor**,
one worker hosts that object and runs its methods, so its state persists between calls.

STAT's PyStack backend discovers the driver and active Ray workers on the nodes covered by a launcher attach.
It samples both task workers and actors, even when they are not descendants of the driver. For example, the
driver's stack can show it waiting in `ray.get()`, while an actor's stack shows a model forward pass.
STAT excludes idle pool workers (`ray::IDLE`) and runtime services such as the raylet and dashboard from the
application graph. A worker blocked inside a task or actor method is still sampled as it has work assigned to it.

Default attach covers the primary application processes, consistent with torchrun. The existing flags remain
independent: `--with-children` adds application subprocesses and `-w` adds thread stacks. A launcher attach does
not enumerate the entire Ray cluster or Slurm allocation to avoid showing unnecessary empty processes.

## Process Classification and Sampling Scope

A training driver that starts Ray locally can have the following process tree. PIDs are illustrative:

```text
100  Python driver
|-- 101  DataLoader worker started by the driver
|-- 102  Ray dashboard
`-- 103  raylet
    |-- 104  ray::Trainer.train
    |   `-- 105  checkpoint writer started by the actor
    `-- 106  ray::IDLE
```

STAT classifies each process by its role in the workload. The classification determines whether STAT samples it
by default and where its stack appears in the graph.

| Example | Classification | When sampled | Where the stack appears |
| --- | --- | --- | --- |
| Driver (100) | Primary application process | By default | `ray:driver` |
| Trainer actor (104) | Primary Ray worker | By default | `ray:worker` |
| DataLoader and writer (101, 105) | Application child processes | With `--with-children` | Under the driver or actor |
| Threads in a selected process | In-process threads | With `-w` | Under that process, with a `thread:` label |
| Dashboard and raylet (102, 103) | Ray runtime services | Excluded | No application stack |
| Worker titled `ray::IDLE` (106) | Idle pool worker | Excluded | No application stack |

Active Ray workers are primary targets because they execute application work. The raylet identifies them but is not
itself an application target. An actor waiting **inside** a method still contributes its stack; an idle pool worker
does not. Application subprocesses are optional so default sampling stays focused on the driver and active workers.

Without `-w`, PyStack selects one preferred stack per process. With both `--with-children` and `-w`, it also
samples threads in the selected children. Remote Connect calls the thread option `--with-threads`.

The graph does not currently show a runtime, idle, or unclassified bucket. A missing worker is not shown as idle.
If completeness matters, compare the graph's process counts with the workload's worker records.

## Representation

Ray does not assign its workers MPI-style ranks. A distributed training framework may assign a rank within its
own process group, but that is not the rank shown in STAT. The bracketed ranks in a STAT graph come from the launcher.
For example, if one Slurm task starts a driver and four Ray workers run under that task, all five processes appear
under launcher rank `[0]`. The graph distinguishes the driver from the workers by role and counts the processes
that contributed to each call path.

- **Role:** `ray:driver` groups stacks from drivers that submit work. `ray:worker` groups stacks from processes
  executing remote functions or actor methods.
- **Edge label:** In STAT-GUI, `X:[rank list]xY` means that **X launcher ranks** contributed to this edge and
  **Y distinct processes** contributed across those ranks. The GUI omits `xY` when the process count equals the
  rank count. In these examples Slurm starts one driver per node, so driver and rank counts happen to agree.
- **Process and thread paths:** A second `process:` node below a worker represents an application subprocess
  sampled with `--with-children`. A `thread:` node added by `-w` is a thread in that process, not another PID.

These abbreviated trees use **STAT-GUI edge labels** from captures of the [Ray task example][tasks].
`stat-dot-tree` shows the same process count suffix after the rank list, for example `[0]x4`.

**One node, four workers.** The driver waited for results while all four workers ran the same function:

```text
/
|-- 1:[0]    ray:driver -> ... -> get_objects
`-- 1:[0]x4  ray:worker -> ... -> compute
```

**Two nodes, six workers.** Three workers ran on each node. Their common path split at two lines in `compute()`:

```text
/
|-- 2:[0-1]    ray:driver -> ... -> get_objects
`-- 2:[0-1]x6  ray:worker -> ... -> main_loop
    |-- 2:[0-1]x5  compute @ test.py:25
    `-- 1:[0]      compute @ test.py:26
```

**Two nodes, six workers, two children per worker.** This variant adds an external test script, `subprocess_helper.py`,
not included in example 13. Each worker starts two copies. With `--with-children`, their stacks branch below the worker.
The tree uses the script's current name; the original DOT records it as `batch_helper`.

```text
/
|-- 2:[0-1]     ray:driver -> ... -> get_objects
`-- 2:[0-1]x18  ray:worker -> process:cmd:ray_compute
    |-- 2:[0-1]x6   ... -> compute -> compute_loop
    `-- 2:[0-1]x12  process:cmd:subprocess_helper -> ... -> prepare_batch
```

Here `x18` counts six workers **plus** twelve children, not eighteen Ray workers. The merged graph shows twelve
helpers in total; the workload's PID records, not the edge label, establish that each worker started exactly two.

## Backend Implementation

STAT recognizes Ray **within a local attach target**, not by declaring an entire allocation a Ray job. The backend
already knows which hosts and launcher tasks to sample. On each local target it follows this sequence:

1. **Process ancestry.** [Process-tree discovery][process-tree] finds a local raylet by executable.
   This path works without Slurm cgroups. For MPI the launcher already provides the task hosts and PIDs;
   for torchrun the local agent's children usually lead to the work. Ray needs another lookup when that ancestry breaks.
2. **Slurm task recovery.** If the startup process exits, the live raylet can
   be adopted by PID 1 (or a nearer subreaper). Its workers keep their PIDs. At a recognized Slurm task boundary,
   STAT can check PID 1's direct children for a raylet in the **same full task cgroup**. A path such as
   `/job_42/step_0/task_3` is useful; matching just the job or step could select another task's raylet.
   If no task scope is recognized, this check is skipped, not a reason to reject the job.
3. **Exclusive-node fallback.** If neither scoped search finds a raylet,
   a recognizable Ray driver or service in the target tree permits searching for same-user raylets on that node.
   A neighboring raylet alone does not establish that the target uses Ray. This covers a separate step on the
   same node or a raylet adopted by a subreaper. It can also pick up another cluster owned by the same user.
   `assume_exclusive_alloc=False` disables this fallback in the discovery API; it is not a CLI option today.
4. **Target selection.** [Runtime discovery][runtime] picks active Python workers directly
   under the raylet and a Python driver outside its worker pool. It returns the selected PIDs with their roles and
   the subtrees to skip. The sampler walks Python children only when requested, separately for each selected PID.
   This keeps a worker from appearing once as an application worker and again as a descendant of the driver.
5. **Stack collection and merge.** The [PyStack adapter][adapter] adds `ray:driver` or `ray:worker` to the corresponding
   process paths. The [STAT parser][parser] uses process markers to keep reading after the first stack. Without
   that distinction, a default capture could stop after the first process as if later stacks were extra threads.

### How STAT places a process stack under its driver or worker

Consider the training driver that starts a DataLoader and submits work to a Trainer actor. The actor starts its
own checkpoint writer. A default capture shows the driver and actor as separate application processes. With
`--with-children`, the loader belongs under the driver, and the writer belongs under the actor. Following every
descendant of the driver would also reach the actor through the raylet and count the actor a second time.

To avoid that, STAT first selects the driver and active workers, then looks for children of each **separately**.
In the example, the search from driver 100 skips the dashboard and stops at raylet 103. The search from actor 104
starts at the actor itself, so it can find writer 105 without adding the raylet to the graph.

The [PyStack adapter][adapter] records three values for each selection: the **PID to sample**, the **PID whose
branch the stack belongs under**, and the **Ray role** that labels that branch. A driver or worker owns its own
branch; its children inherit that branch and role:

| Process to sample | Owning PID | Role in the graph | When selected |
| --- | --- | --- | --- |
| Driver (100) | 100 | `ray:driver` | Default |
| Trainer actor (104) | 104 | `ray:worker` | Default |
| DataLoader (101) | 100 | `ray:driver` | With `--with-children` |
| Checkpoint writer (105) | 104 | `ray:worker` | With `--with-children` |

In code, `discover_targets()` identifies the primary processes and the subtrees to skip. `_runtime_targets()`
builds the records above, and `_trace_discovered_processes()` passes each one to PyStack for sampling.
The `-w` flag changes which threads are sampled inside those PIDs, not which branch owns them.

A STAT result can be incomplete if discovery misses an application process or if PyStack cannot sample one.
A missed process is absent from the graph without a warning. If sampling fails, STAT reports the affected PIDs
on stderr and keeps the stacks it collected. If no selected process can be sampled, STAT returns an error instead.

We plan to add an option to discover all processes owned by the user on the sampled nodes and attempt to collect
stacks from each process the backend supports. Comparing that inventory with the default graph would show whether
an expected worker was present but not selected, and allow inspection of its stack even if STAT did not recognize its role.

### How STAT recognizes Ray drivers and workers

In the example above, STAT needs the stack of the driver (100) that submitted the training call and the actor
worker (104) executing it. Both processes host Ray's **CoreWorker**: the component that submits work in the
driver and executes it in the worker.

STAT uses the process tree to identify candidate drivers and workers. A `ray::` title does not confirm the role:
Ray services can use that prefix too. STAT therefore checks the candidate PID for one of two signs of CoreWorker:

- **Open core log:** match a filename such as `python-core-worker-<id>_104.log` to the PID encoded in it. STAT checks
  file descriptors, not the contents. If a container sees PID 104 but the host sees PID 42000, STAT inspects
  `/proc/42000/fd` and uses the last PID from `NSpid` to match the filename. A child that inherited the log fails
  the filename/PID check.
- **No matching log:** look for CoreWorker's `worker.io` and `worker.user_obj` thread names in procfs. The latter
  is truncated by Linux. This was needed for runs with logging to stderr. STAT is reading thread metadata here;
  it does not need `-w` or collect thread stacks to identify a worker.

These signals are heuristics tied to Ray's implementation, not an identity API. If neither signal is available,
the PID isn't promoted. If discovery recognizes no Ray targets, ordinary PyStack discovery takes over, which
does not search the whole allocation. If only some targets are recognized, the result can be a partial Ray graph
without an explicit missing-worker entry. STAT does not import Ray, connect to its control plane, or depend on
NeMo-RL framework role names. The Ray-specific rules live in the runtime discovery module; stack collection and
graph merging stay in the existing backend.

## Capture Examples

### One launcher rank, four Ray workers

In the [single-node example][tasks], Slurm launches one Python driver at rank 0. The driver submits four calls to
`compute.remote(...)` and waits in `ray.get(jobs)` while four Ray workers run `compute()` on the same node.
A driver-only stack would show the wait but not whether the workers were computing. A default STAT capture should
show both sides under rank 0, without `--with-children` or `-w`. On the host running `srun`, the command is:

```bash
stat-cl --pystack -t 1 -i "$launcher_pid"
```

Here `launcher_pid` is the running launcher's Linux PID, not the Slurm job ID or the raylet PID. The fixture waits
for task readiness so the intended call paths are present at capture time; STAT itself does not require that signal.

```text
/
|-- ray:driver [0] -> process:cmd:test -> main -> get
`-- ray:worker [0] -> process:cmd:ray_compute -> ... -> compute
```

The driver path has `pcount=1` and the worker paths total `pcount=4`. If workers stop at different source lines,
the count can split across edges. In STATview, `[0]x4` means four processes contributed under launcher rank 0;
it does not identify four Slurm tasks, four training ranks, or four GPUs.

A child path has two `process:` levels in the helper fixtures: the actor or task worker, then its subprocess.
A thread stays at one process level and gets a `thread:` label. The [integration checks][checks] verify this
distinction with `process_depth`, `pcount`, and `tcount`, rather than relying on a helper's function name alone.

### How STAT finds detached Ray actors

A Ray **actor** is a Python object whose methods run in a dedicated worker process. **Detached** describes its lifetime:
when a driver creates an actor with `lifetime="detached"`, Ray keeps the actor alive after that driver exits.
In this example, a second driver connects to the same Ray cluster and namespace, looks up the actor by name with
`ray.get_actor(name)`, and calls a method on the existing object. It does not start a new worker process.

For STAT, the key distinction is between the **caller** and the **process parent**. The second driver may be waiting
in `ray.get()`, but the actor worker is still supervised by its raylet. If that raylet is outside the driver's process
tree, walking the driver's children cannot reach the worker. Detachment itself does not change the worker's parent PID.

In the [detached actor capture][detached], the raylet also belonged to a different Slurm step on the same exclusive
node, so matching the driver's task cgroup could not find it either. STAT recognized the driver, found the same user's
local raylet through the exclusive-node fallback, and sampled its active workers as primary targets. The default
graph showed one driver in `ray.get()` and two workers in `work()`. A driver-only graph would have missed both
actors despite successfully sampling the launcher target. This checks cross-step discovery on one node, not whether
a raylet reparented to PID 1 can be recovered by its task cgroup.

### Reading worker stacks across nodes: Ray and NeMo RL

When a Ray driver waits in `ray.get()`, its stack shows where it requested results, but not what the workers on
other nodes are doing. In this two-node run, one driver submitted work to Trainer and Generator actors on both
nodes. Both nodes belonged to the same `srun` step, so attaching to that launcher captured the waiting driver
and both groups of actors in one graph (intermediate frames omitted):

```text
/
|-- ray:driver [0]
|   `-- process:cmd:test -> main -> get -> get_objects
`-- ray:worker [0-1]
    |-- process:cmd:ray_generator -> generate -> run_batch -> wait
    `-- process:cmd:ray_trainer -> train_step -> run_batch -> wait
```

The driver's `get_objects` frame appears only on launcher rank `[0]`. Both actor paths include `[0-1]`:
each node contributed a Generator in `generate()` and a Trainer in `train_step()`. Both methods reached
`run_batch() -> wait()`. Those rank labels identify where STAT sampled the stacks, not ranks assigned by Ray.
By contrast, setting `NODES=2` on example 14 starts an independent local driver on each node.

In NeMo RL, policy workers compute model outputs and generation workers produce responses. Both can be present
even when only one group is doing model work. Here the driver was waiting for log probabilities:

```text
ray:driver
  ... -> get_logprobs -> get_all_worker_results -> get
ray:worker
  process:cmd:ray_megatronpolicyworker
    ... -> get_logprobs -> megatron_forward_backward -> forward_step
  process:cmd:ray_vllmgenerationworker
    ... -> _report_usage_worker
```

The driver was waiting for policy results. The Megatron path reached a forward step; the shown vLLM stack was
a background thread, not evidence that generation was active. A capture from the phase of interest gives more
useful evidence about a possible stall than the worker label alone.

A vLLM branch showing a reporting thread is different from **no vLLM branch at all**. In the first case, STAT
sampled the process. In the second, check which nodes the attach covered before concluding anything about generation.
Unlike the single-`srun` example above, the split-step NeMo RL run started its head and worker nodes in separate
Slurm steps. Attaching only to the head step could not show workers on the other step's nodes.

## Open Issues and Future Improvements

Future work focuses on finding the right processes across Slurm steps and making the resulting graph easier to interpret.

- **Whole-job capture.** Look into attaching by Slurm job ID so one capture can cover several steps. The graph needs
  to keep task 0 in one step distinct from task 0 in another.
- **Discovery on shared nodes.** Look for a way to tell which job owns a raylet when one user runs several jobs
  on a node. The discovery API already lets callers disable the same-user fallback; consider exposing that in the CLI.
- **Worker identification across Ray versions.** Look for a local way to recognize a worker even if Ray changes its
  log filenames or thread names, without importing Ray or querying the cluster.
- **Process inventory.** Add an opt-in view of all user-owned processes on the sampled nodes so a missing worker can
  be compared with the default graph. On shared nodes, that view may also include processes from the user's other jobs.
- **Application labels.** Explore how to show training or inference ranks, GPU IDs, and execution phases when the
  application supplies them, without making process discovery depend on a particular framework.

[tasks]: https://github.com/llnl/STAT/blob/develop/tests/integration/13-ray-tasks/README.md
[detached]: https://github.com/llnl/STAT/blob/develop/tests/integration/15-ray-detached-actors/README.md
[process-tree]: https://github.com/llnl/STAT/blob/develop/scripts/stat_pystack_process_tree.py
[runtime]: https://github.com/llnl/STAT/blob/develop/scripts/stat_pystack_runtime_discovery.py
[adapter]: https://github.com/llnl/STAT/blob/develop/scripts/stat_py_stack.py
[parser]: https://github.com/llnl/STAT/blob/develop/src/STAT_PyStack.C
[checks]: https://github.com/llnl/STAT/blob/develop/tests/integration/TEST-CHECKS-FORMAT.md
