# PyStack: Ray function tasks

[test.py](test.py) starts a local Ray instance on each selected node. Each driver submits concurrent calls to the
same `@ray.remote` function, `compute()`, then waits in `ray.get()` for their results. Each task spends 20 seconds
in a CPU loop on a separate worker. No GPU, actor, or application-created helper is needed.

We check that attaching STAT to the local driver or Slurm launcher finds both sides of the work: the driver waiting for
results and the Ray workers executing the application function on every node. Neither `-w` nor `--with-children` is needed.

The [runner](run.sh) defaults to `NODES=1` and `WORKERS_PER_NODE=4`. It starts one driver per node, so
`NODES` also determines the number of launcher ranks. Ray clusters are local to each driver; this fixture tests
STAT's capture across nodes, not Ray task scheduling across nodes. See [test 16](../16-ray-task-helpers/README.md)
for a workload that uses one Ray cluster spanning multiple nodes.

The sampled execution state could look like this (intermediate frames omitted):

```text
Example: 1 Slurm task, 1 Ray driver, 4 Ray workers on one node

/
|-- ray:driver
|   `-- main@test.py -> ... -> get@worker.py       (driver waiting for the four results)
`-- ray:worker
    `-- ... -> compute@test.py                    (four worker PIDs in the same CPU loop)
```

The worker branch groups stacks by call path, not by task ID. Workers sampled on different source lines in
`compute()` can appear as separate leaves; neither the number of leaves nor the launcher rank counts workers.

## Checks

The runner waits for all workers, then starts the compute window on every node and samples once.
The shared validator checks the workload output and the process count (`pcount`) on each sampled call path.

```json checks:default
{
  "stdout": {
    "forbidden": ["Traceback"],
    "counts": [
      {"pattern": "READY task=[0-9]+ ", "count": "num_ranks * num_workers"},
      {"pattern": "DONE task=[0-9]+ iterations=[1-9][0-9]*\\b", "count": "num_ranks * num_workers"}
    ]
  },
  "pystack": {
    "each_sample": [
      {"paths_any": [["ray:driver", "*", "main@test.py:*", "*", "get@worker.py:*"]],
       "attribute": "pcount", "count": "num_ranks"},
      {"paths_any": [["ray:worker", "*", "compute@test.py:*"]],
       "attribute": "pcount", "count": "num_ranks * num_workers"}
    ]
  }
}
```

This means:

- **`ray:driver`**: one process per launcher rank submits tasks and waits in `ray.get()`.
- **`ray:worker`**: paths to `compute()` must cover every launcher rank and total `NODES × WORKERS_PER_NODE` processes.
- Workers share their driver's rank; the validator sums `pcount` across matching source lines.
- Each task must report completion with a positive iteration count.

[Check syntax](../TEST-CHECKS-FORMAT.md) explains the fields and wildcard matching.
