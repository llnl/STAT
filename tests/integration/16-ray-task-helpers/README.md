# PyStack: Ray task helpers

[ray_compute_tasks.py](ray_compute_tasks.py) runs ordinary Ray function tasks in two phases across separate variants. Each task waits while
a Python subprocess computes a sum in the first phase, then while a thread in the Ray worker computes in the second.
Unlike example 14, these are remote functions, not actors. No GPUs are needed.

The [runner](run.sh) uses one driver on one node, with four Ray workers by default.
`WORKERS_PER_NODE` changes the worker count. Each helper writes a readiness record so the runner can sample the
right phase without guessing from a startup delay. For manual runs on an external Ray cluster, put
`../lib/ray_test_sync.py` on each node's Python path or stage it alongside the two workload scripts.

## Checks

Every graph must contain the driver in `ray.get()` and all workers in `compute()`. The shared validator checks
helper visibility and ownership separately: a child has two process levels, while an in-process thread has one.

| Phase | Default | `--with-children` | `-w` | Both flags |
|---|---|---|---|---|
| Child | No helper | Child processes | No helper | Child processes |
| Thread | No helper | No helper | Worker threads | Worker threads |

### Common checks

```json checks:default
{
  "stdout": {"counts": [{"pattern": "DONE (child|thread) ", "count": 1}]},
  "pystack": {
    "each_sample": [
      {"paths_any": [["ray:driver", "*", "get@worker.py:*"]], "ranks": [0], "attribute": "pcount", "count": 1},
      {"paths_any": [["ray:worker", "*", "compute@ray_compute_tasks.py:*"]],
       "attribute": "pcount", "count": "num_ranks * num_workers"}
    ]
  }
}
```

### No helper

```json checks:no-helper
{
  "pystack": {"forbidden": ["function=\\\"child_compute\\\"", "function=\\\"thread_compute\\\""]}
}
```

### Child subprocess

```json checks:child-helper
{
  "pystack": {
    "forbidden": ["function=\\\"thread_compute\\\""],
    "each_sample": [
      {"paths_any": [["ray:worker", "*", "child_compute@helper_work.py:*"]],
       "attribute": "pcount", "count": "num_ranks * num_workers", "process_depth": 2}
    ]
  }
}
```

### Worker thread

```json checks:thread-helper
{
  "pystack": {
    "forbidden": ["function=\\\"child_compute\\\""],
    "each_sample": [
      {"paths_any": [["ray:worker", "*", "thread_compute@helper_work.py:*"]],
       "attribute": "tcount", "count": "num_ranks * num_workers", "process_depth": 1}
    ]
  }
}
```

[Check syntax](../TEST-CHECKS-FORMAT.md) explains path, process, and thread counts.
