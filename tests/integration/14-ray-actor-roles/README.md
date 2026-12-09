# PyStack: Ray actor roles

[test.py](test.py) runs two groups of Ray actors. Trainers wait in `train_step()` and generators wait in `generate()`.
Each actor starts a `monitor_progress()` thread and a `prepare_batch()` subprocess. The waits make the stacks stable
for sampling; the fixture needs no model, dataset, or GPU.

We check that STAT finds the driver waiting in `ray.get()` and both actor roles under `ray:worker`. Child and thread
stacks appear only when requested. For a layout of one node with two actors per role:

| Flags | Processes | Application frames |
|---|---:|---|
| Default | 5 | Driver, two trainers in `train_step`, two generators in `generate` |
| `-w` | 5 | Also `monitor_progress` in each actor |
| `--with-children` | 9 | Also `prepare_batch` in each actor's child |
| Both | 9 | Both helper frames, grouped under their owning actor roles |

## Checks

The scheduler-free run uses one driver. On Slurm, one driver runs per node. Each worker slot starts one trainer/generator
pair. `WORKERS_PER_NODE` changes the number of pairs without adding Slurm tasks.
The actor processes and their helpers share the driver's launcher rank. No second node is needed for any check.

The shared validator applies the driver, actor, and stdout checks to all four captures. Each capture also gets a
flag-specific check for its helper stacks.

### Common checks

```json checks:default
{
  "stdout": {
    "counts": [{"pattern": "DONE task=[0-9]+ role=generator\\b", "count": "num_ranks * num_workers"}]
  },
  "pystack": {
    "each_sample": [
      {
        "paths_any": [["ray:driver", "*", "get@worker.py:*"]],
        "attribute": "pcount",
        "count": "num_ranks"
      },
      {
        "paths_any": [["ray:worker", "process:cmd:ray_trainer", "*", "train_step@test.py:*"]],
        "attribute": "pcount",
        "count": "num_ranks * num_workers"
      },
      {
        "paths_any": [["ray:worker", "process:cmd:ray_generator", "*", "generate@test.py:*"]],
        "attribute": "pcount",
        "count": "num_ranks * num_workers"
      }
    ]
  }
}
```

### Default sampling

```json checks:default-helpers
{
  "pystack": {
    "forbidden": [
      "function=\"monitor_progress\"",
      "function=\"prepare_batch\""
    ]
  }
}
```

### Child sampling

```json checks:children-helpers
{
  "pystack": {
    "forbidden": ["function=\"monitor_progress\""],
    "each_sample": [
      {
        "paths_any": [["ray:worker", "process:cmd:ray_trainer", "*", "prepare_batch@test.py:*"]],
        "attribute": "pcount",
        "count": "num_ranks * num_workers",
        "process_depth": 2
      },
      {
        "paths_any": [["ray:worker", "process:cmd:ray_generator", "*", "prepare_batch@test.py:*"]],
        "attribute": "pcount",
        "count": "num_ranks * num_workers",
        "process_depth": 2
      }
    ]
  }
}
```

### Thread sampling

```json checks:threads-helpers
{
  "pystack": {
    "forbidden": ["function=\"prepare_batch\""],
    "each_sample": [
      {
        "paths_any": [["ray:worker", "process:cmd:ray_trainer", "*", "monitor_progress@test.py:*"]],
        "attribute": "tcount",
        "count": "num_ranks * num_workers",
        "process_depth": 1
      },
      {
        "paths_any": [["ray:worker", "process:cmd:ray_generator", "*", "monitor_progress@test.py:*"]],
        "attribute": "tcount",
        "count": "num_ranks * num_workers",
        "process_depth": 1
      }
    ]
  }
}
```

### Child and thread sampling

```json checks:both-helpers
{
  "pystack": {
    "each_sample": [
      {
        "paths_any": [["ray:worker", "process:cmd:ray_trainer", "*", "prepare_batch@test.py:*"]],
        "attribute": "pcount",
        "count": "num_ranks * num_workers",
        "process_depth": 2
      },
      {
        "paths_any": [["ray:worker", "process:cmd:ray_generator", "*", "prepare_batch@test.py:*"]],
        "attribute": "pcount",
        "count": "num_ranks * num_workers",
        "process_depth": 2
      },
      {
        "paths_any": [["ray:worker", "process:cmd:ray_trainer", "*", "monitor_progress@test.py:*"]],
        "attribute": "tcount",
        "count": "num_ranks * num_workers",
        "process_depth": 1
      },
      {
        "paths_any": [["ray:worker", "process:cmd:ray_generator", "*", "monitor_progress@test.py:*"]],
        "attribute": "tcount",
        "count": "num_ranks * num_workers",
        "process_depth": 1
      }
    ]
  }
}
```

This means:

- Default sampling finds the driver and the Trainer and Generator actor processes; `pcount` checks each path.
- `--with-children` adds each actor's ordinary `prepare_batch()` child process, also checked with `pcount`.
- `-w` adds each actor's in-process `monitor_progress()` thread, checked with `tcount`. Both flags show both helpers.
- Stdout checks one completion record per pair. The driver prints results only after all its actor calls return.

[Check syntax](../TEST-CHECKS-FORMAT.md) explains the fields and wildcard matching.

For actors that outlive their creating driver, see [example 15](../15-ray-detached-actors/README.md).
