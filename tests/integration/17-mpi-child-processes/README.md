# Dyninst child-process sampling

Each MPI rank forks two children and waits for them to exit. Run test 17 to capture three variants. The
`parent-only` variant checks the stack in `wait_for_children()`. The `children` variant also checks that STAT captures
both direct children per rank in `child_work()`. In the `nested` variant, each child forks and reaps one grandchild.
Every variant requires both ranks to reap their children and finish.

```json checks:parent-only
{
  "stdout": {"counts": [{"pattern": "MPI_CHILDREN_DONE rank=", "count": "num_ranks"}]},
  "dyninst": {
    "forbidden": ["child_work", "process:"],
    "each_sample": [
      {"paths_any": [["main@mpi_children.c:*", "wait_for_children@mpi_children.c:*"]],
       "attribute": "pcount", "source": "ranks", "count": "num_ranks"}
    ]
  }
}
```

```json checks:children
{
  "stdout": {"counts": [{"pattern": "MPI_CHILDREN_DONE rank=", "count": "num_ranks"}]},
  "dyninst": {
    "each_sample": [
      {"paths_any": [["process:main", "*", "wait_for_children@mpi_children.c:*"]],
       "attribute": "pcount", "count": "num_ranks"},
      {"paths_any": [["process:main", "process:comm:mpi_children", "*", "child_work@mpi_children.c:*"]],
       "attribute": "pcount", "count": "num_ranks * num_workers", "process_depth": 2}
    ]
  }
}
```

```json checks:nested
{
  "stdout": {"counts": [{"pattern": "MPI_CHILDREN_DONE rank=", "count": "num_ranks"}]},
  "dyninst": {
    "each_sample": [
      {"paths_any": [["process:main", "process:comm:mpi_children", "*", "fork_grandchild@mpi_children.c:*",
                      "wait_for_children@mpi_children.c:*"]],
       "attribute": "pcount", "count": "num_ranks * num_workers", "process_depth": 2},
      {"paths_any": [["process:main", "process:comm:mpi_children", "process:comm:mpi_children", "*",
                      "child_work@mpi_children.c:*"]],
       "attribute": "pcount", "count": "num_ranks * num_workers", "process_depth": 3}
    ]
  }
}
```

## What the checks mean

The default run uses two MPI ranks (`num_ranks = 2`). Each rank forks two direct children (`num_workers = 2`).
Each variant checks that both ranks finish and reap their children.

- `parent-only` checks the stack of each rank and excludes child stacks from the graph.
- `children` checks two rank processes and `num_ranks * num_workers` direct children, for four child stacks at process depth 2.
- `nested` checks four direct children at depth 2 and four grandchildren at depth 3. Each child forks one grandchild, so
  the same formula applies to each level. Together, the two levels account for eight descendants.

In STAT-GUI, the shared child edge shows `2:[0-1]x8` because both children and grandchildren contribute to it.
The grandchild edge shows `2:[0-1]x4`. The validator reads these process counts from the DOT edges' `pcount` attributes.

[Check syntax](../TEST-CHECKS-FORMAT.md) explains the fields and wildcard matching.
