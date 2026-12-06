# PyStack: detached Ray actors

[test.py](test.py) uses two drivers. The first creates named Ray actors and exits. The second looks them up by name
and calls `work()` on the same processes. This checks discovery when the actor lifetime is independent of the driver
that created it. Unlike [example 14](../14-ray-actor-roles/README.md), there are no child helpers or monitor threads.

The sampling driver owns a dedicated local Ray instance and starts the creator in a separate Python process.
After the creator exits, the driver verifies actor identities, submits work, and waits while STAT samples.
Each run has its own namespace and shuts down its Ray instance at exit.

## Checks

The [runner](run.sh) takes one default snapshot after named actors write readiness records in the capture directory.
The driver checks the actors’ PIDs against the creator’s output before submitting work. The graph must show the second driver in `ray.get()`
and every actor in `work()`. Readiness files avoid relying on detached actor stdout being forwarded to the new driver.

```json checks:default
{
  "stdout": {"required": ["DONE detached actors"]},
  "pystack": {
    "each_sample": [
      {"paths_any": [["ray:driver", "*", "get@worker.py:*"]], "attribute": "pcount", "count": "num_ranks"},
      {"paths_any": [["ray:worker", "*", "work@test.py:*"]],
       "attribute": "pcount", "count": "num_ranks * num_workers"}
    ]
  }
}
```

[Check syntax](../TEST-CHECKS-FORMAT.md) explains the fields and wildcard matching.
