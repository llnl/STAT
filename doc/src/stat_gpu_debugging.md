# GPU debugging with CUDA-GDB

STAT uses GDB to collect host stacks and CUDA-GDB to collect both host and CUDA device stacks. The examples
below use [this example program](https://github.com/llnl/STAT/blob/develop/examples/src/cpu_cuda_stack_example.cu)
running with `--gpu 120 4000000000` on two Slurm tasks sharing one GPU (`--ntasks=2 --gres=gpu:1`). Each rank launches
a 64-thread batched kernel and a 32-thread polling kernel on separate CUDA streams.

Each rank runs this part of `run_cuda_workload`:

```cpp
using Clock = std::chrono::steady_clock;
cudaStream_t batch_stream, poll_stream;
cudaStreamCreateWithFlags(&batch_stream, cudaStreamNonBlocking);
cudaStreamCreateWithFlags(&poll_stream, cudaStreamNonBlocking);
const auto deadline = Clock::now() + std::chrono::seconds(seconds);
do {
    stat_batched_kernel<<<1, 64, 0, batch_stream>>>(cycles);
    stat_polling_kernel<<<1, 32, 0, poll_stream>>>(cycles);
    cudaDeviceSynchronize();
} while (Clock::now() < deadline);
```

The host stack can show both ranks waiting in `cudaDeviceSynchronize`. With device sampling enabled, a snapshot can show
two distinct kernel branches when one rank is sampled in the batched kernel and the other in the polling kernel.

The workflows below use a STAT installation with GDB support (`--enable-gdb` option during build time). The debugger
runs on the compute-node hosts and device stacks require CUDA-GDB and GPUs that support CUDA debugging. On the cluster,
`stat-cl --help` lists `-G, --gdb` when the native installation supports GDB:

```bash
$ stat-cl --help 2>&1 | grep -F -- '-G, --gdb'

  -G, --gdb     use (cuda) gdb to drive the daemons
```

From your desktop remote CLI, the `status` command shows which sampling backends the cluster installation provides.
In this example, `gdb` in `supported_backends` confirms GDB support:

```bash
$ stat-cl --remote-login user@login-host --remote-prefix /opt/stat --status
  ...
  "supported_backends": ["dyninst", "pystack", "gdb"]
  ...
```

By default, STAT uses the debugger selected with `--with-gdb` at build time. To switch to CUDA-GDB for one
attachment, you can use `--gdb-path` or the GUI's **Modify GDB Path** setting.

If `ptrace_scope=1` prevents STAT from attaching to a running job, a cluster administrator can
[configure tracing permissions](stat_description.md#configuring-tracing-permissions) so `STATD` can pass `CAP_SYS_PTRACE`
to the debugger. When `STATD` passes the capability, the CUDA-GDB path must match an entry in `ptrace.trusted_debuggers.gdb`
from `stat-cl --status`. If the installation lists only GDB, an administrator can include CUDA-GDB with
`--with-trusted-debuggers=/usr/local/cuda/bin/cuda-gdb` when building STAT.

## Native stat-cl

### Host stacks with GDB

Run the command on the launcher host and replace `LAUNCHER_PID` with the PID of the job's `srun` process.
Use `-G` to select the GDB backend, `-i` to include source line numbers, and `-t 1` to collect one snapshot:

```bash
stat-cl -G -i -t 1 --gdb-path /usr/bin/gdb LAUNCHER_PID
```

The DOT file opens in `stat-view` or prints as a tree with `stat-dot-tree /path/to/sample.2D.dot`. In this run, GDB
captured the host stacks only. Both ranks were waiting in `cudaDeviceSynchronize`. This excerpt stops at
`cuCtxSynchronize_v2`:

```text
/
`-- main @ cpu_cuda_stack_example.cu:118 [0-1]
    `-- run_cuda_workload @ cpu_cuda_stack_example.cu:92 [0-1]
        `-- cudaDeviceSynchronize @ ??:0 [0-1]
            `-- libcudart_static_... @ ??:0 [0-1]
                `-- cuCtxSynchronize_v2 @ libcuda.so.1:0 [0-1]
```

### GPU stacks with CUDA-GDB

The same workflow uses the path to CUDA-GDB. By default, STAT records one host thread's stack per rank.

```bash
stat-cl -G -i -t 1 --gdb-path /usr/local/cuda/bin/cuda-gdb LAUNCHER_PID
```

This CUDA-GDB excerpt stops at `cuCtxSynchronize_v2`:

```text
/
`-- main @ cpu_cuda_stack_example.cu:118 [0-1]
    `-- run_cuda_workload @ cpu_cuda_stack_example.cu:92 [0-1]
        `-- cudaDeviceSynchronize @ ??:0 [0-1]
            `-- libcudart_static_... @ ??:0 [0-1]
                `-- cuCtxSynchronize_v2 @ libcuda.so.1:0 [0-1]
```

Sampling the same job with `-W` (`--with-device-threads`) adds the CUDA device stacks and keeps one host stack per rank:

```bash
stat-cl -G -W -i -t 1 --gdb-path /usr/local/cuda/bin/cuda-gdb LAUNCHER_PID
```

In a single-snapshot DOT tree, `[0-1]` lists the contributing ranks and `T=` counts their threads on that branch.
The host branch shows `[0-1] T=2` because each rank contributed one main thread. The two ranks were sampled in different
kernels, so the batched branch shows `T=64` and the polling branch shows `T=32`, each with its own rank ID. This excerpt
stops at `cuCtxSynchronize_v2`. Unresolved `libcuda` frames can appear farther down the host stack:

```text
/
|-- main @ cpu_cuda_stack_example.cu:118 [0-1] T=2
|   `-- run_cuda_workload @ cpu_cuda_stack_example.cu:92 [0-1] T=2
|       `-- cudaDeviceSynchronize @ ??:0 [0-1] T=2
|           `-- libcudart_static_... @ ??:0 [0-1] T=2
|               `-- cuCtxSynchronize_v2 @ libcuda.so.1:0 [0-1] T=2
|-- stat_polling_kernel<<<(1,1,1),(32,1,1)>>> @ cpu_cuda_stack_example.cu:70 [1] T=32
|   `-- poll_until_timeout @ cpu_cuda_stack_example.cu:63 [1] T=32
`-- stat_batched_kernel<<<(1,1,1),(64,1,1)>>> @ cpu_cuda_stack_example.cu:57 [0] T=64
    `-- run_batches @ cpu_cuda_stack_example.cu:52 [0] T=64
        `-- wait_on_device @ cpu_cuda_stack_example.cu:43 [0] T=64
```

With device sampling enabled, `-Q` takes a CUDA Quick sample of the same job:

```bash
stat-cl -G -W -i -Q -t 1 --gdb-path /usr/local/cuda/bin/cuda-gdb LAUNCHER_PID
```

CUDA Quick keeps the main host stack and reports one frame per group of device threads at the same active location.
Here the two device branches show the source locations and thread counts for the batched and polling kernels:

```text
/
|-- main @ cpu_cuda_stack_example.cu:118 [0-1] T=2
|   `-- run_cuda_workload @ cpu_cuda_stack_example.cu:92 [0-1] T=2
|       `-- cudaDeviceSynchronize @ ??:0 [0-1] T=2
|-- ? @ cpu_cuda_stack_example.cu:43 [1] T=64
`-- ? @ cpu_cuda_stack_example.cu:63 [0] T=32
```

The `?` is the unresolved device function name in CUDA Quick. . A location of `0:0` can appear when CUDA-GDB cannot resolve the source line.

## Remote Connect CLI

Use `--attach-job` with `--backend gdb`. Request one snapshot with source lines using `--traces 1 --with-line`:

```bash
stat-cl --remote-login user@login-host --remote-prefix /opt/stat \
  --attach-job JOBID --traces 1 --with-line --backend gdb --gdb-path /usr/bin/gdb
```

With `/usr/bin/gdb`, the sample contains only the host stacks. In below example, both ranks are waiting in `cudaDeviceSynchronize`:

```text
/
`-- main @ cpu_cuda_stack_example.cu:118 [0-1]
    `-- run_cuda_workload @ cpu_cuda_stack_example.cu:92 [0-1]
        `-- cudaDeviceSynchronize @ ??:0 [0-1]
```

For CUDA device stacks, use the CUDA-GDB executable on the cluster with `--gdb-path` and add `--with-device-threads`:

```bash
stat-cl --remote-login user@login-host --remote-prefix /opt/stat \
  --attach-job JOBID --traces 1 --with-line --backend gdb --with-device-threads \
  --gdb-path /usr/local/cuda/bin/cuda-gdb
```

The downloaded DOT graph contains the host branch and both kernel branches:

```text
/
|-- stat_polling_kernel<<<(1,1,1),(32,1,1)>>> @ cpu_cuda_stack_example.cu:70 [0] T=32
|   `-- poll_until_timeout @ cpu_cuda_stack_example.cu:63 [0] T=32
|-- stat_batched_kernel<<<(1,1,1),(64,1,1)>>> @ cpu_cuda_stack_example.cu:57 [1] T=64
|   `-- run_batches @ cpu_cuda_stack_example.cu:52 [1] T=64
|       `-- wait_on_device @ cpu_cuda_stack_example.cu:43 [1] T=64
`-- main @ cpu_cuda_stack_example.cu:118 [0-1] T=2
    `-- run_cuda_workload @ cpu_cuda_stack_example.cu:92 [0-1] T=2
        `-- cudaDeviceSynchronize @ ??:0 [0-1] T=2
```

Add `--cuda-quick` to see the active locations and thread counts on the device branches:

```text
/
|-- main @ cpu_cuda_stack_example.cu:118 [0-1] T=2
|   `-- run_cuda_workload @ cpu_cuda_stack_example.cu:92 [0-1] T=2
|       `-- cudaDeviceSynchronize @ ??:0 [0-1] T=2
|-- ? @ cpu_cuda_stack_example.cu:43 [1] T=64
`-- ? @ cpu_cuda_stack_example.cu:63 [0] T=32
```

## Remote GUI

One can also use `stat-gui` either on cluster or via Remote Connect functionality. Open STAT with your SSH login and
the cluster's STAT installation path:

```bash
stat-gui --remote-login user@login-host --remote-prefix /opt/stat
```

In **Attach**, choose your running job and its launcher. Switch to **Sample Options**, select **gdb** under
**Sampling Backend**, and enable **With Device Threads**. Leave **With Host Threads** unchecked. Open **Advanced**,
click **Modify GDB Path**, and enter the path to CUDA-GDB on the compute nodes. The path then appears in the dialog:

| Sample Options | Advanced: CUDA-GDB Path |
| --- | --- |
| ![GDB backend with device threads enabled in Sample Options](figs/stat_remote_gui_sample_options.png) | ![CUDA-GDB path in the Advanced tab of the remote Attach dialog](figs/stat_remote_gui_gdb_path.png) |

Return to **Attach** and click **Attach** to take the first sample. The graph opens with the host and GPU stacks.
In this snapshot, the GUI shows `2(2):[0-1]` on the host branch, `1(64):[0]` on the batched kernel, and `1(32):[1]` on
the polling kernel. The number before the parentheses is the rank count, the number inside is the thread count,
and the brackets list the rank IDs. If you only see one kernel, click **Resume**, then **Sample** again:

![Remote STAT graph showing the host branch and both CUDA kernel branches](figs/stat_remote_gui_cuda_stack.png)

If the graph contains only host stacks, check that **With Device Threads** is enabled, that the job is executing a CUDA kernel,
and that CUDA-GDB can attach and inspect device threads on that compute node.
