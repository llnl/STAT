# STAT Usage Example

## Attach by job ID with stat-cl

For a running Slurm job with a single launcher, STAT can look up the launcher by job ID:

```bash
stat-cl --attach-job JOBID
```

From a workstation, the same command can use Remote Connect to attach and download the results locally:

```bash
stat-cl --remote-login user@login-host --remote-prefix /opt/stat --attach-job JOBID --traces 2
```

See [Using STAT Remote Connect](../remote-connect.md) for server setup and sampling options.

If the job has multiple Slurm steps, run `stat-cl --list-jobs` and find the job's `steps` array. Choose the step you
want to sample and use its `launcher` address (`HOST:PID`) in place of `--attach-job JOBID`. Add `--remote-login` and
`--remote-prefix` to list jobs through Remote Connect.
On the login node, STAT needs noninteractive SSH access to the host running the launcher.

For a nested Flux job, pass the application job ID and the outer allocation ID:

```bash
stat-cl --attach-job APPLICATION_JOB_ID --flux-allocation ALLOCATION_ID
```

If you are already inside the Flux instance and Flux is the only scheduler on your PATH,
use `stat-cl --attach-job APPLICATION_JOB_ID`.
Local `--attach-job` and `--list-jobs` support Slurm and Flux. For LSF or ALPS, use the launcher PID to attach locally.
The [Remote Connect guide](../remote-connect.md#sample-a-slurm-job) describes the automatic job-ID fallback for those schedulers.

The `--job-id` option adds a label to the output directory name.

## Attach through a launcher

The most typical usage is to invoke STAT on the job launcher's PID:

```text
% srun mpi_application arg1 arg2 &
[1] 16842

% ps
  PID TTY          TIME CMD
16755 pts/0    00:00:00 bash
16842 pts/0    00:00:00 srun
16871 pts/0    00:00:00 ps

% stat-cl 16842
```

In the native **Attach** dialog, **Running Jobs** lists jobs for the selected resource manager. **Auto** uses the available
scheduler client. When both are installed, it uses Flux if `flux uptime` succeeds and Slurm otherwise. **Refresh Jobs**
checks again in Auto mode. Select a Slurm application step from **Running Jobs**, then check its details under **Selected Slurm Step**.

In the **Attach** dialog, select the application from **Running Jobs** or type its ID and click **Search for Job**. For a nested
job, choose the `ALLOCATION_ID/APPLICATION_JOB_ID` row. Click **Attach** to start the Flux debug launcher and collect
the first stack trace.

With `stat-cl`, start the Flux debug launcher and attach to its PID.

```text
% flux run -n 8 mpi_application &
[1] 216842

% flux jobs -A
     JOBID USER     NAME       ST NTASKS NNODES  RUNTIME NODELIST
  fdB2peU7 lee218   a.out       R      8      2   12.89s fluke[6-7]
% flux job attach --debug fdB2peU7&
[3] 216853
% stat-cl 216853
```

You can also launch your application under STAT's control with the ` -C ` option.  All arguments after ` -C ` are used for job launch:

```text
% stat-cl -C srun mpi_application arg1 arg2
```

With the ` -a ` option (or when automatic topology is set as default), STAT will try to automatically create a scalable topology for large scale jobs.  However, if you wish you may manually specify a topology at larger scales.  For example, if you're running on 1024 nodes, you may want to try a fanout of sqrt(1024) = 32.  You will need to specify a list of nodes that contains enough processors to accommodate the ceil(1024/32) = 32 communication processes being launched with the ` --nodes ` option.  Be sure that you have login permissions to the specified nodes and that they contain the mrnet\_commnode executable and the STAT\_FilterDefinitions.so library.

```text
% stat-cl --fan-out 32 --nodes 'atlas[1-4]' --procs 8 16482
```

Upon successful completion, STAT will write its output to a stat\_results directory within the current working directory.  Each run creates a subdirectory named after the application with a unique integer ID.  STAT's output indicates the directory created with a message such as:

```text
Results written to /home/user/bin/stat_results/mpi_application.6
```

Within that directory will be one or more files with a .dot extension.  These .dot files can be viewed with ` stat-view `.
