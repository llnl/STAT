# Using STAT Remote Connect

With Remote Connect, the desktop GUI or command-line client starts a STAT server on the cluster over SSH.
After installing STAT on the cluster and the client on your workstation, you can attach to an application, collect stack
samples, and detach.

## Install on the cluster and on your desktop

- **Cluster** — [Build and install STAT](src/stat_dependencies.md#installation) on the host that will run `stat-gui-server`.
  Keep the default GUI-enabled build, which installs the server and its Python bindings. The server runs without a display.
  Make the installation available on the compute nodes where STAT launches its daemons (shared filesustem).
  Dyninst is the default sampling backend. Use `--backend gdb` for CPU GDB sampling on a GDB-enabled server.
  For GPU stacks, see [GPU debugging with CUDA-GDB](src/stat_gpu_debugging.md).
  In the remote GUI, select GDB and use **Attach → Advanced → GDB Path** to override the server default for this attach.

- **Desktop GUI** — Install the standalone `stat-gui` package and its graphics dependencies using the
  desktop GUI installation guide in `scripts/gui/README.md`. The desktop GUI can run without native STAT libraries.

- **Desktop CLI** — The same standalone package installs `stat-cl`. The command runs with Python and OpenSSH
  and can connect without native STAT libraries or a graphical display on the desktop.

Start with your cluster's recommended SSH settings in the **desktop's** `~/.ssh/config`.
Use a host entry to save the hostname, username, identity file, or jump host as needed.
For example, if your login host uses SSH port 2222:

```text
Host my-cluster
    HostName login.example.org
    User myuser
    Port 2222
```

Verify noninteractive access from the desktop with `ssh -o BatchMode=yes my-cluster true`, then use `--remote-login my-cluster`.
SSH uses port 22 by default. For a one-off port override, `--ssh-option=-p --ssh-option=2222` passes `ssh -p 2222` to the desktop SSH client.
In the examples, `--remote-prefix` points to the STAT installation on the host that runs the server.

### Handling Login and Compute Nodes with Different CPU Architectures

When you use `stat-cl --attach-job JOBID` for a Slurm job or select a step in the remote GUI, STAT automatically tries
to start the STAT server process on the launcher host. If that host is outside the allocation and cannot start STAT,
STAT tries the first allocated compute node. You can override that choice with `--remote-server-host COMPUTE_NODE`.

When you attach directly by PID, the server defaults to the login host. If the login and compute nodes have different CPU
architectures (e.g., an x86_64 login host and AArch64 compute nodes) and STAT was built for the compute nodes, specify an
allocated compute node that the login host can reach over SSH. If the launcher is on `compute-arm-01`, pass the option
alongside `--remote-login` on your desktop:

```bash
stat-cl --remote-login user@login-host --remote-server-host compute-arm-01 \
  --remote-prefix /opt/stat compute-arm-01:12345

stat-gui --remote-login user@login-host --remote-server-host compute-arm-01 \
  --remote-prefix /opt/stat -a compute-arm-01:12345
```

`--remote-server-host` selects where the STAT server process runs. The `HOST:PID` argument identifies the launcher to attach to.

### SSH authentication from the login node to compute nodes

Remote Connect uses SSH from your desktop to the login node.
For a Slurm batch job, the `srun` launcher often runs on the batch compute node.
STAT may then open a second SSH connection from the login node to find the launcher and start the server on that node.

Your existing SSH configuration may already support both connections, either through agent forwarding or through authentication configured by the cluster.
To check, connect from your desktop using the same SSH host alias you use with `--remote-login`.
Replace `LOGIN_HOST` with that alias.

```bash
ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new LOGIN_HOST
```

From the login shell, list your running jobs and choose a compute node allocated to one of them.
Replace `COMPUTE_NODE` with its hostname and run the second command while the job is still running.

```bash
squeue --me --states=RUNNING --format="%.18i %N"
ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new COMPUTE_NODE hostname
```

If the second command prints the compute node's hostname, both SSH connections work without a prompt and you can proceed with Remote Connect.

Some clusters require a short-lived SSH certificate.
If the login succeeds but the compute node reports `Permission denied (publickey)`, check which credential the cluster accepts and whether the login node can use it.
The Daint example below shows how to make a desktop-held credential available for the second connection.

#### CSCS Alps example (Daint)

CSCS requires multi-factor authentication (MFA) for account access and uses a signed SSH key for cluster login.
On your desktop, renew the certificate and load the key into your SSH agent.
With the filenames shown here, `ssh-add` also loads the matching `cscs-key-cert.pub` certificate.
See the [CSCS SSH guide](https://docs.cscs.ch/access/ssh/).

```bash
cscs-key sign
ssh-add -t 1d ~/.ssh/cscs-key
```

Add `ForwardAgent yes` to the existing Daint entry in your desktop's `~/.ssh/config`, alongside its user, identity, and jump-host settings.

```text
Host daint
    ForwardAgent yes
```

Reconnect to Daint with `ssh daint`. While the connection is open, SSH on the login node can ask your desktop agent to sign the compute node's authentication request.
The private key stays on your desktop.
Run `ssh-add -L` on the login node to check that the forwarded agent offers the CSCS identity, then repeat the compute-node hostname check above.

### SSH host-key confirmation

Remote Connect defaults to `BatchMode=yes` and `StrictHostKeyChecking=accept-new` for desktop SSH,
compute-node server startup, Slurm launcher discovery, and remote process and source queries.
OpenSSH records a new host key in `known_hosts` without prompting and rejects changed keys.
Explicit desktop `--ssh-option` values can override the desktop defaults. Authentication credentials are still required.

Each SSH hop uses the host-key files on the machine that opens it.
Desktop `--ssh-option` values apply to the desktop connection.
The login node's separate SSH commands use their own settings.

`Host key verification failed` points to host trust. `Permission denied (publickey)` points to user authentication.
If STAT reports `Could not find a running launcher for job ...`, check the second hop while the batch job is still running.
Restart the remote GUI connection after changing SSH settings or renewing the certificate, then refresh the job list.

## Standalone desktop GUI

### Connect to a remote cluster from the GUI

Run `stat-gui` on your desktop. In **Remote Connect**, enter your SSH login or alias and the STAT install prefix on
the server host. If the server executable is `/shared/software/stat-install/bin/stat-gui-server`, enter
`/shared/software/stat-install`.
Choose **Connect** to verify the connection and open the job picker. **Test Connection** checks the same route
and leaves the dialog open. Expand **See Log** to inspect the SSH and server checks if a connection fails.

![Remote Connect dialog with username@cluster.com as the SSH login, /shared/software/stat-install prefix, and Slurm selected](src/figs/stat_remote_gui_connection_dialog.png)

You can also supply both required fields on the command line to go directly to the job picker:

```bash
stat-gui --remote-login user@login-host --remote-prefix /path/to/stat/install/prefix/dir
```

If you supply just one field, the dialog opens with that value filled in.
Expand **Advanced connection options** to edit the scheduler, **STAT Server Host**, SSH options, or Flux allocation.
For example, enter `-p 2222 -J user@jump-host` in **SSH options** to reach the SSH login through a jump host
on a custom destination port. SSH options apply to the current launch.
For repeated connections, configuring a host alias in your local `~/.ssh/config` can be more convenient than
entering those options each time. Save settings such as the port, jump host, and identity file under that alias,
then enter the alias in **SSH login**.
Select **Use Viewer** to open saved call graphs offline, or close the connection dialog to exit STAT.

Login-node discovery requires `python3` version 3.6 or newer on the SSH session’s `PATH`. The Attach dialog uses
this interpreter to run the discovery part of the STAT server from the shared installation at `--remote-prefix`.
It uses the same connection to list jobs and read step details as you browse. Selecting **Attach** starts the native
STAT server process for sampling.

### Attach to a remote job

With `--remote-login`, the **Attach** dialog lists running jobs for Flux and Slurm. STAT checks the login environment and the
scheduler paths recorded when STAT was built. If neither scheduler is available, **Resource Manager** stays on **Auto**. You can still
attach on the launcher's host with `-a JOB_LAUNCHER_PID`. To choose a scheduler explicitly, use `--scheduler flux` or
`--scheduler slurm`.

For Slurm, **Running Jobs** lists each running application step by step ID, name, and node list. **Selected Slurm Step** shows
the selected step's job ID, name, nodes, task count, and launcher command. You can also look up a job or step by ID.
Step discovery requires `scontrol --json show step` on the cluster.

The main window and Attach dialog show the SSH login and the current operation while a request is running.
The status returns to **Ready** when the request finishes, or **Disconnected** if the SSH connection closes.
If the server reports an error, expand **Recent SSH output** in the dialog to see diagnostics from that connection.
Collapse and reopen the section to include messages that arrived later.

![STAT remote GUI Attach dialog showing Slurm job and launcher selection](src/figs/stat_remote_gui_connect.png)

Use **Refresh Jobs** to find newly started jobs and **Refresh Process List** to look up the selected job again.

When you click **Attach**, STAT uses the selected step to locate its launcher.
For clusters with different CPU architectures, see
[Handling Login and Compute Nodes with Different CPU Architectures](#handling-login-and-compute-nodes-with-different-cpu-architectures).

You can also start with a known target:

```bash
stat-gui --remote-login user@launcher-host --remote-prefix /path/to/stat-install -i -a JOB_LAUNCHER_PID
stat-gui --remote-login user@server --remote-prefix /path/to/stat-install --backend pystack --native --with-children -i -I SERIAL_PROC_PID
```

With flux-core `0.83.0` or newer, the dropdown lists your running Flux applications, including those inside allocations.
Nested entries show `ALLOCATION_ID/APPLICATION_JOB_ID`. Choose a row or enter an application ID and click **Search for Job**.
If an ID occurs in multiple allocations, choose the qualified row. **Attach** starts the server in the owning allocation
and samples the application. The login host's noninteractive SSH session must be able to run `flux jobs` successfully.

To attach directly, supply both the allocation ID and the application job ID.

```bash
stat-gui --remote-login user@login-host --remote-prefix /path/to/stat-install \
  --flux-allocation ALLOCATION_ID --remote-job APPLICATION_JOB_ID --scheduler flux
```

The **Attach** dialog opens with the Flux job ID filled in. **Selected Flux Job** shows the application name and ID, its allocation when known,
the nodes, and the task count reported by Flux. Click **Attach** to start the helper and collect the first sample.

![STAT Attach dialog with the Flux job ID filled in](src/figs/stat_remote_flux_attach.png)

## Using the Remote Connect CLI

With a native installation, `stat-cl --attach-job JOBID` samples locally. Adding `--remote-login user@login-host`
selects Remote Connect sampling with the same job ID and sampling flags. The standalone pip package supports Remote Connect
without local STAT libraries. Run `stat-cl --remote-login user@login-host --help` to see the available options.

### List running jobs

From the desktop, list your applications on the chosen scheduler. Each command prints a JSON object with a `jobs` array.

```bash
stat-cl --remote-login user@login-host --remote-prefix /opt/stat --list-jobs
stat-cl --remote-login user@login-host --remote-prefix /opt/stat --list-jobs --scheduler flux
```

If you omit `--scheduler`, STAT uses the available scheduler client. When both are installed, it selects Flux if
`flux uptime` succeeds and Slurm otherwise. To query a specific scheduler, combine `--list-jobs` with
`--scheduler slurm` or `--scheduler flux`.

With Slurm, `stat-cl --list-jobs` includes a `steps` array for each job. Each running application step shows its ID, name,
and launcher address when Slurm provides one. To sample a specific step by PID, use its launcher address as `HOST:PID`
with `stat-cl` or `-a HOST:PID` with `stat-gui`. For the difference between job-ID and PID attachment, see
[Handling Login and Compute Nodes with Different CPU Architectures](#handling-login-and-compute-nodes-with-different-cpu-architectures).

`"launcher": null` means Slurm reported a running step without a usable launcher address. If the job has no running application
steps, its array is empty. If Slurm cannot provide step details, the job is still listed with `"steps": null`.

```bash
stat-gui --remote-login user@login-host --remote-prefix /opt/stat --list-jobs --scheduler flux
```

Automatic Flux job discovery requires flux-core 0.83.0 or newer on the cluster. For a nested application, the row includes
its owning `allocation`. Use the application's `jobid` directly:

```bash
stat-cl --remote-login user@login-host --remote-prefix /opt/stat --attach-job APPLICATION_JOB_ID --scheduler flux
```

If several instances contain the same ID, use the returned allocation/application pair or specify
`--flux-allocation ALLOCATION_ID` alongside the target. This selects Flux for job attachment and scopes `--list-jobs` to that instance.

### Check your connection

Use `stat-cl --status` to inspect the SSH host and read the metadata from a shared STAT installation. It works before
you have a running job. The SSH host needs Python and read access to the installation prefix.

```bash
stat-cl --remote-login user@login-host --remote-prefix /opt/stat --status
```

The output should look like:

```json
{
  "architecture_compatible": false,
  "cuda_quick": false,
  "git_commit": "1a9df8d2ae86dcb119c3175b9a37cfb0bfcf9fab",
  "git_dirty": false,
  "host_architecture": "aarch64",
  "hostname": "login-host",
  "installation_architecture": "x86_64",
  "job_schedulers": ["slurm"],
  "ptrace": {
    "scope": 0,
    "trusted_debuggers": {"pystack": ["/opt/pystack/bin/pystack"]},
    "launchmon": {"path": "/opt/launchmon/bin/launchmon", "cap_sys_ptrace": false},
    "statd": {"path": "/opt/stat/bin/STATD", "cap_sys_ptrace": false}
  },
  "stat_version": "4.3.0",
  "scheduler": "slurm",
  "supported_backends": [
    "dyninst",
    "pystack"
  ],
  "user": "user"
}
```

The scheduler fields describe what the queried host sees. `supported_backends` and `cuda_quick` describe the installed
build. `installation_architecture` is the CPU recorded at configure time. When `readelf` is available, STAT also checks
whether the installed `STATD` matches the host. The command reads metadata
without loading native STAT libraries, so it can show an architecture mismatch even when no compute node is reachable.

The `ptrace` section describes the host named by `hostname`. To check the compute node where your application runs, run
`stat-cl --status` directly on that node. With Remote Connect, use the `--remote-server-host` option to run the STAT server
on the compute node through the login host.

```bash
stat-cl --remote-login user@login-host --remote-prefix /opt/stat --remote-server-host compute-node --status
```

The command checks one host without attaching to the job. See the [stat-cl guide](src/stat_description.md#attaching-to-applications-with-restricted-ptrace-permissions)
for more about the tracing policy and file capabilities.

With `--flux-allocation`, status starts the server inside the allocation and reports its live capabilities.

Commands print JSON results on standard output and diagnostics on standard error. An error response contains `ok: false` and
an `error` object; the command exits with a nonzero status.

### Sampling options and output

Add `--with-children` to sample each rank's descendants with Dyninst. For Python stacks, add `--backend pystack`.
With PyStack, `--with-children` includes descendants and `--native` adds C/C++ frames.

After a successful sample, stdout reports the local output directory, server hostname and remote output directory as JSON.
Open the local path in `response_file` for the full response, including DOT text. The client saves this file and the DOT graphs
under `./stat_results/run-*` by default. Use `--output-dir ./my-samples` to choose a directory. Files with the same names
in an explicitly chosen directory are overwritten.

For example, sampling an MPI ring job with the default options prints:

```json
{
  "output_dir": "/home/user/stat_results/run-20261124-141708-byuqqlhv",
  "remote_host": "compute-01",
  "remote_output_dir": "/home/user/stat_results/mpi_ringtopo.0035",
  "response_file": "/home/user/stat_results/run-20261124-141708-byuqqlhv/response.json"
}
```

Use `--response-detail paths` to print session details and each graph's remote (`dot_filename`) and local
(`local_dot`) paths. With `--response-detail full`, stdout matches the saved `response.json`, including DOT text.
The native `--verbose` and `--quiet` options control diagnostics separately.

Local and Remote Connect sampling use the same defaults. A comprehensive run collects four views of the paused application
(function, module offset, program counter, and source line), followed by a function-only pass with ten traces.
For one function-only snapshot, use `--traces 1`. Add `--with-line` for source lines or `--with-threads` for host threads.
With CUDA-GDB, add `--with-device-threads` for CUDA device stacks.

An ordinary `--traces 2` run writes the accumulated 3D graph. Add `--sample-individual` to download both 2D snapshots
as well. Between ordinary snapshots the application resumes for 100 ms by default. Use `--trace-freq 2500` for 2.5 seconds
or `--trace-freq 0` to resume without a delay.

If your application needs time to initialize before the first sample, use `--sleep SECONDS`. For a running job, STAT
waits before attaching. With `--create`, STAT launches the application and lets it run for that long before sampling.

The CLI allows five stack-walk retries at 100-microsecond intervals by default. Use `--retries` and `--retry-freq` to
adjust them. Graph edges retain contributing ranks unless `--count-rep` selects a count and one representative.

The [stat-cl options](src/stat_description.md#stat-cl-options) also describe topology, placement, and diagnostic settings.
With Remote Connect, `--nodes-file`, `--daemon`, and `--filter` take paths as seen by the STAT server.

### Sample a serial process

On the cluster, compile and start the example from the STAT source directory:

```bash
cc -g -O0 examples/src/serial.c -o serial
./serial > serial.log 2>&1 &
echo "$!"
```

The example sleeps for about 30 seconds, so run the client command promptly while it is alive. Replace `12345` with its
printed PID:

```bash
stat-cl --remote-login user@server \
  --remote-prefix /path/to/stat-install \
  --traces 2 --sample-individual --output-dir ./serial-samples --serial 12345
```

`--serial` (`-I`) attaches directly to that process on the server. A separate single-sample run captured `myfun` and `mysleep` in one 2D snapshot.

```json
{
  "attach": {"mode": "serial", "state": "attached"},
  "detach": {"state": "detached"}
}
```

Open the DOT files in `./serial-samples` on your client. The command above writes two snapshots and a merged graph.

### Sample an MPI application

On the cluster, start your MPI application and record its launcher PID:

```bash
mpirun -n 4 ./my-mpi-application > application.log 2>&1 &
echo "$!"
```

While it is running, use the printed PID from your client machine:

```bash
stat-cl --remote-login user@launcher-host \
  --remote-prefix /path/to/stat-install \
  --traces 2 --sample-individual --output-dir ./mpi-samples 12345
```

Here `12345` is the `mpirun` PID, not a rank PID or shell wrapper's PID. Omit `--serial` so STAT samples the ranks registered
with the launcher. The server runs on the launcher's host even when ranks run on other nodes. For an existing application,
identify its launcher rather than starting another `mpirun`.

Both snapshots from this run contained all four MPI ranks.

```json
{
  "attach": {"pid": 3794321, "state": "attached"},
  "detach": {"state": "detached"}
}
```

Look in `./mpi-samples` on your client. This run saved `00_attach-demo.00XX.2D.dot`, `01_attach-demo.00XX.2D.dot`,
and the merged graph `02_attach-demo.00XX.3D.dot`.

(sample-a-slurm-job)=
### Sample a Slurm job

For a running Slurm job, provide its job ID from a server with access to Slurm:

```bash
stat-cl --remote-login user@login-host \
  --remote-prefix /path/to/stat-install \
  --attach-job JOBID --scheduler slurm --traces 2 --sample-individual --output-dir ./job-samples
```

Replace `JOBID` with a running job ID. If the job is still starting, retry after its application step is running.
For help with startup, SSH, and sampling errors, see
[Slurm Job Attachment](src/stat_troubleshoot.md#slurm-job-attachment) in the Troubleshooting Guide.

STAT detects the scheduler from the commands available over SSH. If both `squeue` and `flux` are available, automatic
selection uses Flux when `flux uptime` succeeds and Slurm otherwise. To select Slurm directly, use `--scheduler slurm`.

The CLI accepts `auto`, `slurm`, and `flux` for `--scheduler`. If neither `squeue` nor `flux` is available,
Remote Connect can still resolve a job ID in auto mode when exactly one supported launcher (`srun`, `jsrun`, or `aprun`)
is on the server's `PATH`. The LSF (`jsrun`) and ALPS (`aprun`) fallback is not tested with Remote Connect.

Use `--flux-allocation` to enter a nested Flux instance. The CLI and GUI both list Slurm and Flux jobs.

This run sampled four ranks across two Slurm nodes.

```json
{
  "attach": {
    "rm": "slurm",
    "job": {"jobid": "81", "launcher_exe": "srun"},
    "state": "attached"
  },
  "detach": {"state": "detached"}
}
```

Look in `./job-samples` on your client. This run saved `00_rank_test.0011.2D.dot`, `01_rank_test.0011.2D.dot`,
and the merged graph `02_rank_test.0011.3D.dot`.

### Sample a Flux job

On the login host, run `flux jobs -R` to see the outer allocation and the application running inside it.

```text
$ flux jobs -R
       JOBID USER      NAME       ST NTASKS NNODES     TIME INFO
  ƒESxaZPeGP user      stat-demo+  R      2      2   6.231s compute-[01,02]

ƒESxaZPeGP:
    ƒ25GUqV1 user      stat-demo+  R      4      2   4.093s compute-[01,02]
```

Take the allocation ID from the outer row (`ƒESxaZPeGP`) and the application job ID from the indented row
(`ƒ25GUqV1`). To confirm the application ID, list the running jobs inside the allocation.

```text
$ flux proxy ƒESxaZPeGP flux jobs -f running
       JOBID USER      NAME       ST NTASKS NNODES     TIME INFO
    ƒ25GUqV1 user      stat-demo+  R      4      2   6.059s compute-[01,02]
```

From your client, pass the outer ID to `--flux-allocation` and the inner ID to `--attach-job`. Replace both IDs with those from your running job.

```bash
stat-cl --remote-login user@login-host --remote-prefix /path/to/stat-install --flux-allocation ƒESxaZPeGP \
  --attach-job ƒ25GUqV1 --traces 2
```

The server loads its installed environment before running `flux proxy ALLOCATION_ID`. It can use the Flux path found
when STAT was configured, or the one already on the SSH session's `PATH`. The noninteractive SSH session must also
be able to reach the Flux broker through a local socket or a site-configured `FLUX_URI`. A profile loaded only in a login
shell may leave `FLUX_URI` unset for Remote Connect. Check with `ssh -T user@login-host 'flux jobs'` if Flux is on your SSH `PATH`.
When sampling in the current Flux instance, `--attach-job APPLICATION_JOB_ID` detects Flux is the available scheduler on the login node's `PATH`.

The server starts `flux job attach --read-only --debug` for the selected application, attaches STAT to the helper PID,
and releases the helper after detach. This requires a running job and a Flux-capable LaunchMON installation with permission
to launch STAT daemons in that instance. If you already started a debug helper, pass its PID on its host in
the same Flux instance.

A separate STAT sampling run captured four ranks across two Flux nodes.

```json
{
  "attach": {
    "rm": "flux",
    "job": {"jobid": "ƒ21EEnxX", "launcher_exe": "flux-job"},
    "state": "attached"
  },
  "detach": {"state": "detached"}
}
```

## Capture logs for a remote sample

When sampling, use `--log-dir` and `--log` to collect diagnostic logs on the cluster
and `--output-dir` to save the CLI response and graphs on your workstation.

- **On the cluster**, `--log-dir` selects the directory. Use `--log FE --log BE --log SWERR` for frontend, daemon, and
  stack-walker errors. Choose a fresh absolute path on storage shared by the STAT server and the application nodes.
  The server creates the directory and any missing parents when logging starts.
- **On your workstation**, `--output-dir` saves `response.json` and any DOT graphs returned by the server.

For example, from your workstation:

```bash
stat-cl \
  --remote-login user@login-host \
  --remote-server-host compute-host \
  --remote-prefix /path/to/stat-install \
  --attach-job JOBID --scheduler slurm \
  --backend pystack --native \
  --log-dir /shared/scratch/user/stat-JOBID-attempt-1 --log FE --log BE --log SWERR \
  --output-dir ./stat-JOBID-attempt-1
```

## Sessions and connection loss

Normal sampling commands detach before returning. The server attempts to detach when the client closes its connection. An SSH
disconnect or command timeout does not guarantee cleanup: an operation may still be running, and the application may remain paused.
Check that the application is running before starting another attachment. Future releases will add extra API for retrying cleanup.
