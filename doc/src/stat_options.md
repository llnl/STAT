(stat-cl-options)=
# stat-cl Options

Local and Remote Connect sampling use the same flags and defaults. Use `--remote-login USER@HOST` for Remote Connect. See the
[Remote Connect guide](remote-connect.md) for job discovery,
downloading graphs, and diagnostic output.

We recommend using hyphenated long options such as `--sample-individual`. Earlier spellings such as `--sampleindividual`
still work and will be deprecated in a future release. If you use an older spelling, stat-cl prints one informational
message on stderr with the first older spelling you used and its replacement. All short flags remain supported.

--status
:   Reports the STAT installation, available backends, scheduler and tracing permissions on the current host.
    With `--remote-login`, it reports the selected remote host instead. No running job is required.

-a, --auto-topo (also `--autotopo`)
:   Let STAT create the communication tree automatically. If you specify more than one topology option, STAT uses the last one.

-f, --fan-out *width* (also `--fanout`)
:   Sets the maximum tree topology fanout to *width*.  Specify nodes to launch communications processes on with ` --nodes `.

-d, --depth *depth*
:   Sets the tree topology depth to *depth*.  Specify nodes to launch communications processes on with ` --nodes `.

-z, --daemons-per-node *num* (also `--daemonspernode`)
:   Sets the number of daemons per node to *num*.

-u, --user-topology *topology* (also `--usertopology`)
:   Specify the number of communication nodes per layer in the tree topology, separated by dashes, with *topology*.  Specify nodes to launch communications processes on with ` --nodes `.  Example topologies: 4, 4-16, 5-20-75.

-n, --nodes *nodelist*
:   Use the specified nodes in *nodelist*.  To be used with ` --fan-out `, ` --depth `, or ` --user-topology `.
    Example nodes lists: host1; host1,host2; host\[1,5-7,9\].

-N, --nodes-file *filename* (also `--nodesfile`)
:   Use the file *filename*, which should contain the list of nodes for communication processes

-A, --app-nodes (also `--appnodes`)
:   Allow tool communication processes to be co-located on nodes running application processes.

-x, --exclusive
:   Do not use the front-end or back-end nodes for communication processes.

-p, --procs *processes*
:   Sets the maximum number of communication processes to be spawned per node to *processes*.  This should typically be set to a number less than or equal to the number of CPU cores per node.

-j, --job-id *id* (also `--jobid`)
:   Append *id* to the output directory and file prefixes.  This is useful for associating STAT results with a batch job.

-r, --retries *count*
:   Attempt *count* retries per sample to try to get a complete stack trace.

-R, --retry-freq *frequency* (also `--retryfreq`)
:   Wait *frequency* microseconds between sample retries.  To be used with the ` --retries ` option.

-P, --with-pc (also `--withpc`)
:   Sample program counter values in addition to function names.

-m, --with-module-offset (also `--withmoduleoffset`)
:   Sample module offset only.

-i, --with-line (also `--withline`)
:   Sample source line number in addition to function names.

-o, --with-openmp (also `--withopenmp`)
:   Translate OpenMP stacks to a logical application view on builds with OpenMP stack-walker support.

-c, --comprehensive
:   Gather 5 traces: function only; module offset; function + PC; function + line; and 3D function only.

-U, --count-rep (also `--countrep`)
:   Only gather edge labels with the task count and a single representative. This will improve performance at extreme (i.e., over 1 million tasks) scales.

-w, --with-threads (also `--withthreads`)
:   Sample stack traces from helper threads in addition to the main thread.

-H, --max-daemon-threads *count* (also `--maxdaemonthreads`)
:   Allow sampling of up to *count* threads per daemon.

-y, --python-trace (also `--pythontrace`)
:   Where applicable, gather Python script level stack traces, rather than show the Python interpreter stack traces.  This requires the Python interpreter being debugged to be built with -g and preferrably -O0.

-t, --traces *count*
:   Gather *count* traces per process.

-T, --trace-freq *frequency* (also `--tracefreq`)
:   Wait *frequency* milliseconds between samples.  To be used with the ` --traces ` option.

-S, --sample-individual (also `--sampleindividual`)
:   Save all individual samples in addition to the 3D trace when using ` --traces ` option.

-C, --create *arg\_list*
:   Launch the application under STAT's control.  All arguments after -C are used to launch the app.  Namely, *arg\_list* is the command that you would normally use to launch your application.

-I, --serial *arg\_list*
:   Attach to a list of serial processes.  All arguments after -I are interpreted as processes.  Namely, *arg\_list* is a white-space-separated list of processes to attach to, where each process is of the form \[exe@\]\[hostname:\]PID.

-D, --daemon *path*
:   Specify the full path *path* to the STAT daemon executable.  Use this only if you wish to override the default.

-F, --filter *path*
:   Specify the full path *path* to the STAT filter shared object.  Use this only if you wish to override the default.

-s, --sleep *time*
:   Give the application time to reach the state you want to sample. Wait *time* seconds before attaching to an existing
    job. With `--create`, let the launched application run for *time* seconds before the first sample.

-l, --log [*FE* | *BE* | *CP* | *SW* | *SWERR*]
:   Enable debug logging of the *FE* frontend, *BE* backend, *CP* communication process, *SW* Stackwalker, *SWERR* Stackwalker on error. Multiple log options may be specified (i.e., -l FE -l BE).

-L, --log-dir *log\_directory* (also `--logdir`)
:   Dump logging output into *log\_directory*.  To be used with the ` --log ` option.

-M, --mrnet-printf (also `--mrnetprintf`)
:   Use MRNet's printf for STAT debug logging.

-X, --dysect-api *session* (also `--dysectapi`)
:   Run the specified DySectAPI *session* using a local STAT installation built with DySectAPI support.

-b, --dysect-api-batch *secs* (also `--dysectapi_batch`)
:   Run the specified DySectAPI in batch mode. Session stops after *secs* seconds or detach action.

-G, --gdb
:   Use GDB or CUDA-GDB to drive the daemons.

--gdb-path *path*
:   Override `STAT_GDB` for this run. Specify the debugger executable on the compute nodes and use `-G`.

-W, --with-device-threads
:   Include CUDA device stacks when using CUDA-GDB.

-Q, --cuda-quick (also `--cudaquick`)
:   With CUDA-GDB and -W, gather faster CUDA traces. Cuda frames will only show the top of the stack, not the full call path. This also defaults to display filename and line number and will not resolve the function name.
