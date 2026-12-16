pkgdata_DATA = stat-env.sh

dist_bin_SCRIPTS = run_one_sec stat-dot-tree
bin_SCRIPTS = STAT stat-cl stat-script stat-core-merger attach-helper

python_PYTHON = STATmain.py stat_merge_base.py STATmerge.py core_file_merger.py bg_core_backtrace.py attach_helper.py STAThelper.py
python_PYTHON += stat_build_info.py stat_debugger.py
python_PYTHON += stat_py_stack.py stat_pystack_parser.py stat_pystack_process_tree.py stat_pystack_runtime_discovery.py

if ENABLE_GDB
python_PYTHON += stat_cuda_gdb.py cuda_gdb.py gdb.py roc_gdb.py oneapi_gdb.py
endif

# stat-cl also uses the scheduler discovery and Flux debug helper modules.
python_PYTHON += stat_cl_job.py
remotedir = $(pythondir)/remote
remote_PYTHON = remote/__init__.py remote/stat_server_helpers.py remote/stat_server_slurm.py
remote_PYTHON += remote/stat_server_flux.py remote/stat_ssh.py
remote_PYTHON += remote/stat_client_cli.py remote/stat_client_connection.py remote/stat_client_slurm.py
remote_PYTHON += remote/stat_cl_entry.py remote/stat_cl_options.py remote/stat_server_control.py

if ENABLE_GUI
bin_SCRIPTS += stat-gui-server
remote_PYTHON += remote/stat_client_gui.py remote/stat_connection_dialog.py
remote_PYTHON += remote/stat_server_session.py remote/stat_server.py
python_PYTHON += STATGUI.py STATview.py

if ENABLE_PYTHON2
python_PYTHON += xdot.py
endif
bin_SCRIPTS += STATGUI STATview stat-gui stat-view

endif

if ENABLE_STATBENCH
bin_SCRIPTS += STATBench stat-bench
endif

EXTRA_DIST = gui/pyproject.toml gui/setup.py gui/MANIFEST.in
EXTRA_DIST += gui/stat_gui/__init__.py gui/stat_gui/entry.py gui/install.sh
EXTRA_DIST += gui/pixi.toml