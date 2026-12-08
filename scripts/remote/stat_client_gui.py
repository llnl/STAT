# SPDX-FileCopyrightText: Copyright (c) 2007-2020, Lawrence Livermore National Security, LLC.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# LLNL-CODE-750488.
# SPDX-License-Identifier: BSD-3-Clause

"""Control a remote STAT sampling session from the desktop GUI.

RemoteGUI supplies the attach, sample, and detach callbacks for the classic
STAT window. It translates the selected job or PID and the GUI settings into
requests to stat-gui-server over SSH. RemoteSession tracks the attachment and
keeps local copies of graphs and source files for the viewer.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import hashlib
import os
import re
from pathlib import Path
import shutil
import tempfile
import time

from remote.stat_client_connection import StatRemoteClient, resolve_flux_job
from remote import stat_client_slurm


SCHEDULERS = {'auto': 'Auto', 'slurm': 'Slurm', 'flux': 'Flux', 'lsf': 'LSF', 'alps': 'ALPS'}


def add_remote_arguments(parser):
    """Register SSH connection, scheduler, and remote sampling options."""
    parser.add_argument('--remote-login', help='SSH login, e.g. user@cluster')
    parser.add_argument('--remote-prefix', help='STAT installation on the SSH server')
    parser.add_argument('--remote-server-host', help='explicit second SSH hop')
    parser.add_argument('--ssh-option', action='append', default=[], help='extra OpenSSH argument (repeatable)')

    parser.add_argument('--scheduler', choices=SCHEDULERS, default='auto')
    parser.add_argument('--flux-allocation', metavar='ALLOCATION_ID', help='outer Flux allocation containing the application')
    parser.add_argument('--remote-job', metavar='JOB_ID', help='scheduler job to attach to (e.g. Slurm job ID, inner Flux application job ID)')

    parser.add_argument('--backend', choices=['dyninst', 'pystack', 'gdb'])
    parser.add_argument('--native', action='store_true', help='include native PyStack frames')


def add_gui_arguments(gui_parser, version="4.3.0", have_pystack=True):
    """Register options for STAT GUI startup and for standalone help without GTK."""
    trace_group = gui_parser.add_mutually_exclusive_group()
    trace_group.add_argument("-P", "--withpc", help="sample program counter in addition to function name", action="store_true")
    trace_group.add_argument("-m", "--withmoduleoffset", help="sample module offset only", action="store_true")
    trace_group.add_argument("-i", "--withline", help="sample source line number in addition to function name", action="store_true")
    gui_parser.add_argument("-s", "--sleep", help="sleep for the specified number of seconds before attaching", metavar="SLEEPTIME", type=int)
    gui_parser.add_argument("-o", "--withopenmp", help="translate OpenMP stacks to logical application view", action="store_true")
    gui_parser.add_argument("-w", "--withthreads", help="sample helper threads in addition to the main thread", action="store_true")
    gui_parser.add_argument("-y", "--pythontrace", help="gather Python script level stack traces", action="store_true")

    gui_parser.set_defaults(pystack=False)
    if have_pystack:
        gui_parser.add_argument("-K", "--pystack", help="gather Python application stack traces using PyStack", action="store_true")

    gui_parser.add_argument("--with-children", help="include descendants with Dyninst or PyStack",
                            action="store_true")
    gui_parser.add_argument("-U", "--countrep", help="only gather count and a single representative", action="store_true")

    gui_parser.add_argument("-d", "--debugdaemons", help="launch the daemons under the debugger", action="store_true")
    gui_parser.add_argument("-j", "--jobid", help="append specified job ID to output directory name")
    gui_parser.add_argument("-L", "--logdir", help="logging output directory")
    gui_parser.add_argument("-l", "--log", help="enable debug logging", choices=['FE', 'BE', 'CP'], action="append")

    gui_parser.add_argument("-G", "--gdb", help="use the GDB backend", action="store_true")
    gui_parser.add_argument("-W", "--with-device-threads", help="include CUDA device stacks with the GDB backend",
                            action="store_true")
    gui_parser.add_argument("-Q", "--cudaquick", help="gather less comprehensive, but faster cuda traces", action="store_true")

    trace_group.add_argument("-M", "--mrnetprintf", help="use MRNet's print for logging", action="store_true")
    if version is not None:
        gui_parser.add_argument('--version', action='version', version='%(prog)s {version}'.format(version=version))

    attach_group = gui_parser.add_mutually_exclusive_group()
    attach_group.add_argument("-a", "--attach", help="attach to the specified [hostname:]PID", metavar='LAUNCHERPID')
    attach_group.add_argument("-C", "--create", help="launch the application under STAT's control. All args after -C are used to launch the app", nargs=argparse.REMAINDER)
    attach_group.add_argument("-I", "--serial", help="attach to the specified [<exe>@<host>:<pid>]+. All args after -I are interpreted as serial processes to attach to", nargs=argparse.REMAINDER)

    add_remote_arguments(gui_parser)


def gui_help():
    parser = argparse.ArgumentParser(description='STAT GUI: attach locally or over SSH; browse saved graphs with stat-view.',
        epilog='Use stat-gui [connection options] --list-jobs [--scheduler slurm|flux] to print running jobs as JSON.')
    add_gui_arguments(parser)
    parser.print_help()


def resolve_gui_backend(args):
    """Resolve backend aliases and validate options shared by native and Remote Connect startup."""
    for selected, backend in ((args.gdb, 'gdb'), (args.pystack, 'pystack')):
        if selected:
            if args.backend and args.backend != backend:
                raise SystemExit('Select only one sampling backend.')
            args.backend = backend

    if args.with_children and args.backend == 'gdb':
        raise SystemExit('--with-children requires the Dyninst or PyStack backend.')


class RemoteSession:
    """Own a connection and keep ownership until detach is acknowledged."""

    def __init__(self, client):
        """Prepare session state and temporary storage for downloaded files."""
        self.client = client
        self.session_id = None
        self.state = 'new'
        self.health = {}
        self.files = tempfile.TemporaryDirectory(prefix='stat-remote-')
        self.sources = {}

    def connect(self):
        """Start the server connection and read its capabilities."""
        self.client.ensure_remote_server()
        self.health = self.client.remote_health
        return self.health

    def request(self, method, params=None, on_progress=None):
        """Send a request and retain the session ID and state reported by the server."""
        params = dict(params or {})
        if self.session_id is not None:
            params['session_id'] = self.session_id
        try:
            result = self.client.request(method, params, on_progress=on_progress)
        except Exception as exc:
            # a failed attach can still leave the server responsible for a paused target.
            context = getattr(exc, 'error', {}).get('context') or {}
            self.session_id = context.get('session_id', self.session_id)
            self.state = context.get('state', self.state)
            raise

        self.session_id = result.get('session_id', self.session_id)
        self.state = result.get('state', self.state)
        return result

    def attach(self, params):
        """Attach to a target using a backend advertised by the server."""
        if self.session_id is not None:
            raise RuntimeError('Detach the current application first')
        if params['backend'] not in self.health.get('supported_backends', []):
            raise RuntimeError('The server does not provide %s' % params['backend'])
        return self.request('sessions.attach', dict(params, initial_sample=False))

    def detach(self):
        """Release the target and clear the session ID after server acknowledgement."""
        if self.session_id is not None:
            result = self.request('sessions.detach')
            if result.get('state') != 'detached':
                raise RuntimeError('Server did not acknowledge detach')
            self.session_id = None

    def save_dot(self, result):
        """Save a returned DOT graph for display in a local viewer tab."""
        path = Path(self.files.name) / os.path.basename(result.get('dot_filename') or 'remote.dot')
        path.write_text(result['dot_text'])
        return str(path), result['dot_text']

    def source(self, source, ranks, session_id):
        """Return a cached file or fetch it through the ranks represented by the selected node."""
        key = (session_id, source)
        if key in self.sources and os.path.isfile(self.sources[key]):
            return self.sources[key]
        if session_id != self.session_id or session_id is None:
            raise RuntimeError('Source is unavailable after detaching this session')

        result = self.request('sources.get', {'source': source, 'ranks': ranks[:16]})

        identity = hashlib.sha256(('%s\0%s' % key).encode()).hexdigest()
        path = Path(self.files.name) / (identity + '-' + (os.path.basename(source) or 'source'))
        path.write_bytes(base64.b64decode(result['content_b64'], validate=True))
        self.sources[key] = str(path)
        return str(path)

    def close(self):
        """Detach and release the SSH connection and temporary files."""
        try:
            self.detach()
        finally:
            try:
                self.client.close(permanent=True)
            finally:
                self.files.cleanup()


def _run_with_gtk(function, *args):
    """Run a remote operation while GTK continues processing events."""
    from STATview import run_gtk_main_loop

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(function, *args)
        while not future.done():
            run_gtk_main_loop()
            time.sleep(.02)
        return future.result()


def _ssh_client_for_args(args, allocation, *, diagnostic=None, discovery=False):
    """Create an SSH client for the selected STAT installation and Flux allocation."""
    prefix = args.remote_prefix
    command = StatRemoteClient.command_for_prefix(prefix) if prefix else 'stat-gui-server'
    return StatRemoteClient.ssh(args.remote_login, command, ssh_options=args.ssh_option,
                                remote_prefix=prefix, remote_server_host=args.remote_server_host,
                                flux_allocation=allocation, discovery=discovery, diagnostic=diagnostic)


def _start_remote_session(args, client):
    """Check server health and requested capabilities before handing off ownership."""
    session = RemoteSession(client)
    try:
        health = session.connect()
        supported = health.get('supported_backends')
        if not supported:
            raise ValueError('The STAT server provides no sampling backends')
        if args.backend and args.backend not in supported:
            raise ValueError('The server does not provide the requested %s backend' % args.backend)
        if args.cudaquick and not health.get('cuda_quick'):
            raise ValueError('The server does not support CUDA Quick sampling')
        return session
    except Exception:
        with suppress(Exception):
            session.close()
        raise


def _open_remote_session(args, diagnostic=None, discovery=True):
    """Open the browsing route, or the native route when sampling is requested."""
    # An explicit Flux allocation starts the server in that allocation.
    client = _ssh_client_for_args(args, args.flux_allocation, diagnostic=diagnostic,
                                  discovery=discovery and not args.flux_allocation)
    return _start_remote_session(args, client)


def validate_remote_arguments(args):
    """Apply backend aliases and reject incompatible remote startup options."""
    if args.create is not None:
        raise SystemExit('--create is unavailable in remote mode. Attach to an existing process or job.')

    resolve_gui_backend(args)
    if args.with_device_threads and args.backend != 'gdb':
        raise SystemExit('--with-device-threads requires the GDB backend.')
    if args.cudaquick and not args.with_device_threads:
        raise SystemExit('--cudaquick requires --with-device-threads.')


class RemoteGUI:
    """Handle attach and sample actions in the STAT GUI by sending requests over SSH and displaying the returned call graphs."""

    supports_cuda_quick = False
    supports_device_threads = False
    remote = None
    remote_busy = False
    closing = False

    def __init__(self, args, startup_session=None):
        """Prepare to transfer a checked session into the shared STAT window."""
        self.status_rows = []
        self.remote = None
        self._startup_session = startup_session
        self.remote_busy = False
        self.closing = False

        super().__init__(args)
        self.setup_remote_window()

    def pack_graph_notebook(self, box):
        """Group the graph tabs and their connection status in a vertical column."""
        from STATview import gtk

        self.graph_column = gtk.VBox()
        super().pack_graph_notebook(self.graph_column)
        box.pack_start(self.graph_column, True, True, 0)

    def setup_remote_window(self):
        """Install the main status row, refresh timer, and window-close handler once."""
        from gi.repository import GLib
        if not self.status_rows:
            self.add_status_row(self.graph_column)
            self.connect('delete-event', self._delete)
            timer = GLib.timeout_add_seconds(1, self.update_remote_status)
            self.connect('destroy', lambda widget: GLib.source_remove(timer))

    def add_status_row(self, container):
        """Add a spinner and connection label to the main window or Attach dialog for Remote Connect."""
        from STATview import gtk

        row = gtk.HBox(spacing=6)
        row.set_border_width(4)
        spinner = gtk.Spinner()
        label = gtk.Label()
        row.pack_start(spinner, False, False, 0)
        row.pack_start(label, False, False, 0)
        container.pack_start(row, False, False, 0)

        widgets = (spinner, label)
        self.status_rows.append(widgets)
        row.connect('destroy', lambda widget: self.status_rows.remove(widgets))
        row.show_all()
        self.update_remote_status()

    def update_remote_status(self, operation=None):
        """Refresh both footers on the GTK thread. Inspect the local SSH process only."""
        if self.remote_busy and operation is None:
            return True

        proc = self.remote.client.proc if self.remote else None
        connected = proc is not None and proc.poll() is None
        state = operation or ('Ready' if connected else 'Disconnected')
        text = ' · '.join(filter(None, ('Remote', self.remote_args.remote_login, state)))

        for spinner, label in self.status_rows:
            if label.get_text() != text:
                label.set_text(text)
            if spinner.get_property('active') != bool(operation):
                spinner.set_property('active', bool(operation))
        return True

    def set_action_sensitivity(self, state):
        """Enable session actions according to the state of the remote attachment."""
        super().set_action_sensitivity(state)
        if self.remote and self.remote.session_id and state != 'busy':
            # Failed attach cleanup can leave a session owned before its first
            # sample. Always allow acknowledged detach in that state.
            for action in self.actiongroup.list_actions():
                if action.get_name() in ('Attach', 'ReAttach'):
                    action.set_sensitive(False)
                elif action.get_name() == 'Detach':
                    action.set_sensitive(True)

    def _run(self, operation, function, *args):
        """Keep GTK responsive without reentering a transport request."""
        if self.remote_busy:
            raise RuntimeError('A remote operation is already in progress')

        self.remote_busy = True
        self.set_action_sensitivity('busy')
        self.update_remote_status(operation)
        try:
            return _run_with_gtk(function, *args)
        finally:
            self.remote_busy = False
            self.update_remote_status()
            state = self.remote.state if self.remote else 'new'
            self.set_action_sensitivity({'attached': 'paused', 'detached': 'detached'}.get(state, state))

    def _error(self, exc):
        """Dismiss the wait dialog and display the remote error."""
        from STATview import show_error_dialog, stat_wait_dialog

        stat_wait_dialog.destroy()
        show_error_dialog('Remote STAT: %s' % exc, self, get_ssh_output=getattr(exc, 'recent_ssh_output', None))
        return False

    def _delete(self, *args):
        """Keep the window open while a remote request is in progress."""
        return self.remote_busy

    def on_attach(self, action):
        """Connect to the selected server and open the scheduler attach dialog."""
        self.setup_remote_window()
        self.show_all()
        args = self.remote_args
        try:
            if self.remote and self.remote.state == 'detached':
                self._run('Closing connection…', self.remote.close)
                self.remote = None
            scheduler = args.scheduler
            self._connect_from_args(discovery=not args.flux_allocation)
            info = self.remote.health
            if scheduler == 'auto':
                detected = 'flux' if args.flux_allocation else info['scheduler']
                if detected in ('slurm', 'flux'):
                    scheduler = detected
        except Exception as exc:
            return self._error(exc)

        schedulers = info.get('job_schedulers', ['slurm'])
        self.types['Resource Manager'] = [name.title() for name in dict.fromkeys([scheduler, *schedulers])]
        self.options['Resource Manager'] = scheduler.title()
        return self.show_attach_dialog(remote=True)

    def _ssh_client(self, allocation=None, discovery=False):
        """Configure the selected route for discovery or sampling."""
        return _ssh_client_for_args(self.remote_args, allocation, discovery=discovery)

    def _use_flux_instance(self, allocation, sampling=False):
        """Reuse a matching Flux connection when it can handle the requested operation."""
        if self.remote:
            client = self.remote.client
            same_host = client.remote_server_host == self.remote_args.remote_server_host
            needs_native = sampling and client.discovery
            if same_host and client.flux_allocation == allocation and not needs_native:
                return

        discovery = not allocation and not sampling
        self.connect_client(self._ssh_client(allocation, discovery=discovery))

    def _connect_from_args(self, discovery=False):
        """Open the requested SSH route and initialize the server's sampling options."""
        self.setup_remote_window()
        if self.remote is None:
            args = self.remote_args
            session = self._startup_session
            self._startup_session = None
            if session is None:
                session = self._run('Connecting…', _open_remote_session, args, None, discovery)

            self._set_remote_session(session)
            self._configure_sampling_options(session.health)

        # A dialog may hand off a browsing session even when a PID was supplied at startup.
        if self.remote.client.discovery and not discovery:
            self.connect_client(self._ssh_client(self.remote_args.flux_allocation))

    def _configure_sampling_options(self, info):
        """Set sampling controls from portable metadata or the running server."""
        args = self.remote_args
        self.types['Sampling Backend'] = info['supported_backends']
        backend = args.backend or info['supported_backends'][0]
        self.options['GDB Path'] = ''
        self.options['Use PyStack'] = backend == 'pystack'
        self.options['GDB BE'] = backend == 'gdb'
        self.options['With Device Threads'] = args.with_device_threads
        self.options['With CUDA Quick'] = args.cudaquick
        self.supports_cuda_quick = bool(info.get('cuda_quick'))
        self.supports_device_threads = 'gdb' in self.types['Sampling Backend']

        if args.native:
            self.options['PyStack Frames'] = 'Python + C/C++'

    def connect_client(self, client):
        """Check a new server connection before replacing the current one."""
        session = self._run('Connecting…', _start_remote_session, self.remote_args, client)
        try:
            if self.remote:
                self._run('Closing connection…', self.remote.close)
        except Exception:
            session.close()
            raise

        self._set_remote_session(session)

    def _set_remote_session(self, session):
        self.remote = session
        self.supports_cuda_quick = session.health.get('cuda_quick', False)
        self.supports_device_threads = 'gdb' in session.health['supported_backends']
        self.update_remote_status()

    def setup_job_picker(self, box, frame, dialog, attach_button):
        """Connect the job ID field and running-job selector to launcher discovery."""
        self.add_status_row(dialog.vbox)
        self.attach_button = attach_button
        self.filter_entry.set_text('')
        dialog.set_destroy_with_parent(True)
        self.jobid_entry.set_text(self.remote_args.remote_job or '')

        super().setup_job_picker(box, frame, dialog)
        if not self.picker_scheduler:
            self.on_update_process_listing(None, frame, dialog)

    def job_picker_scheduler(self):
        """Return the scheduler selected for remote job discovery."""
        scheduler = self.options['Resource Manager']
        return None if scheduler == 'Auto' else scheduler

    def _list_running_jobs(self, scheduler):
        # list jobs across allocations unless the user supplied --flux-allocation.
        allocation = self.remote_args.flux_allocation if scheduler == 'flux' else None
        if scheduler == 'flux' or self.remote is None or self.remote.client.flux_allocation:
            self._use_flux_instance(allocation)

        params = {'scheduler': scheduler, 'recursive': not allocation}
        return self._run('Refreshing jobs…', self.remote.request, 'jobs.list', params)['jobs']

    def _list_slurm_steps(self, jobid=None):
        """Query steps where Slurm was detected, using the server environment when needed."""
        if self.remote.client.flux_allocation:
            self._use_flux_instance(None)
        params = {'jobid': jobid} if jobid is not None else {}
        return self._run('Listing job steps…', self.remote.request, 'jobs.steps', params)['steps']

    def on_update_job_id(self, widget, frame, dialog, entry):
        """Look up the job entered in the Attach dialog through the remote connection."""
        self.on_update_process_listing(widget, frame, dialog)

    def on_update_process_listing(self, widget, frame, dialog, listing_filter=None):
        """Show matching launchers or explain how to attach to the selected Flux job."""
        from STATview import gtk, gtk_wrap_new_with_label_from_widget

        self.clear_launcher(frame)
        jobid = self.jobid_entry.get_text().strip()
        if not jobid:
            if not self.picker_scheduler:
                self.show_job_status(frame, 'No Slurm or Flux scheduler detected. To attach by launcher PID, use -a PID.')
            return

        scheduler = self.options['Resource Manager'].lower()

        if scheduler == 'flux':
            try:
                job = self.find_flux_job(jobid)
                allocation = job.get('allocation') or self.remote_args.flux_allocation
                self.flux_target = allocation, job['jobid']

                self.show_flux_job(frame, job, allocation)
                self.attach_button.set_sensitive(True)
            except Exception as exc:
                self.show_job_status(frame, str(exc))
            return

        if scheduler == 'slurm':
            dialog.set_sensitive(False)
            frame.set_label('Job Steps')

            try:
                steps = self._list_slurm_steps(jobid.partition('.')[0])
                box = gtk.VBox()
                self.show_slurm_step_details(dialog, box, steps)
                frame.add(box)
                box.show_all()
            except Exception as exc:
                self.show_job_status(frame, str(exc))
            finally:
                dialog.set_sensitive(True)
            return

        dialog.set_sensitive(False)

        try:
            # Other resource managers resolve the job ID to launcher hosts and PIDs.
            result = self._run(
                'Finding launcher for job %s…' % jobid, self.remote.request,
                'jobs.resolve', {'scheduler': scheduler, 'jobid': jobid},
            )
            host = result['remote_host']
            details = {p['pid']: p['command_line'] for p in result['processes']}
            pattern = re.compile(self.filter_entry.get_text())
            processes = []

            for pid in result['pids']:
                command = details.get(pid) or result['launcher_exe']
                if pattern.search(command if self.options['Filter Full Command Line'] else command.split()[0]):
                    processes.append((pid, command))

            if not processes:
                self.show_job_status(frame, 'No matching launcher for job %s.' % jobid)
                return

            self.options['Remote Host'] = host
            self.rh_entry.set_text(host)
            frame.set_label('Current Process List (%s)' % host)

            box = gtk.VBox()
            group = None
            if len(processes) > 1:
                # keep all launchers unselected until the user picks one.
                group = gtk_wrap_new_with_label_from_widget(None, '')
                group.set_no_show_all(True)
                box.pack_start(group, False, False, 0)
            self.pack_process_list(box, processes, True, group)
            self.attach_button.set_sensitive(self.options['PID'] is not None)

            scroll = gtk.ScrolledWindow()
            scroll.add_with_viewport(box)
            frame.add(scroll)
            scroll.show_all()
        except Exception as exc:
            if getattr(exc, 'error', {}).get('code') == 'job_resolve_failed':
                self.show_job_status(frame, 'Could not find a running launcher for job %s. Refresh Jobs or select another job.' % jobid)
            else:
                self.show_job_status(frame, str(exc))
        finally:
            dialog.set_sensitive(True)

    def find_flux_job(self, jobid):
        """Resolve a typed application ID across allocations, or use the selected dropdown row."""
        allocation = self.remote_args.flux_allocation
        row = self.flux_rows.get(jobid)
        if row and (allocation or self.running_jobs.get_active_id() == jobid):
            return row

        if allocation:
            typed_id = jobid.replace('ƒ', 'f')
            for row in self.flux_rows.values():
                if typed_id in (row['id'], row['jobid'].replace('ƒ', 'f')):
                    return row

            # with a known allocation, Flux can attach by ID even when listing is unavailable.
            return {'jobid': jobid}

        return resolve_flux_job(self._list_running_jobs('flux'), jobid)

    def pid_toggle_cb(self, button, pid, command):
        """Update the selected PID and enable Attach when a launcher is selected."""
        super().pid_toggle_cb(button, pid, command)
        self.attach_button.set_sensitive(self.options['PID'] is not None)

    def get_slurm_step_command(self, step):
        """Read the launcher command through the same route as its step listing."""
        params = {'jobid': step['id'].partition('.')[0], 'step_id': step['id']}
        return self._run('Reading launcher command…', self.remote.request, 'jobs.step_command', params)['command']

    def select_slurm_step(self, step):
        """Enable Attach when a Slurm step with a launcher is selected."""
        super().select_slurm_step(step)
        self.attach_button.set_sensitive(step is not None)

    def clear_launcher(self, frame):
        """Clear the launcher selection and disable Attach until a new target is ready."""
        self.flux_target = None
        self.slurm_step_id = None
        self.options['PID'] = None
        self.options['Remote Host'] = ''
        self.rh_entry.set_text('')
        frame.set_label('Selected Flux Job' if self.options['Resource Manager'] == 'Flux' else 'Current Process List')
        self.attach_button.set_sensitive(False)
        if frame.get_child():
            frame.remove(frame.get_child())

    def attach_cb(self, attach_dialog, launch, serial, application_option=None):
        """Build an attach target from the Flux job ID or selected launcher PID."""
        jobid = self.jobid_entry.get_text().strip() if attach_dialog is not None else None
        if jobid and self.options['Resource Manager'] == 'Flux':
            if self.flux_target is None:
                return False
            target = dict(mode='jobid', scheduler='flux', jobid=self.flux_target[1])
        else:
            target = dict(mode='attach', remote_host=self.options['Remote Host'], pid=self.options['PID'])
        return self.attach_target(attach_dialog, target, jobid)

    def attach_serial_processes_cb(self, entry=None, attach_dialog=None, in_processes=None):
        """Attach to the process list supplied on the command line or in the dialog."""
        processes = in_processes if in_processes is not None else entry.get_text().split()
        return self.attach_target(attach_dialog, dict(mode='serial', processes=processes))

    def attach_target(self, dialog, target, jobid=None):
        """Apply dialog settings, verify the target, and start the remote attachment."""
        try:
            slurm_job = jobid and self.options['Resource Manager'] == 'Slurm'

            if dialog is not None:
                dialog.set_sensitive(False)
                self.update_attach_options()
                self.update_sample_options()

            if jobid and self.options['Resource Manager'] == 'Flux':
                self._use_flux_instance(self.flux_target[0], sampling=True)
            elif slurm_job:
                self.prepare_slurm_launcher(jobid.partition('.')[0], target['remote_host'], target['pid'])
            else:
                self._connect_from_args()

            params = self.get_remote_params()
            if params['backend'] == 'gdb' and self.options['GDB Path'].strip():
                params['gdb_path'] = self.options['GDB Path'].strip()
            params.update(target)
            if params.get('remote_host') == self.remote.health['hostname']:
                params['remote_host'] = 'localhost'
            self._attach_remote(params)
            return 0
        except Exception as exc:
            return self._error(exc)
        finally:
            if dialog is not None:
                dialog.set_sensitive(True)
                # An attached session needs the main window's Detach action even if sampling failed.
                if self.remote and self.remote.session_id:
                    dialog.response(0)

    def prepare_slurm_launcher(self, jobid, host, pid):
        """Recheck the selected launcher through the route used for this attach."""
        if not self.remote_args.remote_server_host and (self.remote.client.discovery or self.remote.health['hostname'] != host):
            client = self._run('Selecting server host…', stat_client_slurm.resolve_on_login, self.remote.client,
                               jobid, (host, pid), self.slurm_step_id)
            self.connect_client(client)
            return

        self._connect_from_args()
        # The server can stay put, but the selected launcher must still own this step.
        result = self._run('Checking launcher…', self.remote.request, 'jobs.steps', {'jobid': jobid})
        self.check_slurm_step(result['steps'], host, pid)

    def _attach_remote(self, params):
        """Attach to the target, remember it for reattach, and collect the first sample."""
        self.last_remote_target = dict(params)
        self._run('Attaching…', self.remote.attach, params)
        self.attached = True
        self.reattach = True
        if self.sample() is False:
            raise RuntimeError('Attached, but the first sample failed. Detach or retry sampling.')

    def get_remote_params(self):
        """Translate the current GUI settings into server request parameters."""
        options = self.options
        backend = self.get_sampling_backend()

        # The two backends that sample children share the flag, while mixed Python frames require PyStack.
        params = dict(
            backend=backend,
            cuda_quick=options.get('With CUDA Quick', False),
            with_threads=options.get('With Threads', False),
            with_device_threads=options.get('With Device Threads', False),
            with_children=backend != 'gdb' and options['With Children'],
            native=backend == 'pystack' and options['PyStack Frames'] == 'Python + C/C++',
            sample_type=options['Sample Type'],
            edge_type=options['Edge Type'],
            num_retries=options['Num Retries'],
            retry_freq=options['Retry Frequency (us)'],
            max_threads_per_daemon=options['Max Threads Per Daemon'],
            clear_on_sample=options['Clear On Sample'],
        )

        # keys must match remote API parameters; values must match the option names in STATGUI.py.
        fields = {
            'with_openmp': 'With OpenMP', 'python_trace': 'Gather Python Traces',
            'topology_type': 'Topology Type', 'topology': 'Topology',
            'communication_nodes': 'Communication Nodes', 'cp_policy': 'CP Policy',
            'comm_procs_per_node': 'Communication Processes per Node',
            'daemons_per_node': 'Daemons per Node', 'output_job_id': 'Output Job ID',
            'verbosity': 'Verbosity Type', 'debug_backends': 'Debug Backends',
            'check_node_access': 'Check Node Access', 'log_frontend': 'Log Frontend',
            'log_backend': 'Log Backend', 'log_cp': 'Log CP', 'log_sw': 'Log SW',
            'log_swerr': 'Log SWERR', 'use_mrnet_printf': 'Use MRNet Printf',
        }
        params.update((field, options[option]) for field, option in fields.items() if option in options)
        if options.get('Log Dir'):
            params['log_dir'] = options['Log Dir']
        params['var_spec'] = getattr(self, 'var_spec', [])
        return params

    def launch_application_cb(self, *args):
        """Explain that remote GUI sampling requires an existing target."""
        return self._error(RuntimeError('Select an existing PID or scheduler job to attach'))

    def on_reattach(self, action):
        """Attach again using the last target and its sampling parameters."""
        try:
            self._attach_remote(self.last_remote_target)
            return 0
        except Exception as exc:
            return self._error(exc)

    def _control(self, operation, method):
        """Run a session control request and report errors in the GUI."""
        try:
            self._run(operation, self.remote.request, method)
            return 0
        except Exception as exc:
            return self._error(exc)

    def on_pause(self, action=None):
        """Ask the server to pause the attached application."""
        return self._control('Pausing application…', 'sessions.pause')

    def on_resume(self, action=None):
        """Ask the server to continue the attached application."""
        return self._control('Resuming application…', 'sessions.resume')

    def sample(self, keep_var_spec=False):
        """Request one snapshot and display its call graph."""
        return self._sample(False)

    def sample_multiple(self):
        """Request repeated sampling and display the merged graph."""
        return self._sample(True)

    def _collect_multiple(self, params):
        """Display the server's progress while one SSH request collects all snapshots."""
        from gi.repository import GLib
        from STATview import stat_wait_dialog

        def collect():
            dialog = stat_wait_dialog.wait_dialog
            dialog.set_modal(True)
            dialog.set_deletable(False)
            bar = stat_wait_dialog.progress_bar
            bar.set_show_text(True)
            bar.set_text('Waiting for the first sample…')

            def display(event):
                if stat_wait_dialog.wait_dialog is dialog and dialog.get_visible():
                    fraction = max(bar.get_fraction(), event['fraction'])
                    if 'trace_index' in event:
                        bar.set_text('Sample %d of %d' % (event['trace_index'], event['trace_count']))
                    else:
                        bar.set_text('Gathering merged graph…')
                    if event.get('task_complete'):
                        stat_wait_dialog.update(fraction)
                    else:
                        bar.set_fraction(fraction)
                return False

            # the SSH worker posts progress to the GTK thread.
            def on_progress(event):
                GLib.idle_add(display, event)

            return self._run('Sampling stacks…', self.remote.request, 'sessions.sample_multiple', params, on_progress)

        # the server owns the sampling loop and cannot cancel an in-flight request.
        return stat_wait_dialog.show_wait_dialog_and_run(
            collect, (), ['Sample Stack Traces', 'Gather Stack Traces'], self, cancelable=False)

    def _sample(self, multiple):
        """Send the sampling request and populate tabs with the requested graphs."""
        try:
            self.update_sample_options()
            params = self.get_remote_params()
            if multiple:
                params.update(
                    num_traces=self.options['Num Traces'],
                    trace_frequency_ms=self.options['Trace Frequency (ms)'],
                )
                result = self._collect_multiple(params)
                if result is False:
                    return False  # the wait dialog already displayed the request error
            else:
                result = self._run('Sampling stacks…', self.remote.request, 'sessions.sample', params)

            # give each snapshot its own tab and leave the final tab for the merged graph.
            if multiple and self.options['Gather Individual Samples']:
                for snapshot in result.get('samples', []):
                    self._show_dot(snapshot)
                    self.create_new_tab()
                    self.notebook.set_current_page(len(self.tabs) - 1)

            self._show_dot(result)
            return 0
        except Exception as exc:
            return self._error(exc)

    def _show_dot(self, result):
        """Load a returned graph and bind its source lookup to the session that sampled it."""
        from STAThelper import get_task_list
        filename, dot = self.remote.save_dot(result)
        page = self.notebook.get_current_page()
        self.tabs[page].history_view.get_buffer().set_text('')
        self.set_dotcode(dot, filename, page)
        self.tabs[page].label.set_text(os.path.basename(filename))

        session_id = self.remote.session_id
        owner = self.remote

        def resolve(source, node):
            """Fetch the selected source using rank information from this graph."""
            try:
                ranks = get_task_list(getattr(node, 'edge_label', ''))
            except (ValueError, IndexError):
                ranks = []
            return self._run('Fetching source…', owner.source, source, ranks, session_id)

        self.tabs[page].widget.graph.source_resolver = resolve
        self.update_history()

    def update_prefs_and_sample_cb(self, sample_function, widget, dialog, action):
        """Apply the initial run time before starting the selected sample."""
        from STATview import stat_wait_dialog

        def wait_before_sample(seconds):
            wait_dialog = stat_wait_dialog.wait_dialog
            wait_dialog.set_title('Run Time Before Sample')
            wait_dialog.set_modal(True)
            wait_dialog.set_deletable(False)
            self.sleep(seconds)

        dialog.hide()
        try:
            self.update_sample_options()
            seconds = self.options['Run Time Before Sample (sec)']
            if seconds > 0:
                if self.remote.state != 'running' and self.on_resume() is False:
                    return False
                if stat_wait_dialog.show_wait_dialog_and_run(wait_before_sample, (seconds,), parent=self) is False:
                    return False
            return sample_function()
        finally:
            dialog.destroy()

    def _derive_graph(self, function, *args):
        """Carry the source resolver over when a viewer action replaces the graph."""
        resolver = self.get_current_graph().source_resolver
        result = function(*args)
        if result:
            self.get_current_graph().source_resolver = resolver
        return result

    def on_reset_layout(self, invert=False):
        """Reset the layout while preserving remote source lookup."""
        return self._derive_graph(super().on_reset_layout, invert)

    def on_translate(self):
        """Translate the graph while preserving remote source lookup."""
        return self._derive_graph(super().on_translate)

    def on_cache_sources(self, action):
        """Copy remote source files into the viewer cache for this graph."""
        from STATview import get_cache_file_path, dot_file_path_split

        graph = self.get_current_graph()
        if graph.source_resolver is None:
            return super().on_cache_sources(action)

        copied = set()
        try:
            directory, _ = dot_file_path_split(graph)
            # merged nodes can list several source paths; use the first node for each path to identify ranks to query.
            for node in graph.nodes:
                for source in node.attrs.get('source', '').split('\\n'):
                    if source in ('', '?', '(null)') or source in copied:
                        continue

                    local = graph.source_resolver(source, node)
                    destination = Path(get_cache_file_path(directory, source))
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(local, destination)
                    copied.add(source)
        except Exception as exc:
            return self._error(exc)

    def get_full_edge_label(self, widget, button_clicked, node):
        """Explain how to obtain all ranks for an edge sampled in representative mode."""
        from STATview import show_error_dialog

        show_error_dialog(
            'Resample with the full list edge option to retrieve all ranks.', self)

    def on_properties(self, action):
        """Show the server's current application status."""
        from STATview import gtk
        import json
        try:
            result = self._run('Getting application status…', self.remote.request, 'sessions.status')
            dialog = gtk.Dialog('Remote application', self)
            dialog.vbox.pack_start(gtk.Label(json.dumps(result, indent=2)), True, True, 5)
            dialog.add_button('Close', gtk.ResponseType.CLOSE)
            dialog.show_all()
            dialog.run()
            dialog.destroy()
        except Exception as exc:
            self._error(exc)

    def on_about(self, action):
        """Display version information for the remote GUI."""
        from STATview import gtk

        dialog = gtk.AboutDialog(transient_for=self)
        dialog.set_program_name('STAT remote GUI')
        dialog.set_version('4.3.0')
        dialog.run()
        dialog.destroy()

    def on_detach(self, widget=None, **kwargs):
        """Wait for remote detach before enabling another attachment."""
        try:
            self._run('Detaching…', self.remote.detach)
            self.attached = False
            self.set_action_sensitivity('detached')
            return 0
        except Exception as exc:
            return self._error(exc)

    def on_fatal_error(self):
        """Keep detach available if the server still owns the attachment."""
        if self.remote and self.remote.session_id:
            self.set_action_sensitivity('paused')

    def on_destroy(self, action):
        """Close the remote session before leaving the GTK main loop."""
        from STATview import gtk

        if self.remote_busy or self.closing:
            return
        self.closing = True
        if self.remote:
            try:
                self._run('Closing connection…', self.remote.close)
            except Exception as exc:
                import sys
                sys.stderr.write('Remote detach unconfirmed: %s\n' % exc)
        gtk.main_quit()
