# SPDX-FileCopyrightText: Copyright (c) 2007-2020, Lawrence Livermore National Security, LLC.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# LLNL-CODE-750488.
# SPDX-License-Identifier: BSD-3-Clause

"""Collect a remote connection route before the STAT job picker opens.

Test Connection checks server health and closes its SSH session. Connect
hands the open session to the job picker and remembers the route locally.
"""

import argparse
from collections import deque
from contextlib import closing, contextmanager, suppress
import fcntl
import json
from pathlib import Path
import shlex
import tempfile
from threading import Lock

from remote.stat_client_gui import SCHEDULERS, _open_remote_session, _run_with_gtk


# These fields are persisted together. Extra SSH arguments are launch-specific.
CONNECTION_FIELDS = (
    'remote_login',
    'remote_prefix',
    'remote_server_host',
    'scheduler',
    'flux_allocation',
)
RECENT_CONNECTION_LIMIT = 30
RECENT_CONNECTION_MAX_BYTES = 64 * 1024


def _read_recent_connections(path):
    """Read the local connection history, treating missing or unusable data as empty."""
    try:
        with path.open('rb') as stream:
            data = stream.read(RECENT_CONNECTION_MAX_BYTES + 1)
        if len(data) > RECENT_CONNECTION_MAX_BYTES:
            return []
        rows = json.loads(data.decode('utf-8'))
    except (OSError, ValueError, RecursionError):
        return []

    if not isinstance(rows, list):
        return []

    # Validate each saved route before passing its values to GTK.
    history = []
    for row in rows[:RECENT_CONNECTION_LIMIT]:
        if not isinstance(row, dict) or row.keys() != set(CONNECTION_FIELDS):
            continue
        if any(not isinstance(value, str) or '\x00' in value for value in row.values()):
            continue
        if not row['remote_login'].strip() or row['scheduler'] not in SCHEDULERS:
            continue
        try:
            ''.join(row.values()).encode('utf-8')
        except UnicodeEncodeError:
            continue
        history.append(row)
    return history


def _remember_connection(path, route):
    """Move this route to the front of the history and replace the cache atomically."""
    replacement = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Lock a separate file so the lock survives replacement of the JSON file.
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            history = [row for row in _read_recent_connections(path) if row != route]
            data = json.dumps([route, *history[:RECENT_CONNECTION_LIMIT - 1]])
            if len(data) > RECENT_CONNECTION_MAX_BYTES:
                return
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
                replacement = Path(stream.name)
                stream.write(data)
            replacement.replace(path)
    except OSError:
        # A read-only or unavailable cache must not prevent SSH startup.
        pass
    finally:
        if replacement is not None:
            with suppress(OSError):
                replacement.unlink(missing_ok=True)


def _status_widgets(gtk):
    """Build the connection status row using the active theme's colors."""
    status_row = gtk.Box(spacing=8, no_show_all=True)
    spinner = gtk.Spinner(valign=gtk.Align.START)
    status = gtk.Label(xalign=0)
    status_style = status.get_style_context()
    status_colors = gtk.CssProvider()
    rules = []
    for state, fallback in (('success', '#218739'), ('error', '#c01c28')):
        found, color = status_style.lookup_color(state + '_color')
        rules.append('label.%s { color: %s; }' % (state, color.to_string() if found else fallback))
    status_colors.load_from_data('\n'.join(rules).encode('ascii'))
    status_style.add_provider(status_colors, gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
    status_row.pack_start(spinner, False, False, 0)
    status_row.pack_start(status, True, True, 0)
    status.show()
    return status_row, status, spinner


def _log_widgets(gtk, intro):
    """Build the expandable log using the surrounding label's text color."""
    log_toggle = gtk.Expander(label='See Log', resize_toplevel=True, no_show_all=True)
    log_view = gtk.TextView(
        editable=False,
        cursor_visible=False,
        monospace=True,
        wrap_mode=gtk.WrapMode.WORD_CHAR,
        left_margin=8,
        right_margin=8,
        top_margin=6,
        bottom_margin=6,
    )
    log_font = gtk.CssProvider()
    log_foreground = intro.get_style_context().get_color(gtk.StateFlags.NORMAL).to_string()
    css = (
        'textview { font-size: 0.88em; font-weight: normal; }'
        f'textview, textview text {{ color: {log_foreground}; }}'
    )
    log_font.load_from_data(css.encode('ascii'))
    log_view.get_style_context().add_provider(log_font, gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
    log_box = gtk.ScrolledWindow(
        min_content_height=150,
        shadow_type=gtk.ShadowType.IN,
        hscrollbar_policy=gtk.PolicyType.NEVER,
    )
    log_box.add(log_view)
    log_toggle.add(log_box)
    log_box.show_all()

    def update_label(expander, _property):
        expander.set_label('Hide Log' if expander.get_expanded() else 'See Log')

    log_toggle.connect('notify::expanded', update_label)
    return log_toggle, log_view.get_buffer()


def _recent_menu(gtk, history, select_route):
    """Restore a complete route when the user selects a recent connection."""
    from gi.repository import Pango

    menu = gtk.Menu()
    for route in history:
        host = ' → '.join(filter(None, (route['remote_login'], route['remote_server_host'])))
        parts = (
            host,
            SCHEDULERS[route['scheduler']],
            route['flux_allocation'],
            route['remote_prefix'] or 'Install prefix needed',
        )
        label = ' · '.join(filter(None, parts))
        item = gtk.MenuItem(label=label)
        item.get_child().set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        item.get_child().set_max_width_chars(72)
        item.set_tooltip_text(label)
        item.connect('activate', lambda widget, saved: select_route(saved), route)
        menu.append(item)
    menu.show_all()
    return gtk.MenuButton(label='Recent Connections ▾', popup=menu)


class _ConnectionLog:
    """Collect worker diagnostics and render them on the GTK thread."""

    def __init__(self, buffer):
        self.buffer = buffer
        self.messages = deque(maxlen=32)
        self.lock = Lock()
        self.failure = ''
        self.displayed = None

    def append(self, message):
        """Record one bounded diagnostic from the SSH worker."""
        with self.lock:
            self.messages.append(message.replace('\x00', '�')[:4000])

    def refresh(self):
        """Refresh the GTK text buffer when the worker logs new output."""
        with self.lock:
            messages = tuple(self.messages)
        output = '\n\n'.join(messages)
        if self.failure:
            output = self.failure + '\n\n' + output
        if output != self.displayed:
            self.buffer.set_text(output)
            self.displayed = output
        return True


def _parse_ssh_options(text):
    """Split the entry into OpenSSH arguments using shell quoting rules."""
    try:
        return shlex.split(text)
    except ValueError as exc:
        raise ValueError('Invalid SSH options: %s' % exc) from exc


class _ConnectionDialog:
    """Manage form input, feedback, and SSH session handoff."""

    def __init__(self, args):
        from gi.repository import GLib
        from STATview import gtk

        self.cache_path = Path(GLib.get_user_cache_dir()) / 'stat-gui' / 'connections.json'
        self.dialog = gtk.Dialog(title='Remote Connect', modal=True)
        self.dialog.set_border_width(18)
        self.dialog.set_default_size(760, -1)

        self.test = self.dialog.add_button('_Test Connection', gtk.ResponseType.HELP)
        viewer = self.dialog.add_button('Use _Viewer', gtk.ResponseType.NO)
        self.connect = self.dialog.add_button('_Connect', gtk.ResponseType.OK)
        self.connect.get_style_context().add_class('suggested-action')
        self.dialog.set_default_response(gtk.ResponseType.OK)

        content = self.dialog.get_content_area()
        content.set_spacing(16)
        top = gtk.Box(spacing=12)
        intro = gtk.Label(label='Connect to a cluster over SSH.', xalign=0, hexpand=True)
        top.pack_start(intro, True, True, 0)
        content.pack_start(top, False, False, 0)

        fields, advanced = self._build_fields(gtk, args)
        content.pack_start(fields, False, False, 0)
        content.pack_start(advanced, False, False, 0)
        self.status_row, self.status, self.spinner = _status_widgets(gtk)
        content.pack_start(self.status_row, False, False, 0)
        self.log_toggle, self.log_text = _log_widgets(gtk, intro)
        content.pack_start(self.log_toggle, True, True, 0)
        self.controls = (top, fields, advanced, self.connect, self.test, viewer)

        self._initialize_form(gtk, top, args)

    def _initialize_form(self, gtk, header, args):
        """Restore the initial route, then enable edit handling and set focus."""
        history = _read_recent_connections(self.cache_path)
        if history:
            recent = _recent_menu(gtk, history, self._fill_fields)
            header.pack_end(recent, False, False, 0)

        initial = {field: getattr(args, field) or '' for field in CONNECTION_FIELDS}
        # If any route field came from the CLI, keep the remaining fields explicit.
        if history and not any(initial.values()):
            initial = history[0]
        self._fill_fields(initial)

        for widget in (*self.entries.values(), self.ssh_options, self.scheduler):
            widget.connect('changed', self._route_changed)

        self.dialog.show_all()
        self._route_changed()
        login = self.entries['remote_login']
        prefix = self.entries['remote_prefix']
        if login.get_text().strip() and not prefix.get_text().strip():
            prefix.grab_focus()
        else:
            login.grab_focus()

    def _build_fields(self, gtk, args):
        """Create the required and advanced inputs with a shared label width."""
        fields = gtk.Grid(column_spacing=16, row_spacing=10)
        advanced = gtk.Expander(label='Advanced connection options', resize_toplevel=True)
        details = gtk.Grid(column_spacing=16, row_spacing=10, margin_top=10)
        advanced.add(details)
        labels = gtk.SizeGroup(mode=gtk.SizeGroupMode.HORIZONTAL)

        def add_field(grid, row, name, widget):
            label = gtk.Label(label=name, xalign=0, use_underline=True)
            label.set_mnemonic_widget(widget)
            labels.add_widget(label)
            grid.attach(label, 0, row, 1, 1)
            grid.attach(widget, 1, row, 1, 1)

        def add_entry(grid, row, name, placeholder):
            entry = gtk.Entry(placeholder_text=placeholder, activates_default=True, hexpand=True)

            def update_placeholder(widget, _property):
                widget.set_placeholder_text('' if widget.is_focus() else placeholder)

            entry.connect('notify::is-focus', update_placeholder)
            add_field(grid, row, name, entry)
            return entry

        self.entries = {}
        self.entries['remote_login'] = add_entry(fields, 0, '_SSH login', 'user@login-host or SSH alias')
        prefix = add_entry(fields, 1, 'STAT _install prefix', '/path/to/stat/install')
        self.entries['remote_prefix'] = prefix
        prefix.connect('changed', lambda entry: entry.set_tooltip_text(entry.get_text() or None))
        hint = gtk.Label(label='SSH login and the STAT install prefix on the server are required.', xalign=0)
        hint.get_style_context().add_class('dim-label')
        fields.attach(hint, 1, 2, 1, 1)

        self.scheduler = gtk.ComboBoxText(hexpand=True)
        for key, name in SCHEDULERS.items():
            self.scheduler.append(key, name)
        add_field(details, 0, 'S_cheduler', self.scheduler)
        self.entries['remote_server_host'] = add_entry(details, 1, 'STAT Server _Host', 'compute-node01')
        self.ssh_options = add_entry(details, 2, 'SSH _options', '-p 2222 -J user@jump-host')
        self.ssh_options.set_text(shlex.join(args.ssh_option or []))
        self.entries['flux_allocation'] = add_entry(details, 3, '_Flux allocation', 'ƒESxaZPeGP')
        return fields, advanced

    def _fill_fields(self, route):
        """Apply startup arguments or a saved route to the form."""
        for field, entry in self.entries.items():
            entry.set_text(route[field])
        self.scheduler.set_active_id(route['scheduler'] or 'auto')

    def _route_changed(self, _widget=None):
        """Enable connection actions and clear feedback about an old route."""
        ready = all(self.entries[field].get_text().strip() for field in ('remote_login', 'remote_prefix'))
        self.connect.set_sensitive(ready)
        self.test.set_sensitive(ready)
        self.status_row.hide()
        self.log_toggle.set_expanded(False)
        self.log_toggle.hide()

    def run(self, args):
        """Handle responses until the user connects or leaves the dialog."""
        from STATview import gtk

        while True:
            response = self.dialog.run()
            if response not in (gtk.ResponseType.OK, gtk.ResponseType.HELP):
                return response, None

            if self.connect.get_sensitive():
                session = self._attempt(args, testing=response == gtk.ResponseType.HELP)
                if session is not None:
                    return response, session

    def _show_status(self, message, state=None):
        """Show the current result using the theme's success or error color."""
        style = self.status.get_style_context()
        style.remove_class('error')
        style.remove_class('success')
        if state is not None:
            style.add_class(state)
        self.status.set_text(message)
        self.status_row.show()

    def _set_busy(self, busy):
        """Prevent edits or another response while GTK processes SSH events."""
        self.dialog.set_deletable(not busy)
        for widget in self.controls:
            widget.set_sensitive(not busy)

        self.spinner.props.active = busy
        self.spinner.set_visible(busy)

    @contextmanager
    def _attempt_feedback(self, route):
        """Keep feedback and the log timer active for one connection attempt."""
        from gi.repository import GLib

        log = _ConnectionLog(self.log_text)
        target = route['remote_login']
        if route['remote_server_host']:
            target += ' via a second hop to ' + route['remote_server_host']
        log.append('Checking SSH login ' + target)
        self.log_toggle.show()
        log.refresh()
        self._show_status('Checking SSH and the STAT server…')
        self._set_busy(True)
        log_timer = GLib.timeout_add(250, log.refresh)

        try:
            yield log
        finally:
            GLib.source_remove(log_timer)
            log.refresh()
            self._set_busy(False)

    def _attempt(self, args, testing):
        """Test the route or commit it after opening a session for the job picker."""
        route = {field: entry.get_text().strip() for field, entry in self.entries.items()}
        route['scheduler'] = self.scheduler.get_active_id()
        candidate = argparse.Namespace(**vars(args))
        for field, value in route.items():
            setattr(candidate, field, value or None)

        with self._attempt_feedback(route) as log:
            try:
                candidate.ssh_option = _parse_ssh_options(self.ssh_options.get_text())
                if testing:
                    health = _run_with_gtk(_test_remote_connection, candidate, log.append)
                    version = health.get('stat_version', '')
                    host = health.get('hostname', route['remote_login'])
                    self._show_status('Connected to STAT %s on %s.' % (version, host), 'success')
                    return None

                session = _run_with_gtk(_open_remote_session, candidate, log.append)
            except Exception as exc:
                self._show_status('Connection failed', 'error')
                details = str(exc).strip() or type(exc).__name__
                log.failure = details.replace('\x00', '�')[:4000]
                return None

            # The job picker outlives this dialog and its diagnostic buffer.
            session.client.diagnostic = None
            _remember_connection(self.cache_path, route)
            vars(args).update(vars(candidate))
            return session


def prompt_for_connection(args):
    """Return the GTK response and transfer ownership of a connected session.

    Only Connect returns a session and updates the caller's arguments.
    """
    form = _ConnectionDialog(args)
    try:
        return form.run(args)
    finally:
        form.dialog.destroy()


def _test_remote_connection(args, diagnostic):
    """Read server health and release the temporary test session."""
    with closing(_open_remote_session(args, diagnostic)) as session:
        health = session.health
    diagnostic('Closed the test SSH connection')
    return health
