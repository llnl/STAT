"""Register the packaged STAT icon with Linux desktop shells."""

from importlib.metadata import PackageNotFoundError, distribution
import os
from pathlib import Path
import re
import sys


def register_linux_dock_icon():
    """Make a pip installation discoverable without adding a menu item."""
    if not sys.platform.startswith('linux'):
        return
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        return

    try:
        from gi.repository import GLib
    except ImportError:
        return

    group = 'Desktop Entry'
    owner_key = 'X-STAT-GUI-AutoRegistered'
    launcher = Path(GLib.get_user_data_dir()) / 'applications' / 'stat-gui.desktop'
    try:
        if launcher.exists():
            existing = GLib.KeyFile()
            existing.load_from_file(str(launcher), GLib.KeyFileFlags.NONE)
            if not existing.get_boolean(group, owner_key):
                return  # Keep a launcher installed by the user or Pixi installer.
            # Refresh launchers from older releases that used another window class.
            if (os.access(existing.get_string(group, 'TryExec'), os.X_OK)
                    and Path(existing.get_string(group, 'Icon')).is_file()
                    and existing.get_string(group, 'StartupWMClass') == 'STAT'):
                return

        # RECORD identifies the actual files for both venv and user installs.
        files = distribution('stat-gui').files or ()
        paths = {file.name: file.locate().resolve()
                 for file in files if file.name in ('stat-gui', 'STATDockIcon.png')}
        executable = paths.get('stat-gui')
        icon = paths.get('STATDockIcon.png')
        if not (executable and os.access(executable, os.X_OK) and icon and icon.is_file()):
            return

        # Escape Exec quoting before KeyFile escapes the desktop file value.
        command = re.sub(r'([\\\"$\x60])', r'\\\1', str(executable).replace('%', '%%'))
        entry = GLib.KeyFile()
        entry.set_string(group, 'Type', 'Application')
        entry.set_string(group, 'Name', 'STAT')
        entry.set_string(group, 'Exec', f'"{command}"')
        entry.set_string(group, 'TryExec', str(executable))
        entry.set_string(group, 'Icon', str(icon))
        entry.set_string(group, 'StartupWMClass', 'STAT')
        entry.set_boolean(group, 'NoDisplay', True)
        entry.set_boolean(group, owner_key, True)
        launcher.parent.mkdir(parents=True, exist_ok=True)
        entry.save_to_file(str(launcher))
    except (GLib.Error, OSError, PackageNotFoundError):
        pass  # Desktop registration is optional for GUI startup.
