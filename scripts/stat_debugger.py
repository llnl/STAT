# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Start GDB or PyStack from STATD.

Most launches use subprocess.Popen directly. Under restricted ptrace policies,
a non-root STATD can start with CAP_SYS_PTRACE so it can inspect the application.
For those launches, STAT checks the debugger against the build-time list, then
passes the tracing capability to the debugger as it starts.
"""

import os
import subprocess
import sys
from contextlib import contextmanager


# linux/capability.h defines the capability layout and the bit number for ptrace.
_LINUX_CAPABILITY_VERSION_3 = 0x20080522
_LINUX_CAPABILITY_U32S_3 = 2
_CAP_SYS_PTRACE = 19
_PTRACE_MASK = 1 << _CAP_SYS_PTRACE

# linux/prctl.h defines the operations on the calling thread's ambient set.
_PR_CAP_AMBIENT = 47
_PR_CAP_AMBIENT_IS_SET = 1
_PR_CAP_AMBIENT_RAISE = 2
_PR_CAP_AMBIENT_LOWER = 3


def _nonroot_statd_has_ptrace_capability():
    """Detect whether this process should use STATD's file capability launch path.

    Check that this is the non-root Linux STATD executable, that it has file
    capability metadata, and that CAP_SYS_PTRACE is effective when this module
    loads. The launch code also checks the calling thread before passing it on.
    """
    if sys.platform != 'linux' or os.geteuid() == 0:
        return False

    try:
        if os.path.basename(os.readlink('/proc/self/exe')) != 'STATD':
            return False

        # File metadata describes the executable. CapEff reports the capabilities
        # the kernel actually made available to the process.
        os.getxattr('/proc/self/exe', 'security.capability')
        with open('/proc/self/status') as status:
            for line in status:
                if line.startswith('CapEff:'):
                    return bool(int(line.split()[1], 16) & _PTRACE_MASK)
        return False
    except OSError:
        return False


_USE_STATD_PTRACE_CAPABILITY = _nonroot_statd_has_ptrace_capability()


def debugger_path(backend, requested):
    """Return the debugger path, checking the build-time list for capability launches.

    Drivers can call this before running version probes. start_debugger checks
    the path again when a launch will pass CAP_SYS_PTRACE to the child.
    """
    if not _USE_STATD_PTRACE_CAPABILITY:
        return requested

    from stat_build_info import TRUSTED_DEBUGGERS

    if os.path.isabs(requested):
        for path in TRUSTED_DEBUGGERS.get(backend, ()):
            if requested.lstrip('/') == path.lstrip('/'):
                return path

    raise PermissionError(
        "STATD with CAP_SYS_PTRACE cannot use %r for %s. "
        "Choose an absolute path listed under ptrace.trusted_debuggers in stat-cl --status."
        % (requested, backend)
    )


def start_debugger(backend, argv, **options):
    """Start the debugger, passing on STATD's tracing capability when available.

    In capability mode, check the path and set up a restricted environment
    before starting the child. Forward the capability only during that spawn.
    """
    if not _USE_STATD_PTRACE_CAPABILITY:
        return subprocess.Popen(argv, **options)

    libc, header, caps = _thread_capabilities()
    if not caps[0].effective & _PTRACE_MASK:
        return subprocess.Popen(argv, **options)

    from stat_build_info import DEBUGGER_PYTHONPATH

    # Execute the installation's path even when the request used a different leading slash count.
    argv = [debugger_path(backend, argv[0]), *argv[1:]]

    # Do not load user startup files, debugger auto-load scripts or caller-supplied module paths.
    env = dict(PATH='/usr/bin:/bin', HOME='/', PYTHONNOUSERSITE='1', PYTHONSAFEPATH='1')
    if backend == 'gdb':
        argv[1:1] = ['-nx', '-iex', 'set auto-load off']
    elif DEBUGGER_PYTHONPATH:
        env['PYTHONPATH'] = DEBUGGER_PYTHONPATH

    # A preexec_fn in the child can deadlock on a lock held by another PyStack
    # worker at fork. Change only the spawning thread's capabilities around Popen.
    with _forward_ptrace_during_spawn(libc, header, caps):
        return subprocess.Popen(argv, cwd='/', env=env, **options)

def _thread_capabilities():
    """Read the calling thread's two-word Linux capability sets."""
    import ctypes as c

    class Header(c.Structure):
        _fields_ = [('version', c.c_uint32), ('pid', c.c_int)]

    # Each capability set spans two 32-bit words. Linux groups the three low
    # words in the first record and the three high words in the second.
    class CapabilityWord(c.Structure):
        _fields_ = [
            ('effective', c.c_uint32),
            ('permitted', c.c_uint32),
            ('inheritable', c.c_uint32),
        ]

    libc = c.CDLL(None, use_errno=True)
    libc.capget.argtypes = libc.capset.argtypes = (c.POINTER(Header), c.POINTER(CapabilityWord))
    libc.capget.restype = libc.capset.restype = c.c_int

    # Only the first argument to prctl is fixed. _ambient_ptrace supplies the rest.
    libc.prctl.argtypes = (c.c_int,)
    libc.prctl.restype = c.c_int

    # PID 0 selects the calling thread, which may be one of several PyStack workers.
    header = c.pointer(Header(_LINUX_CAPABILITY_VERSION_3, 0))
    caps = (CapabilityWord * _LINUX_CAPABILITY_U32S_3)()
    _check_linux_call(libc.capget(header, caps))
    return libc, header, caps


def _check_linux_call(result):
    if result < 0:
        from ctypes import get_errno

        error = get_errno()
        raise OSError(error, os.strerror(error))
    return result


def _ambient_ptrace(libc, operation):
    from ctypes import c_ulong

    # The variadic arguments must have native unsigned long width, including the zeros.
    return _check_linux_call(
        libc.prctl(
            _PR_CAP_AMBIENT,
            c_ulong(operation),
            c_ulong(_CAP_SYS_PTRACE),
            c_ulong(0),
            c_ulong(0),
        )
    )


@contextmanager
def _forward_ptrace_during_spawn(libc, header, caps):
    """Keep CAP_SYS_PTRACE across exec by adding it to the thread's ambient set.

    Restore the calling thread's original capability sets after the launch,
    including when spawning the debugger fails.
    """
    # Linux preserves ambient capabilities when exec starts an unprivileged debugger.
    # Remember which bits were already set so we undo only our own changes.
    was_ambient = _ambient_ptrace(libc, _PR_CAP_AMBIENT_IS_SET)
    ptrace_word = caps[0]  # CAP_SYS_PTRACE is in the low 32-bit word.
    saved_inheritable = ptrace_word.inheritable

    # A capability must be both permitted and inheritable before it can become ambient.
    add_inheritable = not saved_inheritable & _PTRACE_MASK
    if add_inheritable:
        ptrace_word.inheritable |= _PTRACE_MASK
        _check_linux_call(libc.capset(header, caps))

    try:
        if not was_ambient:
            _ambient_ptrace(libc, _PR_CAP_AMBIENT_RAISE)

        try:
            yield
        finally:
            if not was_ambient:
                _ambient_ptrace(libc, _PR_CAP_AMBIENT_LOWER)
    finally:
        # Restore the inheritable set even if raising or lowering the ambient bit failed.
        if add_inheritable:
            ptrace_word.inheritable = saved_inheritable
            _check_linux_call(libc.capset(header, caps))
