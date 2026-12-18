#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Configure only the disposable container's binaries. The original installation is mounted read-only.
set -euo pipefail
cp -a /install /results/stat-install
setcap cap_sys_ptrace=ep /opt/stat-deps/bin/launchmon
setcap cap_sys_ptrace=ep /results/stat-install/bin/STATD

# Keep SYS_PTRACE in the bounding set, but run STAT and the workloads as the ordinary CI user.
as_user=(setpriv --reuid=1000 --regid=1000 --clear-groups)
"${as_user[@]}" stat-cl --status | tee /tmp/status.json
jq -e '.ptrace |
    .scope == 1 and .launchmon.cap_sys_ptrace and .statd.cap_sys_ptrace and
    (.trusted_debuggers.gdb | index("/opt/stat-pixi/.pixi/envs/default/bin/gdb") != null) and
    .trusted_debuggers.pystack == ["/opt/stat-deps/bin/pystack"]' /tmp/status.json

# MPI ring with Dyninst and GDB, direct Python attach, and MPI-launched torchrun with PyStack.
exec "${as_user[@]}" bash /workspace/tests/integration/run-tests.sh 01 01:gdb 04:ptrace 09
