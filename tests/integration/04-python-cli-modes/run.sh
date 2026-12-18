# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# One workload isolates backend selection from the CLI's launch and attachment paths.
VARIANTS=(launch serial)
OPTIONAL_VARIANTS=(ptrace)
if [ "$EXECUTION" = slurm ]; then
  OPTIONAL_VARIANTS+=(slurm-wrapper)
fi
BACKEND=pystack
WITH_LINES=0
CHECK_SET=default
READY_PATTERN=PYTHON_READY

build_workload() {
  STAT_INVOCATION="$variant"
  APPLICATION=("$PYTHON" -u "$TEST_DIR/test.py" --duration "$DURATION")
  if [ "$variant" = serial ]; then
    APPLICATION+=(--serial)
  elif [ "$variant" = ptrace ]; then
    # Require an existing, administrator-configured daemon. Never change host policy or file capabilities here.
    if [[ "$mode" != stat || "$rank_container" != plain || "$EUID" == 0 ||
          $(cat /proc/sys/kernel/yama/ptrace_scope) != 1 ]]; then
      echo "04:ptrace requires --stat, direct execution, a non-root runner and ptrace_scope=1" >&2
      return 1
    fi
    getcap "$STAT_PREFIX/bin/STATD" | grep -F 'cap_sys_ptrace=ep' || {
      echo "04:ptrace requires CAP_SYS_PTRACE on STATD" >&2
      return 1
    }
    STAT_INVOCATION=serial
    APPLICATION+=(--serial)
  elif [ "$variant" = slurm-wrapper ]; then
    STAT_INVOCATION=attach
    MPI_MODE=none
    WITH_NATIVE=1
    # Bash stays registered with Slurm while PyStack finds its Python child by SLURM_PROCID alone.
    APPLICATION=(bash -c 'unset RANK; "$@" & wait "$!"' bash "${APPLICATION[@]}")
  fi
}
