# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Run the same forked MPI workload with and without Dyninst child sampling.
VARIANTS=(parent-only children nested)
READY_PATTERN="MPI_CHILDREN_READY rank="
# The shared validator uses this setting for the number of children per rank.
LOADER_WORKERS=2

build_workload() {
  "$MPI_CC" "${NATIVE_FLAGS[@]}" "$TEST_DIR/mpi_children.c" -o "$RUN_DIR/mpi_children"
  APPLICATION=("$RUN_DIR/mpi_children" "$DURATION" "$LOADER_WORKERS")

  if [[ "$variant" != parent-only ]]; then
    WITH_CHILDREN=1
  fi

  if [[ "$variant" == nested ]]; then
    APPLICATION+=(nested)
  fi
}
