# Workload settings for the shared integration runner.
VARIANTS=(child-default child-children child-threads child-both thread-default thread-children thread-threads thread-both)
BACKEND=pystack
ONE_DRIVER_PER_NODE=1
SAMPLE_COUNT=1
CHECK_SET=default

build_workload() {
  local phase=${variant%-*}

  READY_COUNT=$WORKERS_PER_NODE
  READY_GLOB="$phase-*.ready"
  START_FILE="$RUN_DIR/$phase.start"

  EXTRA_CHECK_SET=no-helper
  case "$variant" in
    child-children|child-both) EXTRA_CHECK_SET=child-helper ;;
    thread-threads|thread-both) EXTRA_CHECK_SET=thread-helper ;;
  esac

  cp "$TEST_DIR"/{ray_compute_tasks.py,helper_work.py} "$RUN_DIR/"

  APPLICATION=("$PYTHON" -u "$RUN_DIR/ray_compute_tasks.py" --nodes 1 --phase "$phase"
               --workers "$WORKERS_PER_NODE" --seconds "$DURATION" --wait-for-capture)
}
