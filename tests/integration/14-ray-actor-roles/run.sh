# Workload settings for the shared integration runner.
VARIANTS=(default children threads both)
BACKEND=pystack
ONE_DRIVER_PER_NODE=1
SAMPLE_COUNT=1
CHECK_SET=default
READY_PATTERN="READY task="

build_workload() {
  READY_COUNT=$((2 * launcher_ranks * WORKERS_PER_NODE))
  START_FILE="$RUN_DIR/start"

  EXTRA_CHECK_SET="$variant-helpers"
  APPLICATION=("$PYTHON" -u "$TEST_DIR/test.py"
               --workers "$WORKERS_PER_NODE" --seconds "$DURATION" --start-file "$START_FILE")
}
