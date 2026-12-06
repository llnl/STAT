# Workload settings for the shared integration runner.
VARIANTS=(default)
BACKEND=pystack
ONE_DRIVER_PER_NODE=1
SAMPLE_COUNT=1
CHECK_SET=default

build_workload() {
  READY_COUNT=$WORKERS_PER_NODE
  READY_GLOB='ready-*'
  START_FILE="$RUN_DIR/start"

  APPLICATION=("$PYTHON" -u "$TEST_DIR/test.py" sample --namespace "$RUN_DIR"
               --workers "$WORKERS_PER_NODE" --seconds "$DURATION" --start-file "$START_FILE")
}
