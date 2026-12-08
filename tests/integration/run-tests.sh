#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Run selected integration scenarios, report every result, and fail if any scenario fails.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export STAT_TEST_ROOT="$root"
config="$root/config-container.sh"
mode=stat
rank_container=plain
dry_run=0
selected=()

# Test selection is independent of sampling mode and whether ranks run inside Enroot.
while [ "$#" -gt 0 ]; do
  case "$1" in
    --config) config="${2:?--config needs a file}"; shift ;;
    --plain) mode=plain ;;
    --stat) mode=stat ;;
    --remote) mode=remote ;;
    --enroot) rank_container=enroot ;;
    --dry-run) dry_run=1 ;;
    -h|--help)
      echo "Usage: $0 [--config FILE] [--plain|--stat|--remote] [--enroot] [--dry-run] [TEST[:VARIANT] ...]"
      exit 0 ;;
    --*) echo "Unknown option: $1" >&2; exit 2 ;;
    *) selected+=("$1") ;;
  esac
  shift
done

if [ "$mode" = remote ] && [ -z "${STAT_TEST_REMOTE_LOGIN:-}" ]; then
  echo "--remote requires STAT_TEST_REMOTE_LOGIN (server must share this launcher's host/PID namespace)" >&2
  exit 2
fi

# The profile supplies launcher commands, dependency paths and resource counts.
config=$(realpath "$config")
source "$config"

case "$EXECUTION" in
  container|local|slurm|flux) ;;
  *) echo "Unknown EXECUTION: $EXECUTION" >&2; exit 2 ;;
esac

if [ "$rank_container" = enroot ] && [ "$EXECUTION" != container ]; then
  echo "--enroot requires the container profile" >&2
  exit 2
fi

[ "${#selected[@]}" -gt 0 ] || selected=(01 02 03)

# Resolve the complete matrix before starting workloads or creating results.
cases=()
for selection in "${selected[@]}"; do
  id="${selection%%:*}"
  if [ "$mode" = remote ] && [[ ! "$selection" =~ ^(0[12367](:.*)?|04:serial|05:attach|1[35](:default)?)$ ]]; then
    echo "--remote supports 01–03, 04:serial, 05:attach, 06–07, 13 and 15 (got $selection)" >&2
    exit 2
  fi

  case "$id" in
    01) test_dir="$root/01-mpi-ring" ;;
    02) test_dir="$root/02-mpi-recursion" ;;
    03) test_dir="$root/03-mpi-openmp" ;;
    04) test_dir="$root/04-python-cli-modes" ;;
    05) test_dir="$root/05-mpi4py" ;;
    06) test_dir="$root/06-python-multiprocessing" ;;
    07) test_dir="$root/07-pytorch-native-compute" ;;
    08) test_dir="$root/08-torchrun-standalone" ;;
    09) test_dir="$root/09-torchrun-pytorch" ;;
    10) test_dir="$root/10-pytorch-multiprocessing" ;;
    11) test_dir="$root/11-pytorch-nested-launch" ;;
    13) test_dir="$root/13-ray-tasks" ;;
    14) test_dir="$root/14-ray-actor-roles" ;;
    15) test_dir="$root/15-ray-detached-actors" ;;
    16) test_dir="$root/16-ray-task-helpers" ;;
    17) test_dir="$root/17-mpi-child-processes" ;;
    *) echo "Unknown test: $id" >&2; exit 2 ;;
  esac

  if [ "$EXECUTION" = flux ] && [ "$id" -gt 3 ]; then
    echo "The Flux profile supports native tests 01–03 (got $selection)" >&2
    exit 2
  fi

  case "$id" in
    13|14) printf -v "TEST_RANKS_$id" '%d' "$NODES" ;;
    15|16)
      if (( NODES != 1 )); then
        echo "Test $id requires one node" >&2
        exit 2
      fi
      ;;
  esac

  if [[ "$EXECUTION" = slurm || "$EXECUTION" = flux ]]; then
    setting="TEST_RANKS_$id"
    if [ "${!setting}" -lt "$NODES" ]; then
      echo "Test $id needs at least $NODES ranks for $NODES nodes" >&2
      exit 2
    fi
  fi

  OPTIONAL_VARIANTS=()
  source "$test_dir/run.sh"
  variants=("${VARIANTS[@]}")

  if [[ "$selection" == *:* ]]; then
    variant="${selection#*:}"
    if [[ " ${VARIANTS[*]} ${OPTIONAL_VARIANTS[*]} " != *" $variant "* || -z "$variant" ]]; then
      echo "Unknown variant: $selection" >&2
      exit 2
    fi
    variants=("$variant")
  fi

  for variant in "${variants[@]}"; do
    cases+=("$test_dir:$variant")
  done
done

printf 'Execution: %s | mode: %s | rank container: %s\n' "$EXECUTION" "$mode" "$rank_container"
echo "Selected scenarios:"
for entry in "${cases[@]}"; do
  printf '  %s\n' "${entry#"$root/"}"
done

if [ "$dry_run" = 1 ]; then
  exit 0
fi

mkdir -p "$RESULTS_ROOT"

if [ "$EXECUTION" = slurm ] && [ -z "${SLURM_JOB_ID:-}" ]; then
  echo "Slurm log: $RESULTS_ROOT/slurm-<job-id>.log"

  # Request enough tasks for the largest selected scenario, then rerun inside that allocation.
  allocation_ranks=0
  for entry in "${cases[@]}"; do
    id="${entry%:*}"
    id="${id##*/}"
    setting="TEST_RANKS_${id%%-*}"
    [ "${!setting}" -le "$allocation_ranks" ] || allocation_ranks="${!setting}"
  done

  exec sbatch \
    --wait \
    --parsable \
    --nodes="$NODES" \
    --time="$JOB_TIME" \
    --ntasks="$allocation_ranks" \
    --cpus-per-task="$OMP_NUM_THREADS" \
    "${SBATCH_OPTIONS[@]}" \
    --output="$RESULTS_ROOT/slurm-%j.log" \
    "$root/lib/run-slurm.sh" \
    "$root/run-tests.sh" \
    --config "$config" \
    "--$mode" \
    "${selected[@]}"
fi

results=$(mktemp -d "$RESULTS_ROOT/$rank_container-$mode.XXXXXX")
cp "$config" "$results/config.sh"
# Keep a compact per-scenario result file for reviewing failures without searching individual logs.
printf 'scenario\texit_status\n' > "$results/summary.tsv"
echo "Results: $results"

# Extract once per matrix. The named container belongs only to this invocation.
export STAT_TEST_ENROOT_NAME="stat-test-$(basename "$results")"
if [ "$rank_container" = enroot ]; then
  enroot create -n "$STAT_TEST_ENROOT_NAME" "$ENROOT_IMAGE"
  trap 'enroot remove -f "$STAT_TEST_ENROOT_NAME"' EXIT
fi

# Run every selected scenario; any failure makes the final matrix result fail.
failed=0
for entry in "${cases[@]}"; do
  test_dir="${entry%:*}"
  variant="${entry##*:}"
  scenario="${test_dir##*/}-$variant"
  run_dir="$results/$scenario"

  mkdir "$run_dir"
  cp "$test_dir/README.md" "$run_dir/README.md"
  cp "$test_dir/run.sh" "$run_dir/run.sh"

  status=0
  timeout --kill-after=10s "$CASE_TIMEOUT" bash "$root/lib/run-case.sh" \
    "$results/config.sh" "$test_dir" "$variant" "$run_dir" "$mode" "$rank_container" \
    > "$run_dir/runner.log" 2>&1 || status=$?

  cat "$run_dir/runner.log"
  printf '%s\t%s\n' "$scenario" "$status" >> "$results/summary.tsv"
  [ "$status" = 0 ] || failed=1
done

cat "$results/summary.tsv"
exit "$failed"
