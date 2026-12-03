#!/usr/bin/env bash
#
# Check pip installation and basic GUI startup using Ubuntu's GTK packages.
set -euo pipefail

source_dir="${1:?usage: smoke-gui.sh SOURCE_DIR}"
source_dir="$(cd "$source_dir" && pwd)"
work_dir="$(mktemp -d /tmp/stat-ci-gui.XXXXXX)"
trap 'rm -rf "$work_dir"' EXIT

# Keep Pixi and native STAT out of this standalone installation.
export PATH=/usr/bin:/bin
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH CONDA_PREFIX GSETTINGS_SCHEMA_DIR GDK_PIXBUF_MODULE_FILE

# Pip needs a writable source copy because CI mounts the checkout read-only.
cp -a "$source_dir/scripts" "$work_dir/"
cp -a "$source_dir/data" "$work_dir/"
cp "$source_dir/LICENSE" "$work_dir/"

/usr/bin/python3 -m venv --system-site-packages "$work_dir/venv"

export PATH="$work_dir/venv/bin:$PATH"
python -m pip install "$work_dir/scripts/gui"

cd "$work_dir"
for command in stat-gui stat-view; do
    xvfb-run -a timeout --kill-after=5s 45 python "$source_dir/tests/ci-image/smoke-gui-dot.py" "$command"
done
