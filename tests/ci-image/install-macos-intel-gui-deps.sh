#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Install Homebrew's tested Intel GUI bottles on a disposable CI runner.
set -euo pipefail

# This Homebrew/core commit has Intel bottles for PyGObject 3.56.3, GTK 3.24.52, and Graphviz 15.1.1.
snapshot=25eebbf835c90a0a0635402969d80ed42c277756
export HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_FROM_API=1 HOMEBREW_NO_COLOR=1
echo "Using Homebrew/core snapshot $snapshot"

core=$(brew --repository homebrew/core)
if [[ ! -d "$core/.git" ]]; then
  git init -q "$core"
  git -C "$core" remote add origin https://github.com/Homebrew/homebrew-core.git
fi
git -C "$core" fetch -q --depth=1 origin "$snapshot"
git -C "$core" checkout --quiet --detach FETCH_HEAD

formulas=(pygobject3 gtk+3 graphviz)
brew install --dry-run "${formulas[@]}" 2>&1 | tee "$RUNNER_TEMP/brew-plan"
if grep -qi 'would build from source' "$RUNNER_TEMP/brew-plan"; then
  echo 'Homebrew plans source builds for the Intel GUI dependencies.' >&2
  exit 1
fi

brew install "${formulas[@]}"
