#!/bin/sh
# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

# Apply each given patch (with -p1) to the current directory, unless it has
# already been applied. Used as a FetchContent PATCH_COMMAND: the source
# directories under external/ are shared between build directories, so the
# patch step can run again on sources that are already patched.

set -e

for patch_file in "$@"; do
  if patch -p1 -R -s -f --dry-run < "$patch_file" > /dev/null 2>&1; then
    echo "Skipping already applied patch $(basename "$patch_file")"
  else
    # Never prompt, and fail instead of guessing if the patch does not fit.
    patch -p1 -N -f < "$patch_file"
  fi
done
