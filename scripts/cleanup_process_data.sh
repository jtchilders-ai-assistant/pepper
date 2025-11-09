# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

# This script goes through all files in a directory and removes unnecessary characters that come from FORM output:
#
# - " - " is replaced with "-" (redundant space around a minus sign)
# - "./" is replaced with "/" (redundant trailing decimal dot before a division sign)
# - "." at the end of a line is removed (redundant trailing decimal dot at the end of a line)
#
# Note that this script currently assumes that we use sed as installed on macOS.

# Directory to process (default to current directory)
DIR="${1:-.}"

# Check if directory exists
if [ ! -d "$DIR" ]; then
    echo "Error: Directory '$DIR' does not exist"
    exit 1
fi

# Find all files in the directory and process them
find "$DIR" -type f | while read -r file; do
    echo "Processing: $file"
    
    # macOS sed requires -i with an extension argument (use '' for no backup)
    # -e allows multiple expressions
    sed -i '' \
        -e 's| - |-|g' \
        -e 's|\./|/|g' \
        -e 's|\.$||g' \
        "$file"
done

echo "Done!"
