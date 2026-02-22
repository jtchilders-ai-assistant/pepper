# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

ignore=(
    # This script needs to be updated manually,
    # because otherwise it would update itself.
    # Note that bash reads scripts lazily (in chunks)
    # rather than loading the whole file into memory upfront,
    # such that a mid-execution modification leads likely
    # to a syntax error (which has happened).
    "^scripts/aggregate-copyright-holders.bash$"
    ".*\.license$"
    "^src/bitmask/"
    "^src/boost/"
    "^src/cereal/"
    "^src/empirical/"
    "^src/tree/"
    "^LICENSES/"
    "^GUIDELINES"
    "^tests/coverage\.json"
    "^tests/system_tests/events\.hdf5"
    "^CITATION\.cff\.in"
    ".patch$"
    "^\.projections\.json"
    "^tests/unit_tests/doctest.h"
    ".bib$"
    "^CMake/Modules/FindFilesystem.cmake"
    "^docs/manual/requirements.txt"
    "^\.mailmap$"
    "^\.reuse/templates/.*\.jinja2$"
)

ignore_pattern=$(IFS='|'; echo "${ignore[*]}")

git ls-files | grep -vE "($ignore_pattern)" | while read -r file; do
    # ignore symbolic links
    if [ -L "$file" ]; then
        continue
    fi
    command=()
    command+=(reuse annotate --template default --copyright-prefix spdx-symbol --exclude-year --license GPL-3.0-or-later)
    if [[ $file == *.cff.in || $file == *.cmake.in || $file == docker/* || $file == tests/mkreport || $file == *Run.dat || $file == "tests/unit_tests/reference_setups/ddbar_uubar-ht_scale.dat" || $file == *.sh.in ]] ; then
        command+=(--style python)
    fi
    if [[ $file == *.h.in ]] ; then
        command+=(--style c)
    fi
    if [[ $file == *.patch || $file == GUIDELINES || $file == *.ronn ]] ; then
        command+=(--fallback-dot-license)
    fi
    # iterate over authors
    while IFS= read -r line; do
        # collect name, e-mail and year of the first contribution of each author
        IFS=',' read -ra components <<< "$line"
        author=${components[0]}
        email=${components[1]}
        year=${components[2]}
        if [[ $author == "Enrico Bothmann" || $author == "Christian Gütschow" ]] ; then
            # only add email of authors that gave their consent to sharing their email in the code
            command+=(--copyright "$year $author <$email>")
        else
            command+=(--copyright "$year $author")
        fi
    done <<< "$(git log --follow --format="%aN,%aE,%ad" --date=format:%Y -- "$file" | sort | awk -F, '!seen[$1]++')"
    command+=("$file")
    "${command[@]}"
done
