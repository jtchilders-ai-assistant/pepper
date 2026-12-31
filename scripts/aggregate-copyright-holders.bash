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
    "^src/core/"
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

# Files whose history must not be traced back beyond the commit that created
# them. We use `git log --follow` below, which does not only follow renames,
# but also copies: it turns on find_copies_harder internally, and no
# command-line option switches that off again. That is what we want for the
# many files here that were split off another one (e.g. src/settings_reader.cpp
# out of src/settings.cpp), because the authors of the extracted code are
# copyright holders of both files. It is not what we want for files that were
# started off a copy but have since been rewritten, where it would credit
# authors who never touched a line of the file in question. Those are listed
# here, and are (like the ignore list above) matched as regular expressions.
history_starts_at_creation=(
    # copied from src/t_channel_kernel.h and then rewritten
    "^src/eemumu_channel_kernel\.h$"
)

history_starts_at_creation_pattern=$(IFS='|'; echo "${history_starts_at_creation[*]}")

# Print "name,email,year" for each commit that touched the file given as $1.
authors_of() {
    local stop_at_copy=0
    if [[ $1 =~ $history_starts_at_creation_pattern ]] ; then
        stop_at_copy=1
    fi
    # --name-status tells us how the file entered the history, so that we can
    # cut the log off at a copy. Its lines start with a status letter followed
    # by a tab, hence the "A:" prefix marks the lines coming from --format.
    git log --follow --name-status --format="A:%aN,%aE,%ad" --date=format:%Y -- "$1" \
        | awk -v stop_at_copy="$stop_at_copy" '
            /^A:/ { print substr($0, 3); next }
            stop_at_copy && substr($0, 1, 1) == "C" { exit }
        '
}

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
        if [[ $author == "Enrico Bothmann" || $author == "Christian Gütschow" || $author == "Cedric Verstege" ]] ; then
            # only add email of authors that gave their consent to sharing their email in the code
            command+=(--copyright "$year $author <$email>")
        else
            command+=(--copyright "$year $author")
        fi
    done <<< "$(authors_of "$file" | sort | awk -F, '!seen[$1]++')"
    command+=("$file")
    "${command[@]}"
done
