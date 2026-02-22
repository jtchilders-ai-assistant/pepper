<!--
This file is part of the portable parton-level event generator Pepper.
Please respect the MCnet academic usage guidelines, see GUIDELINES.

SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
SPDX-FileCopyrightText: © 2026 Max Knobbe

SPDX-License-Identifier: GPL-3.0-or-later
-->

# combine_dirs.py

## Abstract

Sometimes it can be beneficial to integrate individual process groups independently and only combine them later for the event generation. Pepper provides this script to combine individual `pepper_cache`s into one combined cache.

Each input cache may contain an arbitrary number of sub-processes. The script detects this automatically from the `helicity_mask` file. This means caches can be combined incrementally (e.g. first combine groups of directories, then combine the results) and the final output will be identical to combining all directories at once.

**Important caveat:** Currently pepper does not store information about which exact process was computed in each cache. Hence, to obtain a correct combined cache, the caches must be given to this utility in the same order as they appear in the combined process file.

## Usage

```bash
python3 combine_dirs.py dir1 dir2 [dir3 ...] -o <output_name> [-f]
```

- **dirs**: Two or more `pepper_cache` result directories to combine.
- **-o / --output**: Name for the output directory (created alongside the input dirs).
- **-f / --force**: Overwrite the output directory if it already exists.

## compare.py

A utility to compare two `pepper_cache` directories (e.g. a combined cache against a reference). It compares the `event_unweighting` and `event_generation` files, skipping MC result lines and reporting relative differences for max_weights and absolute differences for selection weights.

```bash
python3 compare.py <dir1> <dir2>
```

Differences are colour-coded: green (<5% rel / <0.01 abs), yellow (<20% rel / <0.05 abs), red (above).

## Procedure

The script combines multiple `pepper_cache` result directories into a single one in five steps:

1. **Validate**: Check that all input directories contain the required files: `t_channel/`, `helicity_mask`, `event_generation`, and `event_unweighting`. The number of sub-processes per directory is determined from the number of non-empty lines in `helicity_mask`.

2. **t_channel**: Copy all files from every input directory into the combined `t_channel/` directory. Each directory must contain exactly as many files as it has sub-processes. No two directories may contain a file with the same name.

3. **helicity_mask**: Concatenate all `helicity_mask` files line by line, in the order the directories are given on the command line.

4. **event_generation**: Compute per-process variances from the MC results and derive normalised selection weights using `pow(sqrt(variance), 2/3)`. The combined phase space efficiency is a weighted sum of the individual per-process efficiencies. The output contains the individual MC results, selection weights, and helicity weight blocks for every process.

5. **event_unweighting**: Compute selection weights as `max_weight_i / sum(max_weights)` per process. The individual MC results are combined using a weighted sum. The expected efficiency is computed as `phase_space_efficiency * unweighting_efficiency`, where `unweighting_efficiency = mean_weight / max(max_weights)`.

## File Formats

### helicity_mask

A plain text file with one line per sub-process. Each line contains space-separated `0`/`1` values indicating active helicity configurations.

### t_channel

A directory containing one `.vegas` file per sub-process, holding the Vegas grid for t-channel integration.

### event_generation

```
<phase_space_efficiency>
<mc_results_proc1>         (5 values: sum, sum_of_squares, n_trials, n_passed_after_cuts, n_passed)
<abs_mc_results_proc1>     (5 values, same structure)
...                        (repeated for each sub-process)
<selection_weight_proc1>
...
<n_active_helicities_proc1>
<helicity_weight_1>
...
<n_active_helicities_proc2>
...
```

The MC results entries are: sum of weights, sum of squared weights, number of trials, number of events passing cuts, and number of passed events.

### event_unweighting

```
<expected_efficiency>
<mc_results_proc1>         (5 values, same structure as event_generation)
...
<max_weight_proc1>
...
<selection_weight_proc1>
...
```

The expected efficiency is the product of the phase space efficiency and the unweighting efficiency.
