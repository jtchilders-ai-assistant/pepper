#!/usr/bin/env python3

# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2026 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2026 Max Knobbe
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Combine multiple pepper_cache result directories into a new one."""

import argparse
import math
import shutil
import sys
from pathlib import Path

# ANSI colour codes
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RED = "\033[91m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

N_STEPS = 5
_step_counter = 0

def step(name, detail=""):
    global _step_counter
    _step_counter += 1
    num = f"{BOLD}{CYAN}[{_step_counter}/{N_STEPS}]{RESET}"
    label = f"{BOLD}{GREEN}{name}{RESET}"
    if detail:
        print(f"  {num} {label} {detail}")
    else:
        print(f"  {num} {label}")

def step_info(msg):
    print(f"         {DIM}{msg}{RESET}")

def step_warn(msg):
    print(f"         {YELLOW}{msg}{RESET}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combine multiple pepper_cache result directories into a new one."
    )
    parser.add_argument("dirs", type=Path, nargs="+", help="Input directories")
    parser.add_argument("--output", "-o", type=str, required=True, help="Name for the output directory")
    parser.add_argument("--force", "-f", action="store_true", help="Overwrite output directory if it exists")
    return parser.parse_args()


def validate_inputs(dirs: list[Path], output_dir: Path, force: bool):
    for d in dirs:
        if not d.is_dir():
            sys.exit(f"{RED}Error:{RESET} {d} is not a directory")
    if output_dir.exists():
        if force:
            shutil.rmtree(output_dir)
        else:
            sys.exit(f"{RED}Error:{RESET} {output_dir} already exists. Use {YELLOW}--force/-f{RESET} to overwrite.")


def create_output_dir(output_dir: Path):
    output_dir.mkdir(parents=True)


EXPECTED_FILES = ["t_channel", "helicity_mask", "event_generation", "event_unweighting"]


def validate_contents(dirs: list[Path]):
    """Check that all dirs contain the expected files."""
    errors = []
    for d in dirs:
        for name in EXPECTED_FILES:
            path = d / name
            if name == "t_channel":
                if not path.is_dir():
                    errors.append(f"  {d.name}: missing directory '{name}'")
            else:
                if not path.is_file():
                    errors.append(f"  {d.name}: missing file '{name}'")
    if errors:
        sys.exit(f"{RED}Error: inconsistent directories:{RESET}\n" + "\n".join(errors))

    # Count processes per dir from helicity_mask line count
    n_procs = []
    for d in dirs:
        with open(d / "helicity_mask") as f:
            n_procs.append(sum(1 for line in f if line.strip()))

    step("validate", f"all {len(dirs)} dirs contain {', '.join(EXPECTED_FILES)}")
    for d, n in zip(dirs, n_procs):
        step_info(f"{d.name}: {n} process{'es' if n != 1 else ''}")

    return n_procs


def combine_t_channel(dirs: list[Path], n_procs: list[int], output_dir: Path):
    """Copy t_channel files from all dirs. Expect n_procs files per dir."""
    t_out = output_dir / "t_channel"
    t_out.mkdir()

    seen = {}
    for d, n in zip(dirs, n_procs):
        files = sorted(f for f in (d / "t_channel").iterdir() if f.is_file())
        if len(files) != n:
            sys.exit(f"{RED}Error:{RESET} {d.name}/t_channel has {len(files)} files, expected {n}")
        for f in files:
            if f.name in seen:
                sys.exit(f"{RED}Error:{RESET} duplicate t_channel file '{f.name}' in {d} and {seen[f.name]}")
            seen[f.name] = d
            shutil.copy2(f, t_out / f.name)

    step("t_channel", f"copied {len(seen)} files")


def combine_helicity_mask(dirs: list[Path], n_procs: list[int], output_dir: Path):
    """Concatenate helicity_mask files line by line, in input order."""
    hm_out = output_dir / "helicity_mask"

    with open(hm_out, "w") as out:
        for d, n in zip(dirs, n_procs):
            with open(d / "helicity_mask") as f:
                lines = [l for l in f if l.strip()]
            if len(lines) != n:
                sys.exit(f"{RED}Error:{RESET} {d.name}/helicity_mask has {len(lines)} non-empty lines, expected {n}")
            for line in lines:
                out.write(line if line.endswith("\n") else line + "\n")

    n_lines = sum(1 for line in open(hm_out) if line.strip())
    step("helicity_mask", f"wrote {n_lines} lines")


def combine_event_generation(dirs: list[Path], n_procs: list[int], output_dir: Path):
    """Combine event_generation files with multiple processes per dir."""

    # Parse each directory's event_generation file
    parsed = []  # list of dicts, one per directory
    for d, n in zip(dirs, n_procs):
        eg = d / "event_generation"

        with open(eg) as f:
            lines = [l.strip() for l in f if l.strip()]

        idx = 0
        phase_space_efficiency = float(lines[idx]); idx += 1

        mc_results = []
        abs_mc_results = []
        for _ in range(n):
            mc_results.append([float(v) for v in lines[idx].split()]); idx += 1
            abs_mc_results.append([float(v) for v in lines[idx].split()]); idx += 1

        selection_weights = []
        for _ in range(n):
            selection_weights.append(float(lines[idx])); idx += 1

        helicity_blocks = []
        for _ in range(n):
            n_active = int(lines[idx]); idx += 1
            weights = lines[idx:idx + n_active]; idx += n_active
            helicity_blocks.append({"n_active": n_active, "weights": weights})

        if idx != len(lines):
            sys.exit(f"{RED}Error:{RESET} {eg} has {len(lines)} lines, expected {idx}")

        parsed.append({
            "phase_space_efficiency": phase_space_efficiency,
            "mc_results": mc_results,
            "abs_mc_results": abs_mc_results,
            "selection_weights": selection_weights,
            "helicity_blocks": helicity_blocks,
        })

    def fmt(v):
        return f"{v:.12g}"

    # Collect all processes across all directories
    all_mc_results = []
    all_abs_mc_results = []
    all_helicity_blocks = []
    for p in parsed:
        all_mc_results.extend(p["mc_results"])
        all_abs_mc_results.extend(p["abs_mc_results"])
        all_helicity_blocks.extend(p["helicity_blocks"])

    total_procs = sum(n_procs)

    # Compute per-process variance and selection weights
    variances = []
    for mc in all_mc_results:
        n = mc[2]
        variances.append(math.sqrt(mc[1] / n - (mc[0] / n) ** 2) / n)

    raw_weights = [pow(math.sqrt(v), 2.0 / 3.0) for v in variances]
    sum_weights = sum(raw_weights)
    sel_weights = [w / sum_weights for w in raw_weights]

    # Weighted phase_space_efficiency from per-process mc_results
    individual_pse = [mc[3] / mc[2] for mc in all_mc_results]
    combined_pse = sum(sw * pse for sw, pse in zip(sel_weights, individual_pse))

    eg_out = output_dir / "event_generation"
    with open(eg_out, "w") as out:
        out.write(f"{fmt(combined_pse)}\n")
        for mc, absmc in zip(all_mc_results, all_abs_mc_results):
            out.write(" ".join(fmt(v) for v in mc) + "\n")
            out.write(" ".join(fmt(v) for v in absmc) + "\n")
        for sw in sel_weights:
            out.write(f"{fmt(sw)}\n")
        for hb in all_helicity_blocks:
            out.write(f"{hb['n_active']}\n")
            for hw in hb["weights"]:
                out.write(f"{hw}\n")

    step("event_generation", f"{total_procs} processes from {len(dirs)} dirs")



def combine_event_unweighting(dirs: list[Path], n_procs: list[int], output_dir: Path):
    """Combine event_unweighting files with multiple processes per dir."""

    # Parse each directory's event_unweighting file
    all_mc_results = []
    all_max_weights = []

    for d, n in zip(dirs, n_procs):
        eu = d / "event_unweighting"

        with open(eu) as f:
            lines = [l.strip() for l in f if l.strip()]

        idx = 0
        expected_efficiency = float(lines[idx]); idx += 1

        for _ in range(n):
            vals = lines[idx].split()
            if len(vals) != 5:
                sys.exit(f"{RED}Error:{RESET} {eu} mc_results line has {len(vals)} values, expected 5")
            all_mc_results.append([float(v) for v in vals]); idx += 1

        for _ in range(n):
            all_max_weights.append(float(lines[idx])); idx += 1

        # Skip existing selection weights
        idx += n

        if idx != len(lines):
            sys.exit(f"{RED}Error:{RESET} {eu} has {len(lines)} lines, expected {idx}")

    total_procs = sum(n_procs)

    # Selection weights: max_weight_i / sum(max_weights)
    sum_max_weights = sum(all_max_weights)
    selection_weights = [mw / sum_max_weights for mw in all_max_weights]

    # Weighted sum of mc_results entry-wise
    combined_mc_results = [
        sum(sw * v for sw, v in zip(selection_weights, col))
        for col in zip(*all_mc_results)
    ]
    mean_weight = combined_mc_results[0] / combined_mc_results[2]

    # Overall max_weight is the maximum across all processes
    overall_max_weight = max(all_max_weights)

    # Expected efficiency = phase_space_efficiency * unweighting_efficiency
    expected_unweighting_efficiency = mean_weight / overall_max_weight
    expected_phase_space_efficiency = combined_mc_results[3] / combined_mc_results[2]
    expected_efficiency = expected_phase_space_efficiency * expected_unweighting_efficiency

    # Write output
    eu_out = output_dir / "event_unweighting"
    def fmt(v):
        return f"{v:.12g}"

    with open(eu_out, "w") as out:
        out.write(f"{fmt(expected_efficiency)}\n")
        for mr in all_mc_results:
            out.write(" ".join(fmt(v) for v in mr) + "\n")
        for mw in all_max_weights:
            out.write(f"{fmt(mw)}\n")
        for sw in selection_weights:
            out.write(f"{fmt(sw)}\n")

    step("event_unweighting", f"{total_procs} processes from {len(dirs)} dirs")


def combine(dirs: list[Path], output_dir: Path):
    """Combine all input dirs into output_dir."""
    print(f"{BOLD}{CYAN}Combining {len(dirs)} directories:{RESET}")
    for d in dirs:
        print(f"  {CYAN}-{RESET} {d}")
    print(f"{BOLD}{CYAN}Output:{RESET}")
    print(f"  {CYAN}-{RESET} {output_dir}")
    print()
    n_procs = validate_contents(dirs)
    combine_t_channel(dirs, n_procs, output_dir)
    combine_helicity_mask(dirs, n_procs, output_dir)
    combine_event_generation(dirs, n_procs, output_dir)
    combine_event_unweighting(dirs, n_procs, output_dir)


def main():
    args = parse_args()

    dirs = [d.resolve() for d in args.dirs]
    output_dir = Path(args.output)

    validate_inputs(dirs, output_dir, args.force)
    create_output_dir(output_dir)
    combine(dirs, output_dir)

    print(f"\n{BOLD}{GREEN}Done.{RESET} Output written to {output_dir}")


if __name__ == "__main__":
    main()
