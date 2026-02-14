#!/usr/bin/env python3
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
    step("validate", f"all {len(dirs)} dirs contain {', '.join(EXPECTED_FILES)}")


def combine_t_channel(dirs: list[Path], output_dir: Path):
    """Copy t_channel files from all dirs. Error on duplicate filenames."""
    t_out = output_dir / "t_channel"
    t_out.mkdir()

    seen = {}
    for d in dirs:
        for f in (d / "t_channel").iterdir():
            if not f.is_file():
                continue
            if f.name in seen:
                sys.exit(f"Error: duplicate t_channel file '{f.name}' in {d} and {seen[f.name]}")
            seen[f.name] = d
            shutil.copy2(f, t_out / f.name)

    step("t_channel", f"copied {len(seen)} files")


def combine_helicity_mask(dirs: list[Path], output_dir: Path):
    """Concatenate helicity_mask files line by line, in input order."""
    hm_out = output_dir / "helicity_mask"

    with open(hm_out, "w") as out:
        for d in dirs:
            with open(d / "helicity_mask") as f:
                for line in f:
                    out.write(line)

    n_lines = sum(1 for _ in open(hm_out))
    step("helicity_mask", f"wrote {n_lines} lines")


def combine_event_generation(dirs: list[Path], output_dir: Path):
    """Combine event_generation directories."""
    step("event_generation", "done")

    parsed = []
    for d in dirs:
        eg = d / "event_generation"

        with open(eg) as f:
            lines = [l.strip() for l in f if l.strip()]

        phase_space_efficiency = float(lines[0])
        mc_results = [float(v) for v in lines[1].split()]
        abs_mc_results = [float(v) for v in lines[2].split()]
        selection_weight = float(lines[3])
        n_active_helicities = int(lines[4])

        expected_lines = 5 + n_active_helicities
        if len(lines) != expected_lines:
            sys.exit(f"Error: {eg} has {len(lines)} lines, expected {expected_lines}")

        helicity_weights = lines[5:]

        # Variance: sqrt(sum_sq/n - (sum/n)^2) / n
        n = mc_results[2]
        variance = math.sqrt(mc_results[1] / n - (mc_results[0] / n) ** 2) / n

        parsed.append({
            "phase_space_efficiency": phase_space_efficiency,
            "mc_results": mc_results,
            "abs_mc_results": abs_mc_results,
            "n_active_helicities": n_active_helicities,
            "helicity_weights": helicity_weights,
            "variance": variance,
        })

    def fmt(v):
        return f"{v:.12g}"

    eg_out = output_dir / "event_generation"

    # Compute selection weights from variance
    raw_weights = [pow(math.sqrt(p["variance"]), 2.0 / 3.0) for p in parsed]
    sum_weights = sum(raw_weights)
    sel_weights = [w / sum_weights for w in raw_weights]

    # Weighted phase_space_efficiency from individual mc_results
    individual_pse = [p["mc_results"][3] / p["mc_results"][2] for p in parsed]
    combined_pse = sum(sw * pse for sw, pse in zip(sel_weights, individual_pse))

    with open(eg_out, "w") as out:
        # Line 1: weighted phase_space_efficiency
        out.write(f"{fmt(combined_pse)}\n")
        # Per-dir block: mc_results and abs_mc_results
        for p in parsed:
            out.write(" ".join(fmt(v) for v in p["mc_results"]) + "\n")
            out.write(" ".join(fmt(v) for v in p["abs_mc_results"]) + "\n")
        # Per-dir selection weights
        for sw in sel_weights:
            out.write(f"{fmt(sw)}\n")
        # Per-dir: n_active_helicities + helicity weights
        for p in parsed:
            out.write(f"{p['n_active_helicities']}\n")
            for hw in p["helicity_weights"]:
                out.write(f"{hw}\n")



def combine_event_unweighting(dirs: list[Path], output_dir: Path):
    """Combine event_unweighting files."""
    expected_efficiencies = []
    mc_results = []
    max_weights = []

    for d in dirs:
        eu = d / "event_unweighting"

        with open(eu) as f:
            lines = [l.strip() for l in f if l.strip()]

        if len(lines) != 4:
            sys.exit(f"Error: {eu} has {len(lines)} lines, expected 4")

        # Line 1: expected_efficiency (1 value)
        vals = lines[0].split()
        if len(vals) != 1:
            sys.exit(f"Error: {eu} line 1 has {len(vals)} values, expected 1")
        expected_efficiencies.append(float(vals[0]))

        # Line 2: mc_results (5 values)
        vals = lines[1].split()
        if len(vals) != 5:
            sys.exit(f"Error: {eu} line 2 has {len(vals)} values, expected 5")
        mc_results.append([float(v) for v in vals])

        # Line 3: max_weight (1 value)
        vals = lines[2].split()
        if len(vals) != 1:
            sys.exit(f"Error: {eu} line 3 has {len(vals)} values, expected 1")
        max_weights.append(float(vals[0]))

        # Line 4: must be 1
        vals = lines[3].split()
        if len(vals) != 1 or float(vals[0]) != 1.0:
            sys.exit(f"Error: {eu} line 4 is '{lines[3]}', expected '1'")

    # Overall max_weight is the maximum across all dirs
    overall_max_weight = max(max_weights)

    # Selection weights: individual max_weight / sum of max_weights
    sum_max_weights = sum(max_weights)
    selection_weights = [mw / sum_max_weights for mw in max_weights]

    # Weighted sum of mc_results entry-wise
    combined_mc_results = [
        sum(sw * v for sw, v in zip(selection_weights, col))
        for col in zip(*mc_results)
    ]
    mean_weight = combined_mc_results[0] / combined_mc_results[2]

    # Expected unweighting efficiency
    expected_unweighting_efficiency = mean_weight / overall_max_weight

    # Expected phase space efficiency
    expected_phase_space_efficiency = combined_mc_results[3] / combined_mc_results[2]

    # Line 1: expected_efficiency = phase_space * unweighting
    expected_efficiency = expected_phase_space_efficiency * expected_unweighting_efficiency

    # Write output
    eu_out = output_dir / "event_unweighting"
    def fmt(v):
        return f"{v:.12g}"

    with open(eu_out, "w") as out:
        # Line 1: expected_efficiency
        out.write(f"{fmt(expected_efficiency)}\n")
        # Individual mc_results (one line per dir)
        for mr in mc_results:
            out.write(" ".join(fmt(v) for v in mr) + "\n")
        # Individual max_weights (one line per dir)
        for mw in max_weights:
            out.write(f"{fmt(mw)}\n")
        # Individual selection weights (one line per dir)
        for sw in selection_weights:
            out.write(f"{fmt(sw)}\n")

    step("event_unweighting", "done")


def combine(dirs: list[Path], output_dir: Path):
    """Combine all input dirs into output_dir."""
    print(f"{BOLD}{CYAN}Combining {len(dirs)} directories:{RESET}")
    for d in dirs:
        print(f"  {CYAN}-{RESET} {d}")
    print(f"{BOLD}{CYAN}Output:{RESET}")
    print(f"  {CYAN}-{RESET} {output_dir}")
    print()
    validate_contents(dirs)
    combine_t_channel(dirs, output_dir)
    combine_helicity_mask(dirs, output_dir)
    combine_event_generation(dirs, output_dir)
    combine_event_unweighting(dirs, output_dir)


def main():
    args = parse_args()

    dirs = [d.resolve() for d in args.dirs]
    output_dir = dirs[0].parent / args.output

    validate_inputs(dirs, output_dir, args.force)
    create_output_dir(output_dir)
    combine(dirs, output_dir)

    print(f"\n{BOLD}{GREEN}Done.{RESET} Output written to {output_dir}")


if __name__ == "__main__":
    main()
