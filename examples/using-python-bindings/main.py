# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2024 Taylor Childers <taylor@jtchilders.com>
# SPDX-FileCopyrightText: © 2025 Carla Lopez <calopez@student.ethz.ch>
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
# SPDX-FileCopyrightText: © 2025 Joshua Isaacson <isaacson@fnal.gov>
#
# SPDX-License-Identifier: GPL-3.0-or-later

from pyper import Pyper, parse_cml_args
import torch
import sys
import time

torch.manual_seed(42)  # Set a seed for reproducibility
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

verbose_print = print if True else lambda *a, **k: None
very_verbose_print = print if False else lambda *a, **k: None


def main(pepper_args):
    """Main function to demonstrate the usage of the Python Interface
    for Pepper, which processes random numbers and computes a cross-section.
    """
    pyi = Pyper(pepper_args)
    pyi.optimize()  # Optimize and generate cache

    start = time.time()
    verbose_print('batch size:                     ', pyi.batch_size())
    verbose_print('random numbers per batch:       ', pyi.random_numbers_per_batch())
    verbose_print('number of batches:              ', pyi.n_batches())

    cross_section = 0.

    python_time = time.time() - start
    for _ in range(pyi.n_batches()):

        start = time.time()
        # create torch tensor of FP64
        rns = torch.rand(pyi.random_numbers_per_batch(),
                         dtype=torch.double, device=device)

        output_size = pyi.batch_size()
        output_tensor = torch.zeros(
            output_size, dtype=torch.double, device=device)

        if torch.cuda.is_available():
            very_verbose_print("Random numbers tensor is on GPU:", rns.is_cuda)
            very_verbose_print("Output tensor is on GPU:", output_tensor.is_cuda)

        assert rns.is_contiguous()
        assert output_tensor.is_contiguous()

        python_time += time.time() - start

        # evaluate the random numbers using the Python Interface
        pyi.process_batch(
            rns.data_ptr(), rns.numel(),
            output_tensor.data_ptr(), output_size
        )

        cross_section += torch.mean(output_tensor)
        very_verbose_print(
            f"output summary:(0:{output_tensor[0].item()}, 1:{output_tensor[1].item()}, "\
                f"3:{output_tensor[3].item()}, -1:{output_tensor[-1].item()})")
        very_verbose_print("output mean:", torch.mean(output_tensor).item())

        del rns
        del output_tensor

    pyi.finalize()
    verbose_print("Cross section:", (cross_section/pyi.n_batches()).item())

    # Calculate the relative ratio of Python time and add it to the file.
    try:
        file = "pepper_diagnostics/2j/timers.csv"
        with open(file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        total_duration = float(lines[1].split(",")[1].strip())
        relative_ratio = (python_time / total_duration) * 100

        new_line = f'{" Python/Pytorch,":<39} {python_time:.3e}, '\
            f'{relative_ratio:>21.2f}, {"-1":>7}, {"-1":>9}\n'
        with open(file, "a", encoding="utf-8") as f:
            f.write(new_line)
    except FileNotFoundError:
        pass


if __name__ == "__main__":

    pyper_args = parse_cml_args(sys.argv)
    if pyper_args == 0:
        sys.exit(0)

    main(pyper_args)
