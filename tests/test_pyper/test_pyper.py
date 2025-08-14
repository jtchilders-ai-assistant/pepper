# This file is part of the portable parton-level event generator Pepper.
# Please respect the MCnet academic usage guidelines, see GUIDELINES.
#
# SPDX-FileCopyrightText: © 2025 Carla Lopez <calopez@student.ethz.ch>
# SPDX-FileCopyrightText: © 2025 Enrico Bothmann <enrico.bothmann@cern.ch>
#
# SPDX-License-Identifier: GPL-3.0-or-later

from pyper import Pyper, parse_cml_args
import numpy as np

class TestCmlArgs:
    """
    Test class for command line argument parsing in the pyper module.
    """

    def test_no_runcard_path(self):
        sys_args = ["python_file", "my_file", "--new_arg", "--other_arg", "5"]
        result = parse_cml_args(sys_args)
        print("Parsed arguments:", result)
        assert result[0] == "pepper"
        assert result[1] == "--pepper-runcard-path=my_file"
        assert result[2] == "--new_arg"
        assert len(result) == len(sys_args)

    def test_with_runcard_path(self):
        sys_args = ["--batch_size", "--other_arg",
                    "--pepper-runcard-path=my_file"]
        result = parse_cml_args(sys_args)
        assert result[0] == "pepper"
        assert result[1] == "--other_arg"
        assert result[2] == "--pepper-runcard-path=my_file"
        assert len(result) == len(sys_args)

    def test_too_few_args(self):
        args = ["--batch_size"]
        result = parse_cml_args(args)
        assert result == 0


class TestPyper:
    """
    Test class for the Pyper class in the pyper module.
    Run from the pepper directory.
    """

    # setup object for Pyper
    def setup_class(self):
        # This might not work if the path is not set correctly.
        # Ensure that PEPPER_DATA_PATH is correct.
        self.pyi = Pyper(["pepper", "--pepper-runcard-path=tests/test_pyper/test.ini"])

    def test_version(self):
        version = self.pyi.version()
        assert isinstance(version, str)
        assert len(version) > 0

    def test_process_rng(self):
        input_size = self.pyi.random_numbers_per_batch()
        output_size = self.pyi.batch_size()

        # Create a dummy tensor with numpy just for testing
        rns = np.zeros(input_size, dtype=np.double) + 0.5
        output_tensor = np.zeros(output_size, dtype=np.double)

        self.pyi.process_batch(
            rns.ctypes.data, input_size,
            output_tensor.ctypes.data, output_size
        )

        assert output_tensor.size == output_size

    def test_finalize(self):
        self.pyi.finalize()
        assert 1
