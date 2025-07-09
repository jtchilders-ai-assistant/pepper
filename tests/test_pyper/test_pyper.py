from pyper import PythonInterface, parse_cml_args
import torch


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


class TestPythonInterface:
    """
    Test class for the PythonInterface class in the pyper module.
    Run from the pepper directory.
    """

    # setup object for PythonInterface
    def setup_class(self):
        self.pyi = PythonInterface(
            ["pepper", "--pepper-runcard-path=tests/test_pyper/pp_jj.ini"])

    def test_version(self):
        version = self.pyi.version()
        assert isinstance(version, str)
        assert len(version) > 0

    def test_batch_size(self):
        batch_size = self.pyi.batch_size()
        assert isinstance(batch_size, int)
        assert batch_size > 0

    def test_random_numbers_per_batch(self):
        rnpb = self.pyi.random_numbers_per_batch()
        assert isinstance(rnpb, int)
        assert rnpb > 0

    def test_process_rng(self):
        input_size = self.pyi.random_numbers_per_batch()
        output_size = self.pyi.batch_size()

        # Create a dummy tensor of FP64 with all elements set to 0.5 for reproducibility
        rns = torch.zeros(input_size, dtype=torch.double, device="cpu") + 0.5
        output_tensor = torch.zeros(
            output_size, dtype=torch.double, device="cpu")

        assert rns.is_contiguous()
        assert output_tensor.is_contiguous()

        self.pyi.processRng(
            rns.data_ptr(), input_size,
            output_tensor.data_ptr(), output_size
        )

        assert output_tensor.numel() == output_size
        assert torch.is_tensor(output_tensor)

        # Output based on dummy input tensor
        print("Output tensor:", torch.mean(output_tensor))
        print("Expected mean:", 948.7848)

        assert torch.isclose(torch.mean(output_tensor),
                             torch.tensor(948.7848, dtype=torch.double),
                             atol=1e-10), \
            "Output tensor mean does not match expected value."

    def test_finalize(self):
        self.pyi.finalize()
        assert 1
