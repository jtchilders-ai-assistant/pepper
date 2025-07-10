from pyper import PythonInterface, parse_cml_args
import torch
import sys
import time


def main(_args):
    """Main function to demonstrate the usage of the Python Interface
    for Pepper, which processes random numbers and computes a cross-section.
    """
    pyi = PythonInterface(_args)

    start = time.time()
    print('batch size:                     ', pyi.batch_size())
    print('number of random numbers:       ', pyi.random_numbers_per_batch())

    cross_section = 0.
    runs = 100

    python_time = time.time() - start
    for i in range(runs):

        start = time.time()
        # create torch tensor of FP64
        rns = torch.rand(pyi.random_numbers_per_batch(),
                         dtype=torch.double, device="cpu")

        # print(f'rns = {rns}')
        # print('torch tensor pointer on host:   ', hex(rns.data_ptr()))
        # print('torch tensor shape:             ', rns.shape)
        # print('torch tensor data type:         ', rns.dtype)
        # print('first element:                  ', rns[0])
        # print('last element:                   ', rns[-1])
        # print('fourth element:                 ', rns[3])
        print("input summary", rns[0].item(),
              rns[1].item(), rns[3].item(), rns[-1].item())
        print("input mean:", torch.mean(rns).item())

        # create cuda tensor
        # drns = rns.to("cuda")
        print('run number:                      ', i + 1)
        print('torch tensor pointer on device:  ', hex(rns.data_ptr()))

        output_size = pyi.batch_size()
        output_tensor = torch.zeros(
            output_size, dtype=torch.double, device="cpu")

        assert rns.is_contiguous()
        assert output_tensor.is_contiguous()

        python_time += time.time() - start

        # evaluate the random numbers using the Python Interface
        pyi.processRng(
            rns.data_ptr(), rns.numel(),
            output_tensor.data_ptr(), output_size
        )

        # print(output_tensor)
        cross_section += torch.mean(output_tensor)
        print("output summary", output_tensor[0].item(), output_tensor[1].item(
        ), output_tensor[3].item(), output_tensor[-1].item())

    pyi.finalize()

    print("cross-section: ", cross_section/runs)
    print("Number of runs:", runs)
    print("Python/Pytorch: ", python_time)

    # Calculate the relative ratio of Python time and add it to the file
    file = "pepper_diagnostics/2j/timers.csv"
    with open(file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    total_duration = float(lines[1].split(",")[1].strip())
    relative_ratio = (python_time / total_duration) * 100

    new_line = f"{" Python/Pytorch,":<39} {python_time:.3e}, {relative_ratio:>21.2f}, {"-1":>7}, {"-1":>9}\n"
    with open(file, "a", encoding="utf-8") as f:
        f.write(new_line)


if __name__ == "__main__":

    pyper_args = parse_cml_args(sys.argv)
    if pyper_args == 0:
        sys.exit(0)

    # Run the main function with the parsed arguments
    main(pyper_args)
