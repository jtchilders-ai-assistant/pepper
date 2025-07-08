from pyper import PythonInterface
import torch
import sys

def main(_args):
    """Main function to demonstrate the usage of the Python Interface
    for Pepper, which processes random numbers and computes a cross-section.
    """
    pyi = PythonInterface(_args)
    print('batch size:                     ', pyi.batch_size())
    print('number of random numbers:       ', pyi.random_numbers_per_batch())

    # create torch tensor of FP64
    rns = torch.rand(pyi.random_numbers_per_batch(),
                     dtype=torch.double, device="cpu")
    print(f'rns = {rns}')
    # print rns pointer in hex
    print('torch tensor pointer on host:   ', hex(rns.data_ptr()))
    # print rns shape
    print('torch tensor shape:             ', rns.shape)
    # print rns data type
    print('torch tensor data type:         ', rns.dtype)
    # print first, last, and fourth elements
    print('first element:                  ', rns[0])
    print('last element:                   ', rns[-1])
    print('fourth element:                 ', rns[3])

    # create cuda tensor
    # drns = rns.to("cuda")
    # print drns pointer in hex
    print('torch tensor pointer on device: ', hex(rns.data_ptr()))

    output_size = pyi.batch_size()
    output_tensor = torch.zeros(output_size, dtype=torch.double, device="cpu")

    assert rns.is_contiguous()
    assert output_tensor.is_contiguous()

    # evaluate the random numbers using the Python Interface
    pyi.processRng(
        rns.data_ptr(), rns.numel(),
        output_tensor.data_ptr(), output_size
    )

    print(output_tensor)
    print("cross-section: ", torch.mean(output_tensor))

    pyi.finalize()


if __name__ == "__main__":

    # Parse command line arguments
    if len(sys.argv) < 2:
        print("Usage: python using_pyper.py <runcard-path> [options]")
        print("Use argument --pepper-help for more information.")
        sys.exit(1)

    print(sys.argv)
    args = ["pepper"]

    if not any("--pepper-runcard-path" in arg for arg in sys.argv):
        input_file = sys.argv[1]
        args += ["--pepper-runcard-path="+input_file]
        args += sys.argv[2:]
    else:
        # If the runcard path is already provided, just pass the rest of the arguments
        args += sys.argv[1:]

    # Run the main function with the provided arguments
    main(args)
