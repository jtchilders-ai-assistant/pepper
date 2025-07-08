from pyper import PythonInterface, parse_cml_args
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

    pyper_args = parse_cml_args(sys.argv)
    if pyper_args == 0:
        sys.exit(0)

    # Run the main function with the parsed arguments
    main(pyper_args)
