from pyper import Python_Interface, evaluate
import torch
import argparse

# add argument to take input file
parser = argparse.ArgumentParser()
parser.add_argument("input_file", help="input file")
args = parser.parse_args()

print('Using input file:               ', args.input_file)
pyi = Python_Interface(["pepper", args.input_file])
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

output = evaluate(pyi, rns)
print(output)
print("cross-section: ", torch.mean(output))
