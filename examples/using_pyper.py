import pyper,torch
import argparse

# add argument to take input file
parser = argparse.ArgumentParser()
parser.add_argument("input_file", help="input file")
args = parser.parse_args()

pyper.init(args.input_file)
print('batch size:                     ',pyper.batch_size())
print('number of random numbers:       ',pyper.random_numbers_per_batch())

# create torch tensor of FP64
rns = torch.rand(pyper.random_numbers_per_batch(), dtype=torch.double, device="cpu")
# print rns pointer in hex
print('torch tensor pointer on host:   ',hex(rns.data_ptr()))
# print rns shape
print('torch tensor shape:             ',rns.shape)
# print rns data type
print('torch tensor data type:         ',rns.dtype)
# print first, last, and fourth elements
print('first element:                  ',rns[0])
print('last element:                   ',rns[-1])
print('fourth element:                 ',rns[3])


# create cuda tensor
drns = rns.to("cuda")
# print drns pointer in hex
print('torch tensor pointer on device: ',hex(drns.data_ptr()))

output = pyper.evaluate(drns)

print('first element:                  ',output[0])
print('last element:                   ',output[-1])
print('fourth element:                 ',output[3])