import sampex
import torch

global pyi

def init(path):
    global pyi
    pyi = sampex.Python_Interface(["pepper", path])

def evaluate(rns):
    global pyi

    data = sampex.TensorData()
    data.data_ptr = rns.data_ptr()
    data.size = rns.size(0)
    
    # using ones for debug reasons as kokkos inits views to 0
    result = torch.ones(pyi.batch_size(), device=rns.device, dtype=rns.dtype)
    res = sampex.TensorData()
    res.data_ptr = result.data_ptr()
    res.size = result.size(0)

    pyi.eval(data, res)

    return result

def random_numbers_per_batch():
    global pyi
    return pyi.random_numbers_per_batch()

def batch_size():
    global pyi
    return pyi.batch_size()

def version():
    global pyi

    return pyi.version()