import torch
from ._core import Python_Interface, TensorData

def evaluate(pyi, rns):
    """Wrapper for Python_Interface evaluate method."""

    data = TensorData()
    data.data_ptr = rns.data_ptr()
    data.size = rns.size(0)

    # using ones for debug reasons as kokkos inits views to 0
    result = torch.ones(pyi.batch_size(), device=rns.device, dtype=rns.dtype)

    res = TensorData()
    res.data_ptr = result.data_ptr()
    res.size = result.size(0)

    pyi.eval(data, res)

    return result


__all__ = ["Python_Interface", "TensorData", "evaluate"]