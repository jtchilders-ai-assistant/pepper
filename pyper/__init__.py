import torch
from ._core import Python_Interface, TensorData


def evaluate(pyi, input_tensor:torch.Tensor) -> torch.Tensor:
    """Wrapper for Python_Interface evaluate method.
    Creates output tensor and calls the evaluate method of Python_Interface.
    
    Args:
        pyi (Python_Interface): Instance of Python_Interface.
        input_tensor (torch.Tensor): Input tensor to be evaluated.
    
    Returns:
        torch.Tensor: Output tensor after evaluation.
    """

    input_data = TensorData()
    input_data.data_ptr = input_tensor.data_ptr()
    input_data.size = input_tensor.size(0)

    # using ones for debug reasons as kokkos inits views to 0
    output_tensor = torch.ones(
        pyi.batch_size(), device=input_tensor.device, dtype=input_tensor.dtype)

    output_data = TensorData()
    output_data.data_ptr = output_tensor.data_ptr()
    output_data.size = output_tensor.size(0)

    pyi.eval(input_data, output_data)

    return output_tensor


__all__ = ["Python_Interface", "TensorData", "evaluate"]
