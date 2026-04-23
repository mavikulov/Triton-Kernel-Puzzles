import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_stages=1),
    ],
    key=["n_elements"],
)


@triton.jit
def _quantize_global(x_ptr, absmax_inv_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE 
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements 

    x = tl.load(x_ptr + offsets, mask=mask)
    absmax_inv = tl.load(absmax_inv_ptr)
    output = (127 * absmax_inv * x).to(tl.int8)
    tl.store(output_ptr + offsets, output, mask=mask)


def quantize_global(x: torch.Tensor):
    assert x.is_cuda, 'Тензор должен быть на GPU (CUDA).'
    absmax = x.abs().max().unsqueeze(0)
    N = x.numel()
    output = torch.empty_like(x, dtype=torch.int8, device=x.device)
    grid = lambda meta: (((N + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"]),)
    _quantize_global[grid](x, 1 / absmax, output, N)
    return output, absmax