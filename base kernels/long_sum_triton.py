import torch
import triton
import triton.language as tl

@triton.jit
def _long_sum_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * B1 + tl.arange(0, B1)

    if pid >= N0:
      return 

    acc = 0.0

    for start in range(0, T, B1):
      offsets = start + tl.arange(0, B1)
      mask = offsets < T
      global_offsets = pid * T + offsets
      x_tile = tl.load(x_ptr + global_offsets, mask=mask)
      acc += tl.sum(x_tile)
    
    tl.store(out_ptr + pid, acc)


def sum_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda, 'Тензор должен быть на GPU (CUDA).'
    N0, T = x.shape
    out = torch.zeros(N0, device='cuda:0')
    B1 = 256
    grid = (N0, )
    _long_sum_kernel[grid](x, out, N0, T, B1)
    return out
    