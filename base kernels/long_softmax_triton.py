import torch
import triton
import triton.language as tl


@triton.jit
def _long_softmax_kernel(x_ptr, out_ptr, N0, T, B1: tl.constexpr):
    pid = tl.program_id(axis=0)
    LOG2E = 1.4426950408889634
    row_max = -float('inf')

    for start in range(0, T, B1):
      offsets = start + tl.arange(0, B1)
      mask = offsets < T 
      global_idx = pid * T + offsets
      x_tile = tl.load(x_ptr + global_idx, mask=mask)
      tile_max = tl.max(x_tile, axis=0)
      row_max = tl.maximum(row_max, tile_max)

    row_sum = 0.0

    for start in range(0, T, B1):
      offsets = start + tl.arange(0, B1)
      mask = offsets < T 
      global_idx = pid * T + offsets 
      x_tile = tl.load(x_ptr + global_idx, mask=mask)
      exp_tile = tl.exp2((x_tile - row_max) * LOG2E)
      exp_tile = tl.where(mask, exp_tile, 0.0)
      row_sum += tl.sum(exp_tile, axis=0)

    for start in range(0, T, B1):
      offsets = start + tl.arange(0, B1)
      mask = offsets < T
      global_idx = pid * T + offsets
      x_tile = tl.load(x_ptr + global_idx, mask=mask, other=0.0)
      exp_tile = tl.exp2((x_tile - row_max) * LOG2E)
      out_tile = exp_tile / row_sum

      tl.store(out_ptr + global_idx, out_tile, mask=mask)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda, 'Тензор должен быть на GPU (CUDA).'
    N0, T = x.shape
    out = torch.zeros_like(x, device='cuda:0')
    B1 = 256
    grid = (N0, )
    _long_softmax_kernel[grid](x, out, N0, T, B1)
    return out
