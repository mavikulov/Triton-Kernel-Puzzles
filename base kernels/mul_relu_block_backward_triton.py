import torch
import triton
import triton.language as tl


@triton.jit
def _mul_relu_block_back_kernel(x_ptr, y_ptr, dz_ptr, dx_ptr, N0, N1, B0: tl.constexpr, B1: tl.constexpr):
    pid0 = tl.program_id(axis=0)
    pid1 = tl.program_id(axis=1)
    offsets0 = pid0 * B0 + tl.arange(0, B0)
    offsets1 = pid1 * B1 + tl.arange(0, B1)
    mask0 = offsets0 < N0
    mask1 = offsets1 < N1

    x = tl.load(x_ptr + offsets0, mask=mask0)
    y = tl.load(y_ptr + offsets1, mask=mask1)
    
    dz_offsets = offsets1[:, None] * N0 + offsets0[None, :]
    dz_mask = mask1[:, None] & mask0[None, :]
    dz_tile = tl.load(dz_ptr + dz_offsets, mask=dz_mask)

    u = y[:, None] * x[None, :]
    relu_mask = u > 0 
    g = tl.where(relu_mask, y[:, None] * dz_tile, 0.0)
    dx = tl.sum(g, axis=0)
    tl.atomic_add(dx_ptr + offsets0, dx, mask=mask0)


def mul_relu_block_back_triton(x: torch.Tensor, y: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda == y.is_cuda, 'Тензоры должны быть на GPU (CUDA).'
    N0 = x.numel()
    N1 = y.numel()
    dx = torch.zeros(N0, device='cuda:0')
    B0, B1 = 256, 256
    grid = ((N0 + B0 - 1) // B0, (N1 + B1 - 1) // B1, )
    _mul_relu_block_back_kernel[grid](x, y, dz, dx, N0, N1, B0, B1)
    return dx