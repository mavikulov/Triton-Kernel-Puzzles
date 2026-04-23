import torch
import triton
import triton.language as tl


@triton.jit
def _flashatt_kernel(q_ptr, k_ptr, v_ptr, out_ptr, T, B1: tl.constexpr, LOG2E: tl.constexpr):
  pid0 = tl.program_id(axis=0)
  q_block_start = pid0 * B1 
  q_offsets = q_block_start + tl.arange(0, B1)
  q_mask = q_offsets < T 
  q_block = tl.load(q_ptr + q_offsets, mask=q_mask)

  m = tl.full((B1, ), value=-float('inf'), dtype=tl.float32)
  l = tl.zeros((B1, ), dtype=tl.float32)
  acc = tl.zeros((B1, ), dtype=tl.float32)

  for start in range(0, T, B1):
    offsets = start + tl.arange(0, B1)
    mask = offsets < T
    k_block = tl.load(k_ptr + offsets, mask=mask)
    v_block = tl.load(v_ptr + offsets, mask=mask)
    scores = q_block[:, None] * k_block[None, :]
    scores = tl.where(mask[None, :], scores, -float('inf'))

    block_max = tl.max(scores, 1)
    new_m = tl.maximum(m, block_max)
    alpha = tl.exp2((m - new_m) * LOG2E)
    beta = tl.exp2((block_max - new_m) * LOG2E)

    p_block = tl.exp2((scores - block_max[:, None]) * LOG2E)
    block_acc = tl.sum(p_block * v_block[None, :], axis=1)
    block_l = tl.sum(p_block, 1)

    acc = acc * alpha + block_acc * beta
    l = l * alpha + block_l * beta
    m = new_m

  out = acc / l
  tl.store(out_ptr + q_offsets, out, mask=q_mask)


def flashatt_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    assert q.is_cuda == k.is_cuda == v.is_cuda, 'Тензоры должны быть на GPU (CUDA).'
    T = q.shape[0]
    LOG2E = 1.4426950408889634
    B1 = 256
    out = torch.zeros(T, device='cuda:0')
    grid = ((T + (B1 - 1) // B1),)
    _flashatt_kernel[grid](q, k, v, out, T, B1, LOG2E)
    return out