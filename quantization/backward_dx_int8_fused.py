import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64,  "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "BLOCK_K": 64},  num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "BLOCK_K": 64},  num_warps=4, num_stages=2)
    ],
    key=["B", "IN", "OUT"],
)
@triton.jit
def _backward_dx_fused_kernel(dy_ptr, wq_ptr, w_scale_ptr, dx_ptr,
                              B, IN, OUT,
                              BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr,
                              BLOCK_K: tl.constexpr,
                              PER_CHANNEL: tl.constexpr):
    row_pid = tl.program_id(axis=0)
    col_pid = tl.program_id(axis=1)
    row_offsets = row_pid * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = col_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = row_offsets < B
    col_mask = col_offsets < IN
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, OUT, BLOCK_K):
      k_offsets = k + tl.arange(0, BLOCK_K)
      k_mask = k_offsets < OUT

      dy_offsets = row_offsets[:, None] * OUT + k_offsets[None, :]
      dy_mask = row_mask[:, None] & k_mask[None, :]
      dy = tl.load(dy_ptr + dy_offsets, mask=dy_mask)

      wq_offsets = col_offsets[:, None] * OUT + k_offsets[None, :]
      wq_mask = col_mask[:, None] & k_mask[None, :]
      wq = tl.load(wq_ptr + wq_offsets, mask=wq_mask)

      if PER_CHANNEL:
        w_scale = tl.load(w_scale_ptr + k_offsets, mask=k_mask)
        w_scale = w_scale[None, :]      
      else:
        w_scale = tl.load(w_scale_ptr, mask=None)

      W_q_deg = wq.to(tl.float16) * w_scale.to(tl.float16)
      accumulator = tl.dot(dy, tl.trans(W_q_deg), accumulator)
    
    dx = accumulator.to(tl.float16)
    dx_offsets = row_offsets[:, None] * IN + col_offsets[None, :]
    dx_mask = row_mask[:, None] & col_mask[None, :]
    tl.store(dx_ptr + dx_offsets, dx, mask=dx_mask)


def backward_dx_int8_fused(dy: torch.Tensor,
                           w_q: torch.Tensor,
                           w_scale: torch.Tensor,
                           *, per_channel: bool = True) -> torch.Tensor:
    """Вернуть dX = dY @ (dequant(W_q))^T, dtype fp16, shape (B, IN)."""
    assert dy.is_cuda == w_q.is_cuda == w_scale.is_cuda, "Тензоры должны быть на GPU"
    B, OUT = dy.shape
    IN, OUT = w_q.shape
    dx = torch.empty((B, IN), dtype=torch.float16, device='cuda:0')
    assert dx.is_cuda, "Sanity check myself"

    grid = lambda meta: (
        (B + meta['BLOCK_M'] - 1) // meta['BLOCK_M'],
        (IN + meta['BLOCK_N'] - 1) // meta['BLOCK_N']
    )

    _backward_dx_fused_kernel[grid](
        dy_ptr=dy,
        wq_ptr=w_q,
        w_scale_ptr=w_scale,
        dx_ptr=dx,
        B=B,
        IN=IN,
        OUT=OUT,
        PER_CHANNEL=per_channel
    )

    return dx
    