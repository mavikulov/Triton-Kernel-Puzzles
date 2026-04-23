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
def _forward_int8_fused_kernel(
    x_q_ptr,
    x_scale_ptr,
    w_q_ptr,
    w_scale_ptr,
    b_ptr,
    y_ptr,
    B,
    IN,
    OUT,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PER_CHANNEL: tl.constexpr,
    bias: tl.constexpr,
):
    row_pid = tl.program_id(axis=0)
    col_pid = tl.program_id(axis=1)
    row_offsets = row_pid * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = col_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = row_offsets < B
    col_mask = col_offsets < OUT
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

    for k_start in range(0, IN, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < IN

        x_q_offsets = row_offsets[:, None] * IN + k_offsets[None, :]
        x_q_mask = row_mask[:, None] & k_mask[None, :]
        x_q = tl.load(x_q_ptr + x_q_offsets, mask=x_q_mask, other=0)

        w_q_offsets = k_offsets[:, None] * OUT + col_offsets[None, :]
        w_q_mask = k_mask[:, None] & col_mask[None, :]
        w_q = tl.load(w_q_ptr + w_q_offsets, mask=w_q_mask, other=0)

        accumulator = tl.dot(x_q, w_q, accumulator, out_dtype=tl.int32)

    accumulator = accumulator.to(tl.float32)
    x_scale = tl.load(x_scale_ptr)
    w_scale = tl.load(w_scale_ptr + col_offsets, mask=col_mask, other=1.0)[None, :] if PER_CHANNEL else tl.load(w_scale_ptr)
    accumulator = x_scale * w_scale * accumulator

    if bias:
        b = tl.load(b_ptr + col_offsets, mask=col_mask, other=0.0)
        accumulator += b[None, :]

    accumulator = tl.cast(accumulator, dtype=tl.float16)
    y_offsets = row_offsets[:, None] * OUT + col_offsets[None, :]
    y_mask = row_mask[:, None] & col_mask[None, :]
    tl.store(y_ptr + y_offsets, accumulator, mask=y_mask)


def matmul_int8_fused(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    per_channel: bool = True
) -> torch.Tensor:
    """Вернуть Y = dequant(X_q) @ dequant(W_q) + bias, dtype fp16, shape (B, OUT)."""
    assert x_q.is_cuda == x_scale.is_cuda == w_q.is_cuda == w_scale.is_cuda, "Тензоры должен быть на GPU (CUDA)."
    if bias is not None:
      assert bias.is_cuda, "Тензор должен быть на GPU (CUDA)."

    M, K = x_q.shape 
    N = w_q.shape[1]
    y = torch.empty((M, N), dtype=torch.float16, device='cuda:0')

    grid = lambda meta: (
        (M + meta["BLOCK_M"] - 1) // meta["BLOCK_M"],
        (N + meta["BLOCK_N"] - 1) // meta["BLOCK_N"] 
    )

    _forward_int8_fused_kernel[grid](
        x_q, x_scale, w_q, w_scale, bias, y, M, K, N, PER_CHANNEL=per_channel,
        bias=bias is not None
    )
    return y