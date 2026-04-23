import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "GROUP_M": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "GROUP_M": 8}, num_warps=4, num_stages=2)
    ],
    key=["M", "N"],
)
@triton.jit
def _quantize_global_transpose(A, absmax_inv_ptr, B,
                              stride_am, stride_an,
                              stride_bn, stride_bm,
                              M, N,
                              BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr,
                              GROUP_M: tl.constexpr):
    row_pid = tl.program_id(axis=0)
    col_pid = tl.program_id(axis=1)
    row_offsets = row_pid * BLOCK_M + tl.arange(0, BLOCK_M)
    col_offsets = col_pid * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = row_offsets < M
    col_mask = col_offsets < N

    a_offsets = row_offsets[:, None] * stride_am + col_offsets[None, :] * stride_an
    a_mask = row_mask[:, None] & col_mask[None, :]
    a = tl.load(A + a_offsets, mask=a_mask)

    absmax_inv = tl.load(absmax_inv_ptr)
    b = 127 * absmax_inv * a
    b = tl.clamp(b + tl.where(b >= 0, 0.5, -0.5), -127.0, 127.0).to(tl.int8)

    b_offsets = row_offsets[:, None] * stride_bm + col_offsets[None, :] * stride_bn
    tl.store(B + b_offsets, b, mask=a_mask)


def quantize_global_transpose(x: torch.Tensor):
    """Return (q_T:int8[N,M], absmax:fp32[1])."""

    assert x.is_cuda, "Тензоры должен быть на GPU (CUDA)."
    M, N = x.shape
    absmax = x.abs().max().unsqueeze(0).to(torch.float32)
    inv_absmax = torch.tensor([1.0 / max(absmax.item(), 127 * 1e-8)]).to(device='cuda:0')
    q_T = torch.empty((N, M), dtype=torch.int8, device=x.device)

    grid = lambda meta: (
        (M + meta["BLOCK_M"] - 1) // meta["BLOCK_M"],
        (N + meta["BLOCK_N"] - 1) // meta["BLOCK_N"] 
    )

    _quantize_global_transpose[grid](x, inv_absmax, q_T, N, 1, M, 1, M, N)
    return q_T, absmax