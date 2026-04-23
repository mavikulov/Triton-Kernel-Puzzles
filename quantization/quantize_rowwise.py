import torch, math
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_stages=1),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4),
    ],
    key=["n_elements"],
)
@triton.jit
def _quantize_rowwise(x_ptr, output_ptr, output_maxs, n_elements,
                      BLOCK_SIZE: tl.constexpr, P2: tl.constexpr):
    row_pid = tl.program_id(axis=0)
    col_offsets = tl.arange(0, P2)
    row_start = row_pid * n_elements
    offsets = row_start + col_offsets
    mask = offsets < (row_pid + 1) * n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    a_r = tl.max(tl.abs(x))
    tl.store(output_maxs + row_pid, a_r.to(tl.float16))

    output = x / a_r * 127.0
    output += tl.where(output >= 0, 0.5, -0.5)
    output = tl.clamp(output, -127.0, 127.0)
    tl.store(output_ptr + offsets, output.to(tl.int8), mask=mask)


def quantize_rowwise(x: torch.Tensor):
    assert x.is_cuda, 'Тензор должен быть на GPU (CUDA).'
    n_rows, n_cols = x.shape
    output = torch.empty_like(x, dtype=torch.int8, device='cuda:0')
    out_maxs = torch.empty(n_rows, dtype=torch.float16, device='cuda:0')
    _quantize_rowwise[(n_rows,)](
        x_ptr=x,
        output_ptr=output,
        output_maxs=out_maxs,
        n_elements=n_cols,
        P2=2 ** math.ceil(math.log2(n_cols))
    )
    return output, out_maxs
