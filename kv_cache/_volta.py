"""Load the Volta kernel and keep its block table on the GPU."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _load_kernel() -> None:
    from torch.utils.cpp_extension import CUDA_HOME, is_ninja_available, load

    if CUDA_HOME is None or not is_ninja_available():
        raise RuntimeError("Volta decode needs a CUDA toolkit and Ninja")
    load(
        name="mini_llm_volta_decode",
        sources=[str(Path(__file__).with_name("volta_decode.cu"))],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_70,code=sm_70"],
        is_python_module=False,
    )


class VoltaDecode:
    def __init__(self, device: torch.device) -> None:
        _load_kernel()
        self._device = device
        self._block_ids: tuple[int, ...] = ()
        self._block_table: torch.Tensor | None = None

    def run(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        block_ids: tuple[int, ...],
        length: int,
    ) -> torch.Tensor:
        if self._block_table is None or block_ids != self._block_ids:
            self._block_table = torch.tensor(block_ids, dtype=torch.int32, device="cpu").to(
                self._device, non_blocking=True
            )
            self._block_ids = block_ids
        return torch.ops.mini_llm_volta.decode(
            query, keys, values, self._block_table, length
        )
