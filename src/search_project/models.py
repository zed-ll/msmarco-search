"""双塔编码器共享实现。"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModel


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """对有效 token 做 mask-aware mean pooling，不能把 padding 当作文本。"""
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1e-6)
    return summed / counts


class BiEncoder(torch.nn.Module):
    """共享权重双塔。

    共享权重降低显存与模型大小；如后续实验证明 query/passage 需不同编码器，
    可扩展为两个 AutoModel，但必须在 README 和实验表记录这一变更。
    """

    def __init__(self, model_name_or_path: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name_or_path)

    def encode(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        output = self.encoder(**batch)
        vectors = mean_pool(output.last_hidden_state, batch["attention_mask"])
        return F.normalize(vectors, p=2, dim=-1)

    def forward(self, query_batch: dict[str, torch.Tensor], passage_batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode(query_batch), self.encode(passage_batch)
