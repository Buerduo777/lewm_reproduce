"""timm 预训练 ViT 的 HF 风格适配器（低 Epoch 优化方案用，见 OPTIMIZATION_PLAN.md）。

背景：`google/vit-tiny-patch16-224` 在 HuggingFace 上不存在（ViT-tiny 仅 timm 有）。
本模块包装 timm 的 `vit_tiny_patch16_224.augreg_in21k`（ImageNet-21k，192 维 /
12 层 / 3 头，与 ARPredictor 的 EMBED_DIM=192 完全对齐），并暴露 `jepa.encode`
需要的 HF 风格接口：`forward(x, interpolate_pos_encoding=True) -> .last_hidden_state`。

关键设计：
- `dynamic_img_size=True`：位置编码按输入分辨率自动插值 → 同一份权重训练用
  112px（快 3-4×）、评估保持 224px，无需改动 eval.py。
- `num_classes=0`：丢弃分类头，forward_features 直接返回 (B, 1+N, D) 的
  CLS + patch token 序列。
- `interpolate_pos_encoding` 参数仅作兼容接收（timm 由 dynamic_img_size 自动处理）。
"""

import torch
from torch import nn
from transformers.utils import ModelOutput


class TimmViTEncoder(nn.Module):
    """timm ViT 包装器，输出结构与 HF ViTModel 一致（.last_hidden_state）。"""

    def __init__(self, model_name: str, img_size: int = 224, pretrained: bool = False):
        super().__init__()
        import timm

        self.model_name = model_name
        self.vit = timm.create_model(
            model_name,
            pretrained=pretrained,
            img_size=img_size,
            dynamic_img_size=True,
            num_classes=0,
        )

    def forward(self, x: torch.Tensor, interpolate_pos_encoding: bool = True, **kwargs):
        # (B, 3, H, W) -> (B, 1+N, D)，含 CLS token
        out = self.vit.forward_features(x)
        return ModelOutput(last_hidden_state=out)
