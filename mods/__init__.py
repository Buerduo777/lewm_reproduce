"""定制模型模块（对第三方库的适配与扩展）。

本目录存放本项目对第三方组件（timm / HF / stable_* 等）的定制适配代码，
按组件分文件组织。训练 notebook 与 eval.py（config.json 的 `_target_`）都会
从这里 import，因此目录结构一经发布即为公开 API，勿随意改名。
"""

from mods.timm_encoder import TimmViTEncoder

__all__ = ["TimmViTEncoder"]
