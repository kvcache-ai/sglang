# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE uses the Qwen3.5 hybrid GDN state layout."""

from sglang.srt.configs.qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)


class Qwen4MoeTextConfig(Qwen3_5TextConfig):
    model_type = "qwen4_moe_text"

    def __init__(self, layer_types=None, **kwargs):
        rope = kwargs.get("rope_parameters") or {}
        if "rope_theta" in rope:
            kwargs.setdefault("rope_theta", rope["rope_theta"])
        super().__init__(**kwargs)
        self.layer_types = layer_types

    @property
    def layers_block_type(self):
        if self.layer_types is None:
            return super().layers_block_type
        if len(self.layer_types) != self.num_hidden_layers or not set(
            self.layer_types
        ) <= {"full_attention", "linear_attention"}:
            raise ValueError("Unsupported Qwen4 MoE layer layout")
        return ["attention" if t == "full_attention" else t for t in self.layer_types]


class Qwen4MoeVisionConfig(Qwen3_5VisionConfig):
    model_type = "qwen4_moe_vision"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


class Qwen4MoeConfig(Qwen3_5Config):
    model_type = "qwen4_moe"
    sub_configs = {
        "text_config": Qwen4MoeTextConfig,
        "vision_config": Qwen4MoeVisionConfig,
    }

    # Keep Qwen3_5Config's nested config conversion under transformers-kt.
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
