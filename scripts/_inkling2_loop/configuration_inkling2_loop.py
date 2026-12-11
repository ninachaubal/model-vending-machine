from __future__ import annotations

from typing import Any
import transformers.configuration_utils as _cu
from transformers.configuration_utils import PreTrainedConfig

if "hybrid_sliding" not in _cu.ALLOWED_LAYER_TYPES:
    _cu.ALLOWED_LAYER_TYPES = tuple(_cu.ALLOWED_LAYER_TYPES) + ("hybrid_sliding",)


class Inkling2LoopTextConfig(PreTrainedConfig):
    model_type = "inkling2_loop_text"
    base_config_key = "text_config"
    attribute_map = {
        "sliding_window": "sliding_window_size",
        "num_local_experts": "n_routed_experts",
        "sconv_kernel_size": "conv_kernel_size",
        "model_max_length": "max_position_embeddings",
        "intermediate_size": "moe_intermediate_size",
        "routed_scaling_factor": "route_scale",
    }

    def __init__(
        self,
        vocab_size: int = 201024,
        unpadded_vocab_size: int = 200058,
        hidden_size: int = 2304,
        num_hidden_layers: int = 24,
        num_attention_heads: int = 24,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        swa_num_attention_heads: int = 24,
        swa_num_key_value_heads: int = 8,
        swa_head_dim: int = 128,
        sliding_window_size: int = 1024,
        d_rel: int = 16,
        rel_extent: int = 1024,
        log_scaling_n_floor: int = 8192,
        log_scaling_alpha: float = 0.1,
        layer_types: list[str] | None = None,
        max_position_embeddings: int = 1048576,
        rms_norm_eps: float = 1e-6,
        conv_kernel_size: int = 4,
        hidden_act: str = "silu",
        moe_intermediate_size: int = 1152,
        n_routed_experts: int = 128,
        num_experts_per_tok: int = 8,
        route_scale: float = 8.0,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = 200006,
        qk_l2_clip_threshold: float = 22.627416997969522,
        rel_l2_clip_threshold: float = 8.0,
        n_layers_per_attn_res_block: int = 6,
        mlp_gate_softcap: float = 4.0,
        mlp_up_softcap: float = 25.0,
        final_logit_softcapping: float = 30.0,
        scoring_func: str = "sigmoid",
        use_cache: bool = True,
        loop_layer_index_start: int = 6,
        loop_layer_index_end: int = 18,
        loop_num_passes: int = 3,
        loop_gate_rank: int = 64,
        loop_config: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if "sconv_kernel_size" in kwargs:
            conv_kernel_size = kwargs.pop("sconv_kernel_size")
        if "intermediate_size" in kwargs:
            moe_intermediate_size = kwargs.pop("intermediate_size")
        if "model_max_length" in kwargs:
            max_position_embeddings = kwargs.pop("model_max_length")
        if loop_config is not None:
            loop_layer_index_start = loop_config.get("core_start", loop_layer_index_start)
            loop_layer_index_end = loop_config.get("core_end", loop_layer_index_end)
            loop_num_passes = loop_config.get("num_passes", loop_num_passes)
            loop_gate_rank = loop_config.get("gate_rank", loop_gate_rank)

        self.vocab_size = vocab_size
        self.unpadded_vocab_size = unpadded_vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.swa_num_attention_heads = swa_num_attention_heads
        self.swa_num_key_value_heads = swa_num_key_value_heads
        self.swa_head_dim = swa_head_dim
        self.sliding_window_size = sliding_window_size
        self.d_rel = d_rel
        self.rel_extent = rel_extent
        self.log_scaling_n_floor = log_scaling_n_floor
        self.log_scaling_alpha = log_scaling_alpha
        self.layer_types = layer_types or [
            "hybrid" if (i + 1) % 6 == 0 else "hybrid_sliding" for i in range(num_hidden_layers)
        ]
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.conv_kernel_size = conv_kernel_size
        self.hidden_act = hidden_act
        self.moe_intermediate_size = moe_intermediate_size
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.route_scale = route_scale
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.qk_l2_clip_threshold = qk_l2_clip_threshold
        self.rel_l2_clip_threshold = rel_l2_clip_threshold
        self.n_layers_per_attn_res_block = n_layers_per_attn_res_block
        self.mlp_gate_softcap = mlp_gate_softcap
        self.mlp_up_softcap = mlp_up_softcap
        self.final_logit_softcapping = final_logit_softcapping
        self.scoring_func = scoring_func
        self.use_cache = use_cache
        self.number_of_conv_states = 4
        self.loop_layer_index_start = loop_layer_index_start
        self.loop_layer_index_end = loop_layer_index_end
        self.loop_num_passes = loop_num_passes
        self.loop_gate_rank = loop_gate_rank
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )

    def validate_layer_type(self) -> None:
        return None

    @property
    def total_num_hidden_layers(self) -> int:
        num_loop_layers = self.loop_layer_index_end - self.loop_layer_index_start
        return self.num_hidden_layers + (self.loop_num_passes - 1) * num_loop_layers


class Inkling2LoopConfig(PreTrainedConfig):
    model_type = "inkling2_loop"

    def __init__(
        self,
        text_config: dict[str, Any] | Inkling2LoopTextConfig | None = None,
        vision_config: dict[str, Any] | None = None,
        image_token_id: int = 200054,
        **kwargs: Any,
    ) -> None:
        if isinstance(text_config, dict):
            self.text_config = Inkling2LoopTextConfig(**text_config)
        elif text_config is None:
            self.text_config = Inkling2LoopTextConfig()
        else:
            self.text_config = text_config
        self.vision_config = vision_config
        self.image_token_id = image_token_id
        super().__init__(**kwargs)
