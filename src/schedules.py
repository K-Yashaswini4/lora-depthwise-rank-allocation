"""Depth-wise LoRA rank schedule definitions and exact parameter-parity model builder."""

from __future__ import annotations

from typing import List, Tuple

import torch

MODULES = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


def rank_schedule(method: str, n_layers: int, avg_rank: int) -> List[int]:
    """
    Construct a budget-matched depth-wise LoRA rank schedule across n_layers transformer blocks.

    Layers are partitioned into four equal stages:
      - uniform:    [r_bar, r_bar, r_bar, r_bar]
      - increasing: [r_bar/4, 3*r_bar/4, 5*r_bar/4, 7*r_bar/4]
      - decreasing: [7*r_bar/4, 5*r_bar/4, 3*r_bar/4, r_bar/4]

    Since (1 + 3 + 5 + 7) / 4 = 4, all three schedules have the exact same mean rank r_bar
    and identical total trainable parameter count.
    """
    assert n_layers % 4 == 0 and avg_rank % 4 == 0, "need n_layers and avg_rank divisible by 4"
    if method == "uniform":
        return [avg_rank] * n_layers
    if method not in ("increasing", "decreasing"):
        raise ValueError(f"Unknown schedule method: {method}")
    groups = [(avg_rank // 4) * m for m in (1, 3, 5, 7)]
    ranks = [r for r in groups for _ in range(n_layers // 4)]
    return ranks if method == "increasing" else ranks[::-1]


def verify_schedule_parity(n_layers: int = 24, avg_rank: int = 4, hidden_size: int = 896,
                           kv_size: int = 128, intermediate_size: int = 4864, num_labels: int = 77) -> dict:
    """Analytically verify exact trainable parameter counts across schedules (defaults = Qwen2.5-0.5B)."""
    per_layer_dim_sum = (
        (hidden_size + hidden_size)          # q_proj
        + (hidden_size + kv_size)            # k_proj
        + (hidden_size + kv_size)            # v_proj
        + (hidden_size + hidden_size)        # o_proj
        + (hidden_size + intermediate_size)  # gate_proj
        + (hidden_size + intermediate_size)  # up_proj
        + (intermediate_size + hidden_size)  # down_proj
    )
    head_params = hidden_size * num_labels
    counts = {"base": head_params}
    for m in ("uniform", "increasing", "decreasing"):
        ranks = rank_schedule(m, n_layers, avg_rank)
        lora_params = sum(r * per_layer_dim_sum for r in ranks)
        counts[m] = head_params + lora_params
    assert counts["uniform"] == counts["increasing"] == counts["decreasing"]
    return {"per_layer_dim_sum": per_layer_dim_sum, "head_params": head_params, "counts": counts}


def build_model(
    method: str,
    model_name: str,
    num_labels: int,
    pad_token_id: int,
    avg_rank: int = 4,
    alpha_ratio: float = 2.0,
) -> Tuple[torch.nn.Module, List[int]]:
    """Build Qwen2.5 sequence classifier with either frozen backbone (base) or scheduled LoRA."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels, torch_dtype=torch.float32
    )
    model.config.pad_token_id = pad_token_id
    model.config.use_cache = False

    if method == "base":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("score")
        return model, []

    ranks = rank_schedule(method, model.config.num_hidden_layers, avg_rank)
    pattern = {f"layers.{i}.{m}": r for i, r in enumerate(ranks) for m in MODULES}
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="SEQ_CLS",
            r=avg_rank,
            lora_alpha=int(avg_rank * alpha_ratio),
            target_modules=[m.split(".")[-1] for m in MODULES],
            lora_dropout=0.0,
            rank_pattern=pattern,
            alpha_pattern={k: int(r * alpha_ratio) for k, r in pattern.items()},
        ),
    )

    # Verify PEFT actually applied the requested per-layer rank schedule
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and "default" in module.lora_A:
            layer = int(name.split("layers.")[1].split(".")[0])
            assert module.lora_A["default"].weight.shape[0] == ranks[layer], name

    return model, ranks


if __name__ == "__main__":
    info = verify_schedule_parity()
    print("Rank schedules (Qwen2.5-0.5B, 24 layers, avg_rank=4):")
    for m in ("uniform", "increasing", "decreasing"):
        print(f"  {m:<11}: {rank_schedule(m, 24, 4)}")
    print(f"Per-layer sum(d_in + d_out): {info['per_layer_dim_sum']:,}")
    print(f"Head params (896 x 77):      {info['head_params']:,}")
    print(f"Total trainable params:      {info['counts']}")
