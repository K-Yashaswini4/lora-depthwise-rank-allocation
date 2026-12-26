"""End-to-end runner for budget-matched depth-wise LoRA rank schedules on Banking77."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from src.analyze import analyze_and_plot
from src.data import load_banking77
from src.schedules import verify_schedule_parity
from src.train import detect_num_gpus, launch_all

DEFAULT_CFG = {
    "model": "Qwen/Qwen2.5-0.5B",
    "dataset": "mteb/banking77",
    "avg_rank": 4,       # multiple of 4; avg_rank=4 gives stages [1, 3, 5, 7]
    "alpha_ratio": 2.0,
    "epochs": 5,
    "batch_size": 32,
    "max_length": 128,
    "lora_lr": 2e-4,
    "head_lr": 1e-3,
    "weight_decay": 0.01,
    "save_steps": 200,
    "shots_per_class": None,
}
DEFAULT_SEEDS = [42, 13, 77]
METHODS = ["base", "uniform", "increasing", "decreasing"]


def resolve_out_dir(cfg: dict, base_root: Path | None = None) -> Path:
    if base_root is not None:
        root = base_root
    elif os.path.exists("/kaggle/working"):
        root = Path("/kaggle/working/lora_cls_outputs")
    else:
        root = Path("lora_cls_outputs")

    if not root.exists() and os.path.exists("/kaggle/input"):
        old = sorted(Path("/kaggle/input").glob("**/lora_cls_outputs"))
        if old:
            shutil.copytree(old[-1], root)
            print(f"Restored checkpoints from {old[-1]}")

    exp_hash = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    out_dir = root / f"exp_{exp_hash}"
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Depth-wise LoRA rank schedules on Banking77.")
    parser.add_argument("--model", type=str, default=DEFAULT_CFG["model"])
    parser.add_argument("--dataset", type=str, default=DEFAULT_CFG["dataset"])
    parser.add_argument("--avg-rank", type=int, default=DEFAULT_CFG["avg_rank"])
    parser.add_argument("--alpha-ratio", type=float, default=DEFAULT_CFG["alpha_ratio"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_CFG["epochs"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CFG["batch_size"])
    parser.add_argument("--max-length", type=int, default=DEFAULT_CFG["max_length"])
    parser.add_argument("--lora-lr", type=float, default=DEFAULT_CFG["lora_lr"])
    parser.add_argument("--head-lr", type=float, default=DEFAULT_CFG["head_lr"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_CFG["weight_decay"])
    parser.add_argument("--save-steps", type=int, default=DEFAULT_CFG["save_steps"])
    parser.add_argument("--shots-per-class", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--methods", type=str, nargs="+", default=METHODS)
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    return parser.parse_args()


def main() -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args = parse_args()
    cfg = {
        "model": args.model,
        "dataset": args.dataset,
        "avg_rank": args.avg_rank,
        "alpha_ratio": args.alpha_ratio,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "lora_lr": args.lora_lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "save_steps": args.save_steps,
        "shots_per_class": args.shots_per_class,
    }

    if cfg["model"] == "Qwen/Qwen2.5-0.5B" and cfg["avg_rank"] == 4:
        verify_schedule_parity()

    out_dir = resolve_out_dir(cfg, args.out_root)
    n_gpus = args.num_gpus if args.num_gpus is not None else max(1, detect_num_gpus())
    print(f"Experiment dir: {out_dir.resolve()} | GPUs: {n_gpus} | Seeds: {args.seeds}")

    # Pre-fetch dataset & model snapshot once before spawning parallel workers
    from huggingface_hub import snapshot_download

    train_data, val_data, test_data, labels, _ = load_banking77(
        dataset_name=cfg["dataset"],
        model_name=cfg["model"],
        max_length=cfg["max_length"],
        shots_per_class=cfg["shots_per_class"],
    )
    print(f"classes={len(labels)} train={len(train_data)} val={len(val_data)} test={len(test_data)}")

    if not args.skip_train:
        snapshot_download(cfg["model"], allow_patterns=["*.json", "*.safetensors", "*.txt"])
        launch_all(args.methods, args.seeds, cfg, out_dir, n_gpus=n_gpus)

    if not args.skip_analysis:
        summary, diffs, top = analyze_and_plot(out_dir, args.methods, args.seeds, test_data, labels)
        print("\n=== SUMMARY ===")
        print(summary.round(4).to_string())
        print("\n=== PAIRWISE BOOTSTRAP DIFFERENCES (95% CI, percentage points) ===")
        print(diffs.round(2).to_string(index=False))
        print("\n=== TOP 10 INTENTS BY SCHEDULE SPREAD ===")
        print(top.round(1).to_string())


if __name__ == "__main__":
    main()
