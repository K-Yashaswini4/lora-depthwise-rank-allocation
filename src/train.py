"""Checkpointed training loop, evaluation helpers, and multi-GPU process launcher."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch

from .data import Sample, batches, load_banking77
from .schedules import build_model


@torch.no_grad()
def predict(model: torch.nn.Module, data: Sequence[Sample], pad_token_id: int, device: str = "cuda") -> List[int]:
    """Run FP16 autocast evaluation and return argmax class predictions."""
    model.eval()
    preds: List[int] = []
    use_amp = device.startswith("cuda")
    for x, mask, _ in batches(data, list(range(len(data))), 64, pad_token_id, device=device):
        if use_amp:
            with torch.autocast("cuda", dtype=torch.float16):
                preds.extend(model(input_ids=x, attention_mask=mask).logits.argmax(-1).tolist())
        else:
            preds.extend(model(input_ids=x, attention_mask=mask).logits.argmax(-1).tolist())
    model.train()
    return preds


def accuracy(preds: Sequence[int], data: Sequence[Sample]) -> float:
    return float(np.mean([p == y for p, (_, y) in zip(preds, data)]))


def run_one(method: str, seed: int, cfg: dict, out_dir: Path) -> None:
    """Train and evaluate a single (method, seed) run with atomic checkpoint resume."""
    from sklearn.metrics import f1_score
    from transformers import get_linear_schedule_with_warmup, set_seed

    run_dir = out_dir / f"{method}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "result.json").exists():
        print(f"Skipping finished run: {run_dir.name}", flush=True)
        return

    train_data, val_data, test_data, labels, tok = load_banking77(
        dataset_name=cfg["dataset"],
        model_name=cfg["model"],
        max_length=cfg["max_length"],
        shots_per_class=cfg["shots_per_class"],
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)  # identical classification-head initialization across methods
    model, ranks = build_model(
        method=method,
        model_name=cfg["model"],
        num_labels=len(labels),
        pad_token_id=tok.pad_token_id,
        avg_rank=cfg["avg_rank"],
        alpha_ratio=cfg["alpha_ratio"],
    )
    model.to(device).train()

    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    head = [p for n, p in trainable.items() if "score" in n]
    lora = [p for n, p in trainable.items() if "score" not in n]
    groups = [{"params": head, "lr": cfg["head_lr"]}]
    if lora:
        groups.append({"params": lora, "lr": cfg["lora_lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])

    # Identical mini-batch ordering across all methods for a given seed
    rng = np.random.default_rng(seed)
    plan = []
    for _ in range(cfg["epochs"]):
        order = rng.permutation(len(train_data))
        plan.extend(order[s : s + cfg["batch_size"]] for s in range(0, len(order), cfg["batch_size"]))

    sched = get_linear_schedule_with_warmup(opt, len(plan) // 10, len(plan))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step, history, seconds = 0, [], 0.0
    ckpt = run_dir / "checkpoint.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        with torch.no_grad():
            for n, p in trainable.items():
                p.copy_(state["weights"][n])
        for obj, key in ((opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(state[key])
        step, history, seconds = state["step"], state["history"], state["seconds"]
        print(f"resumed at step {step}", flush=True)

    start = time.time()
    while step < len(plan):
        x, mask, y = next(batches(train_data, plan[step], len(plan[step]), tok.pad_token_id, device=device))
        if use_amp:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=x, attention_mask=mask).logits
        else:
            logits = model(input_ids=x, attention_mask=mask).logits
        loss = torch.nn.functional.cross_entropy(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad()
        step += 1

        if step % cfg["save_steps"] == 0 or step == len(plan):
            val_acc = accuracy(predict(model, val_data, tok.pad_token_id, device=device), val_data)
            history.append({"step": step, "loss": float(loss.item()), "val_acc": val_acc})
            torch.save(
                {
                    "weights": {n: p.detach().cpu() for n, p in trainable.items()},
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                    "step": step,
                    "history": history,
                    "seconds": seconds + time.time() - start,
                },
                run_dir / "tmp.pt",
            )
            os.replace(run_dir / "tmp.pt", ckpt)
            print(f"step {step}/{len(plan)} loss {loss.item():.3f} val_acc {val_acc:.4f}", flush=True)

    preds = predict(model, test_data, tok.pad_token_id, device=device)
    result = {
        "method": method,
        "seed": seed,
        "ranks": ranks,
        "preds": preds,
        "history": history,
        "test_acc": accuracy(preds, test_data),
        "test_macro_f1": float(f1_score([y for _, y in test_data], preds, average="macro")),
        "trainable_params": sum(p.numel() for p in trainable.values()),
        "train_minutes": (seconds + time.time() - start) / 60.0,
    }
    if method != "base":
        model.save_pretrained(run_dir / "adapter")
    (run_dir / "tmp.json").write_text(json.dumps(result), encoding="utf-8")
    os.replace(run_dir / "tmp.json", run_dir / "result.json")
    print(f"DONE test_acc {result['test_acc']:.4f}", flush=True)


def detect_num_gpus() -> int:
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        return sum(line.startswith("GPU ") for line in out.splitlines())
    except (FileNotFoundError, subprocess.SubprocessError):
        return 1 if torch.cuda.is_available() else 0


def _last_lines(log_path: Path, n: int = 1) -> str:
    if not log_path.exists():
        return ""
    lines = log_path.read_text(errors="replace").strip().splitlines()
    return "\n".join(lines[-n:])


def launch_all(methods: List[str], seeds: List[int], cfg: dict, out_dir: Path, n_gpus: int | None = None) -> None:
    """Schedule all (method, seed) runs as isolated subprocesses across available GPUs."""
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = logs_dir / "cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    if n_gpus is None:
        n_gpus = max(1, detect_num_gpus())

    queue = deque((m, s) for s in seeds for m in methods)
    free = list(range(n_gpus))
    running: dict[int, tuple[str, subprocess.Popen, Path]] = {}
    failed: List[str] = []

    use_posix_pg = hasattr(os, "killpg")
    try:
        while queue or running:
            while queue and free:
                method, seed = queue.popleft()
                gpu = free.pop(0)
                name = f"{method}_seed{seed}"
                log_path = logs_dir / f"{name}.log"
                env = {**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg", "TOKENIZERS_PARALLELISM": "false"}
                if detect_num_gpus() > 0:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                cmd = [
                    sys.executable,
                    "-m",
                    "src.train",
                    "--worker",
                    "--method",
                    method,
                    "--seed",
                    str(seed),
                    "--cfg-path",
                    str(cfg_path),
                    "--out-dir",
                    str(out_dir),
                ]
                with open(log_path, "a", encoding="utf-8") as log_f:
                    popen_kw = {"env": env, "stdout": log_f, "stderr": subprocess.STDOUT}
                    if use_posix_pg:
                        popen_kw["start_new_session"] = True
                    proc = subprocess.Popen(cmd, **popen_kw)
                running[gpu] = (name, proc, log_path)
                print(f"[GPU {gpu}] started {name}", flush=True)

            time.sleep(30)
            for gpu, (name, proc, log_path) in list(running.items()):
                if proc.poll() is None:
                    print(f"[GPU {gpu}] {name}: {_last_lines(log_path)[-150:]}", flush=True)
                    continue
                del running[gpu]
                free.append(gpu)
                if proc.returncode:
                    failed.append(name)
                    print(f"FAILED {name}:\n{_last_lines(log_path, 30)}", flush=True)
                else:
                    print(f"[GPU {gpu}] finished {name}", flush=True)
    finally:
        for _, proc, _ in running.values():
            if proc.poll() is None:
                if use_posix_pg:
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()

    if failed:
        raise RuntimeError(f"Failed runs: {failed}. Finished runs are kept.")


def _worker_cli() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cfg-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.cfg_path.read_text(encoding="utf-8"))
    run_one(args.method, args.seed, cfg, args.out_dir)


if __name__ == "__main__":
    _worker_cli()
