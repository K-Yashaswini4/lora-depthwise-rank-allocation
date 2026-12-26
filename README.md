# Depth-Wise LoRA Rank Allocation at a Fixed Parameter Budget

A controlled, multi-seed study of whether the way LoRA rank is distributed across transformer depth affects fine-tuning quality when the total number of trainable parameters is held exactly constant.

`Qwen/Qwen2.5-0.5B` is fine-tuned on the 77-class Banking77 intent classification benchmark (`mteb/banking77`). A frozen-backbone linear probe (`base`) is compared with three LoRA rank schedules that each have exactly 2,268,544 trainable parameters:

- **Uniform:** rank 4 in all 24 layers.
- **Increasing:** ranks 1, 3, 5 and 7 over four consecutive blocks of six layers (low rank early, high rank late).
- **Decreasing:** ranks 7, 5, 3 and 1 (high rank early, low rank late).

## Main results

| Method | Test accuracy | Macro-F1 | Trainable parameters | Training time per run | Std. over seeds |
|---|---:|---:|---:|---:|---:|
| Base (frozen backbone, linear head) | 85.81% | 0.8583 | 68,992 | 2.8 min | 0.27% |
| Uniform | 92.73% | 0.9272 | 2,268,544 | 8.0 min | 0.28% |
| Increasing | 92.59% | 0.9258 | 2,268,544 | 8.1 min | 0.33% |
| Decreasing | 92.85% | 0.9285 | 2,268,544 | 8.1 min | 0.37% |

Values are means over three seeds (42, 13, 77) on the 3,076-example test set.

- All three LoRA schedules improve on the linear probe by 6.8 to 7.0 percentage points, and the 95% bootstrap confidence intervals for these gains exclude zero.
- The schedules are statistically indistinguishable from one another. The largest difference (increasing minus decreasing, -0.26 points, 95% CI [-0.67, 0.13]) is smaller than the seed-to-seed standard deviation, and every LoRA-versus-LoRA interval contains zero.
- At this budget (average rank 4) and with full training data, uniform allocation does as well as either skewed schedule, at the same training time and memory cost.

### Paired bootstrap differences (percentage points, 5,000 resamples)

| Comparison | Difference | 95% CI |
|---|---:|---|
| Uniform - base | +6.91 | [+5.98, +7.88] |
| Increasing - base | +6.77 | [+5.84, +7.72] |
| Decreasing - base | +7.03 | [+6.09, +7.99] |
| Increasing - uniform | -0.14 | [-0.50, +0.20] |
| Decreasing - uniform | +0.12 | [-0.23, +0.47] |
| Increasing - decreasing | -0.26 | [-0.67, +0.13] |

![Rank schedules, test accuracy, validation curves and bootstrap intervals](results/plots/results.png)

The figure shows the rank assigned to each layer (top left), mean test accuracy with seed standard deviation (top right), validation accuracy over training (bottom left) and the pairwise bootstrap intervals between schedules (bottom right). LoRA passes 91% validation accuracy by step 400 (about 1.4 epochs), while the linear probe reaches about 86.5% by the end of training.

## Experimental design

### Controlled variables

For each seed, all four methods use:

- the same train, validation and test splits (9,028 / 965 / 3,076, stratified, split seed 0);
- the same classification-head initialization;
- the same mini-batch order in every epoch;
- the same optimizer settings and the same LoRA scaling ratio, $\alpha_\ell / r_\ell = 2$ in every layer;
- exactly the same number of trainable parameters across the three LoRA schedules.

Fixing $\alpha_\ell / r_\ell$ means that changing a layer's rank changes its capacity but not the effective step size of its update.

### Rank schedules

LoRA adds a low-rank update to every attention and MLP projection (`q, k, v, o, gate, up, down`) in layer $\ell$:

$$W_\ell = W_{0,\ell} + \frac{\alpha_\ell}{r_\ell}\, B_\ell A_\ell, \qquad A_\ell \in \mathbb{R}^{r_\ell \times d_{\text{in}}},\; B_\ell \in \mathbb{R}^{d_{\text{out}} \times r_\ell}.$$

The $L = 24$ layers are split into four contiguous stages $q(\ell) = \lfloor 4\ell / L \rfloor$. With average rank $\bar r = 4$, the schedules are $r_\ell = \bar r$ (uniform), $r_\ell = \tfrac{\bar r}{4}(2q(\ell) + 1)$ (increasing) and $r_\ell = \tfrac{\bar r}{4}(7 - 2q(\ell))$ (decreasing). All three satisfy $\sum_\ell r_\ell = L \bar r = 96$.

### Parameter parity

For Qwen2.5-0.5B ($d = 896$, key/value width 128, MLP width 4,864, 77 classes), the bias-free classification head has $896 \times 77 = 68{,}992$ parameters. One unit of rank in one layer costs

$$S = 2(896 + 896) + 2(896 + 128) + 3(896 + 4864) = 22{,}912$$

parameters across the seven adapted projections, so every schedule has $68{,}992 + 22{,}912 \times 96 = 2{,}268{,}544$ trainable parameters. `src/schedules.py` also checks at runtime that each adapted module has the intended rank.

### Training and evaluation

- Cross-entropy loss over the 77 intents, AdamW (weight decay 0.01), learning rates of 2e-4 for LoRA and 1e-3 for the head, gradient clipping at 1.0, FP16 mixed precision.
- 5 epochs, batch size 32, maximum length 128 (1,415 steps), with linear warmup over the first 141 steps followed by linear decay.
- Checkpoints every 200 steps. The test set is evaluated once, at the end.
- Differences between methods are estimated with a paired bootstrap over test examples (5,000 resamples), using per-example correctness averaged over the three seeds.

## Per-intent differences

![Ten intents with the largest spread between LoRA schedules](results/plots/per_intent.png)

The ten intents with the largest spread between schedules differ by 3.3 to 6.7 points (`results/per_intent_top10.csv`). Each intent has only about 40 test messages, so these spreads correspond to roughly 4 to 8 changed predictions summed over three seeds. They are consistent with noise, not with a systematic effect of rank placement.

## Limitations

- One model (Qwen2.5-0.5B), one dataset, one average rank and three seeds.
- Training loss reaches nearly zero on several LoRA runs while validation accuracy stays around 93.5 to 94.5%, so the models become overconfident without overfitting much.
- Low-data settings (for example `--shots-per-class 20`), larger models, generative tasks or adaptive rank methods such as AdaLoRA may be more sensitive to rank placement.

## Repository layout

| Path | Contents |
|---|---|
| `run_experiment.py` | Command-line runner; uses all available GPUs and resumes finished runs |
| `src/data.py` | Banking77 loading, stratified split, batching |
| `src/schedules.py` | Rank schedules, PEFT model construction, parameter-count check |
| `src/train.py` | Training worker with checkpointing and multi-GPU launcher |
| `src/analyze.py` | Aggregation, bootstrap intervals and plots |
| `notebooks/lora_rank_schedules_banking77.ipynb` | Executed notebook with all outputs |
| `results/` | Configuration, summary tables, checkpoint log, training log and figures |

## Reproducing

```bash
pip install -r requirements.txt

python -m src.schedules                                         # print schedules and verify parameter counts (no GPU needed)
python run_experiment.py --epochs 1 --shots-per-class 5 --seeds 42   # quick smoke test
python run_experiment.py                                        # full experiment (12 runs)
```

The saved results come from a single-GPU run on Kaggle (about 8 minutes per LoRA run). Checkpoints are written every 200 steps under `lora_cls_outputs/`, and completed runs are skipped when the command is rerun.

## References

1. E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," ICLR 2022.
2. I. Casanueva, T. Temčinas, D. Gerz, M. Henderson and I. Vulić, "Efficient Intent Detection with Dual Sentence Encoders," NLP4ConvAI Workshop, ACL 2020.
3. Qwen Team, "Qwen2.5 Technical Report," arXiv:2412.15115, 2024.
