# Methodology

Longer-form notes on WHY the choices in this repo look the way they do. Written for a reviewer who wants to decide in 5 minutes whether the authors knew what they were doing.

---

## 1. Why 1.5B and not 7B

Phase 1 trains Qwen2.5-1.5B-Instruct, not 7B or 72B. Three reasons, in order of weight:

1. **Reproducibility.** One A100 80 GB or one H100 80 GB is enough. A 7B full-parameter run requires 4x A100 and most readers do not have that. A 1.5B LoRA run is a one-GPU, four-to-seven-hour reproduction.
2. **Iteration speed.** Hyperparameter tuning on 7B costs 4x the GPU hours. At 1.5B I can afford to be wrong about the LR schedule, the LoRA rank, and the reward weights, and fix each wrong guess within one wall-clock day.
3. **Methodology first, scale second.** If GRPO on 1.5B produces a measurable positive delta over SFT, scaling to 7B is a cost-only decision. If GRPO on 1.5B produces nothing, a 7B run will not fix that, it will just hide the null signal behind noise from a bigger model.

The pre-registered promotion criterion for Phase 2 (7B) is **non-trivial Phase 1 delta** (see "Success criteria" below). Without a positive Phase 1 signal, Phase 2 is deferred, not scaled anyway.

---

## 2. Why Mind2Web

Mind2Web ships 2.3K expert trajectories across 137 real websites, released by OSU NLP in NeurIPS 2023. Chosen over the alternatives for four reasons:

- **Already-tokenized ground truth.** Each trajectory step carries a `pos_candidates` list; the first entry is the labeled correct element with a stable `backend_node_id`. No LLM-as-judge is needed for the reward, which keeps the signal deterministic and the training loop fast.
- **Breadth, not depth.** 137 websites is wide enough that a policy can generalize beyond any one site's DOM idioms. Training on a single-site dataset (e.g., WebShop) tends to collapse to memorization at 1.5B.
- **Compact enough for one GPU.** Post-cleaning, 2.3K trajectories at 8K-token HTML truncation fits in ~400 MB JSONL. Three epochs of SFT on that volume converges in ~1-2 hours on A100.
- **Public leaderboard.** Comparison is possible against prior work without running their models.

Deferred to Phase 2: **WebArena** (live browser, more realistic reward), **VisualWebArena** (screenshot-based), **AgentBench** (multi-task agent eval).

---

## 3. Why GRPO specifically

GRPO (Group Relative Policy Optimization, Shao et al. 2024, DeepSeekMath) is the default choice over PPO and DPO for three reasons that happen to line up for this problem:

- **No value head.** PPO needs a separate critic model trained alongside the policy. Skipping the critic saves memory (≈ one extra 1.5B model worth of activations) and removes one axis of hyperparameter tuning.
- **Group-relative advantage.** Instead of a learned baseline, GRPO normalizes rewards within a group of K samples per prompt. With K=4 this means I can estimate advantage without state-value regression. For a sparse-ish reward like action-match, within-group normalization is less noisy than absolute reward targeting.
- **KL to a fixed reference policy.** The SFT checkpoint is frozen as the reference; GRPO cannot drift too far. This is exactly the behavior I want for a stage-2 refinement: do not undo the expert-demonstration prior, just preference-weight it.

Why not DPO: DPO needs preference pairs. I have expert demonstrations, not pairwise rankings. Building pairs by sampling the SFT policy and re-ranking with a reward model would work, but it adds a layer of synthetic-pair generation that has its own biases, and I chose to spend that complexity budget elsewhere.

---

## 4. The reward function is deterministic on purpose

The reward function in `src/reward/task_reward.py` is pure, bounded `[0, 1]`, four tiers, zero I/O. Deliberate choices:

- **No LLM-as-judge.** A deterministic reward makes Phase 1 reproducible across random seeds. An LLM-as-judge reward is cheaper to design but harder to attribute: did the model get better, or did the judge happen to drift between runs?
- **Four tiers, not continuous.** Element id edit-distance would be a continuous reward, but element ids are opaque strings. Edit-distance between `btn_buy_123` and `btn_cancel_456` is noise, not signal.
- **Partial credit at 0.3.** A policy that clicks the wrong button is strictly better than a policy that types random text into a button. The 0.3 tier (correct action type, wrong element) gives the training signal a non-zero gradient on these mostly-right responses.
- **Syntactic credit at 0.1.** Even a wrong action that parses is better than a hallucinated free-form response. 0.1 keeps the policy anchored to the four primitives even when it cannot pick the right one.

**Honest limitation:** the reward is a proxy for task completion, not task completion itself. A policy that scores 0.6 on every step can still fail the end-to-end user task because the predicted action does not change the page state in the way the ground-truth action would have. Fixing this requires live browser rollouts, which is Phase 2.

---

## 5. Pre-registered ablation plan

Running these ablations from the same seed and same training data lets a reviewer check whether any one knob was doing the real work. Honest discipline: write down the ablations BEFORE seeing the numbers, so there is no post-hoc narrative.

| # | Variant | What changes | Measured on |
|---|---|---|---|
| A1 | Baseline SFT | Full LoRA SFT, no RL | held-out test |
| A2 | GRPO (reported) | SFT + 500 GRPO steps, sparse reward, K=4 | held-out test |
| A3 | GRPO, K=8 | Same as A2 but 8 samples per prompt | held-out test |
| A4 | SFT + longer | SFT for 6 epochs instead of 3 | held-out test |
| A5 | GRPO, higher KL | β=0.1 instead of 0.04 | held-out test |

**Headline PR reports A1 vs A2 only.** A3-A5 land in a follow-up ablation PR if A2 shows a positive delta. If A2 is flat, A3-A5 are skipped (chasing a null signal is not methodology).

**Null-result promise:** if A2 ≤ A1 within noise (say, ±1 percentage point exact-match), the README `## Phase 1 measured results` section documents that honestly instead of rerunning until a positive number appears. Explicitly: we do NOT seed-hunt.

---

## 6. Success criteria (pre-registered)

Phase 1 is a success if ALL of the following hold:

1. SFT improves exact-match on held-out test by at least **10 percentage points** over the Qwen2.5-1.5B base.
2. GRPO improves exact-match on held-out test by at least **3 percentage points** over SFT, OR GRPO improves average reward by at least **0.02** (whichever is more sensitive given the measured SFT ceiling).
3. Routing-decision latency (inference time per step via vLLM) is under 50 ms at bf16 on A100, excluding the first token.
4. `python scripts/publish.py --dry-run` produces a self-contained model card with real numbers.

Phase 1 is a **documented null result** (still shippable, still CV-worthy) if (1) holds but (2) does not. The methodology is the artifact, not the positive number.

Phase 1 is a **failure to retract** if (1) does not hold. That would mean the SFT loop itself is miscalibrated; the right response is to fix SFT before touching GRPO, not to publish bad numbers.

---

## 7. What makes this reproducible

- **Fixed seed (42) threaded through.** `transformers.set_seed`, `random.seed`, `accelerate` seeding in both trainers.
- **Deterministic eval.** Temperature 0, greedy decode, fixed held-out split.
- **Pinned deps.** `pyproject.toml` pins torch, transformers, trl, peft, datasets, accelerate to explicit minor versions. No `>=` floaters.
- **Containerized-training-ready.** The `scripts/full_pipeline.sh` runner takes no arguments; a fresh checkout + `pip install -e .` + `huggingface-cli login` + `bash scripts/full_pipeline.sh` is the whole runbook.
- **CPU-safe code path.** `scripts/cpu_smoke.py` exercises SFT + GRPO + eval end-to-end against a tiny random Llama in ~30 seconds on a laptop. Any API drift (TRL version, transformers Trainer kwargs, LoRA target-module mismatch) surfaces before the real GPU run burns queue time.

---

## 8. What this is NOT a replication of

- NOT a reproduction of the Mind2Web paper's reported numbers. They train different models (GPT-3.5/4 variants plus a classification head). Our model is a Qwen2.5-1.5B causal LM; our task framing is action generation, not element classification. Numbers are not directly comparable to their leaderboard.
- NOT a reproduction of DeepSeekMath's GRPO results. Same technique, totally different domain and reward shape.
- NOT a reproduction of SFT-only Mind2Web agents from prior work. Our SFT baseline is the FIRST number we report, not an external claim.

---

## References

- Mind2Web: Deng et al., *Mind2Web: Towards a Generalist Agent for the Web*, NeurIPS 2023.
- GRPO: Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024.
- Qwen2.5: Qwen Team, *Qwen2.5 Technical Report*, 2024.
- PEFT LoRA: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
