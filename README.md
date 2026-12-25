# web-agent-rl

GRPO-trained small-model action policy for web navigation. A Rust-port-style narrow-scope reproduction focused on one thing: the training loop for the decision model that drives a web agent, measured on real held-out trajectories.

**Status:** Phase 1 code lands first. Measured results follow in a second PR after the training run finishes on real hardware.

**Author:** Jay Guwalani ([github.com/JayDS22](https://github.com/JayDS22))
**License:** Apache-2.0

---

## What this is / What this is NOT

**This IS:**
- A small-model GRPO fine-tune (Qwen2.5-1.5B-Instruct) trained on static web-navigation trajectories from [Mind2Web](https://huggingface.co/datasets/osunlp/Mind2Web).
- A pipeline with three measured artifacts: base, SFT, and GRPO checkpoints, scored on held-out 500 trajectories.
- Deterministic eval, deterministic reward, reproducible from `bash scripts/full_pipeline.sh` given one 80 GB GPU.

**This is NOT:**
- A live-browser agent. The policy predicts a single next action per step given task + HTML snapshot + action history. Live-browser rollout is Phase 2.
- A 7B model. Phase 1 is deliberately 1.5B to keep iteration fast and reproducible on a single GPU. Phase 2 scales the methodology.
- An RLHF pipeline. The reward is a deterministic element-match score, not an LLM-as-judge or human-preference signal. That is Phase 2.
- A benchmark of foundation models. This is a methodology artifact: it trains one base model with three stages (base → SFT → GRPO) and reports the deltas between them.

---

## Why this exists

Agent-engineering job descriptions at Perplexity, xAI Agent Infra, Anthropic Agents, OpenAI Agents, and Cursor converge on four skill rails. This repo is the fourth leg:

| Rail | Representative artifact |
|---|---|
| Harness engineering | [`hpc-llm-bench`](https://github.com/JayDS22/hpc-llm-bench), [`claude-tool-use-eval`](https://github.com/JayDS22) |
| Agent-skills / plugin architecture | [`apap-mcp-service-layer`](https://github.com/JayDS22/apap-mcp-service-layer), [`accord-project-mcp`](https://github.com/JayDS22) |
| Browser automation | [`comet-shaped-web-agent`](https://github.com/JayDS22) |
| **Model training + RL** (this repo) | Phase 1: Qwen2.5-1.5B SFT + GRPO on Mind2Web |

The scope is small on purpose. Phase 1 proves the pipeline against a public dataset with a deterministic reward, one GPU, under a day of wall-clock. Phase 2 scales. Methodology discipline (pre-registered ablations, honest null-result path) is documented in [`METHODOLOGY.md`](./METHODOLOGY.md) rather than retrofitted after results come in.

---

## Pipeline

```
Mind2Web dataset -> trajectory JSONL
                    |
                    v
Qwen2.5-1.5B-Instruct -- LoRA SFT --> SFT checkpoint
                                          |
                                          v
                                  LoRA GRPO ----> GRPO checkpoint
                                  (ref: SFT)         |
                                                     v
                                               held-out eval
                                                     |
                                                     v
                                          results/scorecard.md
```

Reward function (deterministic, bounded `[0, 1]`):

| Condition | Reward |
|---|---|
| Predicted action matches ground-truth element AND action-type | 0.6 |
| Action-type correct but element wrong | 0.3 |
| Action is syntactically valid (parses as `click(id)` / `type(id, text)` / `scroll(dir)` / `submit()`) | 0.1 |
| Otherwise | 0.0 |

See `src/reward/task_reward.py` for the implementation and `tests/unit/test_reward.py` for the five tier cases.

---

## Project structure

```
web-agent-rl/
  pyproject.toml            Python 3.11+, strict mypy, ruff
  README.md                 this file
  src/
    data/mind2web.py        HF loader, HTML cleaner, JSONL writer
    reward/task_reward.py   pure reward function, [0,1] bounded
    train/sft.py            LoRA SFT via transformers.Trainer
    train/grpo.py           LoRA GRPO via trl.GRPOTrainer
    eval/completion_rate.py held-out scorer, writes results JSON
    serve/vllm_server.sh    vLLM OpenAI-compatible server launcher
  scripts/
    full_pipeline.sh        download -> sft -> grpo -> eval
    publish.py              merge LoRA, push to HF Hub
  tests/
    unit/                   pure-Python unit tests (no GPU)
    integration/            vLLM smoke (gated via pytest marker)
    fixtures/               10 Mind2Web trajectories for CI
  configs/                  hyperparam YAMLs (SFT, GRPO, eval)
  results/                  scorecard.md + raw JSON (committed after training)
```

---

## Quick start

**Local (no GPU, code-only):**

```bash
pip install -e ".[dev]"
pytest -m "not gpu"            # unit tests only
ruff check . && ruff format --check .
mypy src tests
```

**CPU dry-run of the full training path (no GPU, exercises SFT + GRPO + eval end-to-end against a tiny random model and the fixture trajectories; ~30 s, catches API drift before you burn GPU time):**

```bash
python -m venv .venv-smoke
source .venv-smoke/bin/activate
pip install -e .
WANDB_MODE=disabled python scripts/cpu_smoke.py
```

**Full pipeline (requires 1x A100 80 GB or 1x H100 80 GB):**

```bash
huggingface-cli login
wandb login
bash scripts/full_pipeline.sh
```

Expected wall-clock: 4-6 hours on H100, 5-7 hours on A100 80 GB (data prep 2 min, SFT 1-2h, GRPO 2-3h, eval 30 min).

**On cloud GPU via Modal (primary launcher, ~$10-12 one-shot):**

```bash
pip install modal
modal token new
modal secret create huggingface-secret HF_TOKEN=<your-hf-read-token>
# wandb-secret is optional; pipeline defaults to WANDB_MODE=disabled
modal run scripts/modal_train.py
```

A100 40 GB on Modal is ~$1.78/hr; the full pipeline costs ~$10-12 for 5-7 hours and fits inside Modal's $30/month free credit. Checkpoints + HF cache + results persist across runs in a Modal volume so a preempted run can resume. Retrieve artifacts after completion:

```bash
modal volume get web-agent-rl-results / ./results
modal volume get web-agent-rl-checkpoints / ./checkpoints
```

**On UMD Zaratan HPC (Slurm, requires PI allocation SU budget):**

One-time setup on the login node from the checkout root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
huggingface-cli login
wandb login
mkdir -p results/logs
```

Submit (every run; pass the allocation at submit time, InfraRL convention):

```bash
sbatch --account=YOUR_ACCOUNT sbatch/train.slurm
squeue -u $USER
tail -f results/logs/web-agent-rl-<jobid>.out
```

`sbatch/train.slurm` is parameterized for the Zaratan `gpu` partition with `--gres=gpu:a100:1`, routes HF/wandb caches to `/scratch/zt1/project/$SLURM_JOB_ACCOUNT/user/$USER/` (Zaratan home quota is too small for a 1.5B base model + checkpoints), picks up the interpreter from `.venv/bin/python` (or `$CONDA_PREFIX` or `$WEBAGENTRL_PYTHON`), and fails fast on the compute node with a clear message if HuggingFace auth is missing.

---

## Hyperparameters (Phase 1)

| Stage | Base model | LoRA rank | LR | Batch | Grad accum | Steps/Epochs | Precision |
|---|---|---|---|---|---|---|---|
| SFT | Qwen2.5-1.5B-Instruct | 16 (α=32) | 5e-5 cosine | 4 | 4 | 3 epochs | bf16 |
| GRPO | SFT checkpoint | 16 (α=32) | 1e-6 | 2 | 8 | 500 steps | bf16 |

GRPO specifics: 4 samples per prompt, group-relative advantage, KL beta=0.04, reference policy frozen to the SFT checkpoint. All runs use seed 42.

---

## Phase 1 measured results

Scored on 500 held-out Mind2Web trajectories via the peft + transformers local eval path (`scripts/eval_local.py`), greedy decode.

| Model | Exact-match % | Partial-credit % | Syntactic % | Avg reward |
|---|---|---|---|---|
| Qwen2.5-1.5B base | 0.60% | 68.60% | 69.20% | 0.132 |
| + SFT | 21.20% | 70.80% | 92.00% | 0.309 |
| + GRPO | 21.80% | 70.20% | 92.00% | 0.313 |

**Findings:**

1. **SFT delivered a 35x exact-match improvement over base** (0.60% to 21.20%). Syntactic validity rose from 69% to 92%, confirming the base model produces malformed actions ~31% of the time even with the prompt grammar specified; SFT teaches the output format.
2. **GRPO null result.** GRPO's exact-match of 21.80% is a +0.6 pp delta over SFT, which is 3 extra correct predictions on 500 rows: statistically indistinguishable from noise. This matches the GRPO training trace (reward signal 0.001-0.012 across all 500 steps = near-zero gradient). The policy barely moved from its SFT initialization, which is the expected outcome under a sparse exact-match reward at 1.5B scale with KL beta=0.04 anchoring to the SFT distribution.
3. **The GRPO null is a methodology finding, not a bug.** The reward signal was too sparse to drive policy updates. Phase 2 and Phase 3 address this via per-step composite reward (binary success + dense shaping, pre-coded in `src/reward/composite_reward.py`) and live-browser rollouts where task-completion reward provides a denser signal.

---

## Published model

After Phase 1 completes: [huggingface.co/JayDS22/qwen2.5-1.5b-mind2web-grpo](https://huggingface.co/JayDS22/qwen2.5-1.5b-mind2web-grpo).

The model card discloses methodology, dataset, hyperparameters, the reward function, eval numbers, limitations, and intended use.

---

## Phase 2 roadmap: live-browser demo + mini online RL

Phase 1 trained a decision model on static trajectories. Phase 2 answers "can it actually operate a browser?" in two parts, bounded to a small budget (~$15, 3-4 days).

**Part A: live-browser inference demo.** Runs the Phase 1 model against three free public demo sites (`the-internet.herokuapp.com/login`, `the-internet.herokuapp.com/add_remove_elements/`, `saucedemo.com`) via a Playwright wrapper that injects stable `data-wa-id` attributes so the model's `click(id)` matches real DOM nodes. Produces `results/phase2a_scorecard.md` + a screencap video of 10 episode runs.

- Code: `src/env/{browser,tasks,action_parser}.py`, `scripts/phase2a_demo.py`
- Cost: ~$0-2 (inference only, no training)
- Honest limit: this proves the model can be operationalized, not that it can be improved by online RL.

**Part B: mini online RL.** Takes the Phase 1 GRPO checkpoint and continues training it against *live* `the-internet.herokuapp.com` via a 100-episode TRL online loop. Episode reward = task success (binary) + dense per-step shaping from the Phase 1 reward function. One site, three task templates, hard 100-episode cap. Publishes `JayDS22/qwen2.5-1.5b-herokuapp-online-ppo` with a scorecard showing delta vs the Phase 1 GRPO checkpoint.

- Hard budget ceiling: $15, 2h Modal function timeout, 100 episodes max.
- Reward design: binary task success + dense per-step shaping prevents sparse-reward collapse.
- KL anchor: policy stays within ~0.1 KL of the Phase 1 GRPO checkpoint to prevent online distribution shift tanking stability.

---

## Phase 3 roadmap: scaled online RL (budget-permitting)

Phase 2 above demonstrates the loop at one site, 100 episodes, ~$15. Phase 3 is the production version that only makes sense if Phase 2 shows the online loop learns something measurable above the Phase 1 checkpoint.

**Scope:**
- **3 self-hosted sites via Docker Compose**: WooCommerce (e-commerce), Lemmy (forum, Reddit-shaped), Gitea (dev tool). Self-hosted so success predicates can read the backing DB directly, not just the DOM, which eliminates a class of flaky evals.
- **15-20 task templates across the three sites**, split into train (12) and held-out eval (8). Eval templates test generalization to tasks never seen in training.
- **5,000 online episodes** (vs 100 in Phase 2), batched across 4 parallel browser containers.
- **TRL online PPO or GRPO** (chosen after Phase 2 tells us which signal is stronger).
- **Model scale decision deferred to Phase 2 results.** If Phase 2 shows the 1.5B base is action-space-limited, scale to Qwen2.5-7B; if it's reward-signal-limited, stay at 1.5B and invest in reward shaping.

**Pre-registered design decisions (locked before training, to make Phase 3 a real experiment rather than retroactive justification):**

- **Reward composition**: episode-level binary task success (weight 1.0) + per-step dense shaping from Phase 1's deterministic element-match reward (weight 0.3). The dense component prevents sparse-reward collapse; the episode term keeps the agent optimizing for actual task completion rather than action-matching.
- **KL anchor**: online policy constrained to KL ≤ 0.1 from the Phase 2 online checkpoint. Prevents distributional shift from tanking stability over long runs.
- **Rollout batching**: 4 parallel browser containers, batch-of-16 trajectories per optimizer step, GAE λ=0.95.
- **Reward hacking guard**: episode terminates if the agent repeats the same action 3+ times (common failure mode when the policy finds a locally-high-reward loop).
- **Eval protocol**: fixed held-out task templates scored every 500 episodes. Report mean + std over 3 seeds. Primary metric = held-out task success rate. Secondary = action-level exact match (for continuity with Phase 1).
- **Null-result commitment**: if Phase 3 does not measurably beat the Phase 2 online checkpoint on held-out task success, ship the null result as the Phase 3 scorecard. Do not tune hyperparameters post-hoc to produce a positive number.

**Expected resource envelope:**
- Compute: ~$150-200 Modal credit (A100 40 GB × ~40h online rollouts + updates)
- Infra: self-hosted Docker Compose stack, ~4 GB local disk
- Time: 2-3 weeks part-time engineering (1 week infra + task curation, 1 week online RL loop, 1 week training + eval + writeup)

**What Phase 3 would prove over Phase 2:**
- Multi-site generalization story (not just one demo site)
- Online RL stability at scale (1000s of episodes, not 100)
- Distribution shift handling across site styles (e-commerce vs forum vs dev tool)
- Reward hacking case study (which failure modes emerge, how shaping was tuned)

**Publishable artifact:** `JayDS22/qwen2.5-Nb-webarena-online-ppo` + HF model card with the full Phase 1 → 2 → 3 scorecard progression and training curves.

---

## Limitations (honest)

- Trained on **Mind2Web static trajectories**, not live browser rollouts. The policy has seen (task, HTML snapshot, action history) tuples and never a real page response. Transfer to live browser is not measured in Phase 1.
- The reward is a **proxy for task completion**, not true task completion. A policy can score 0.6 on every step and still fail the end-to-end task because action-element match does not capture page-state drift.
- **1.5B parameters.** This is deliberately a small-model proof of methodology. Absolute performance numbers should be read as a floor, not a ceiling. Phase 2 scales to 7B.
- **No cold-start from human preference.** The SFT checkpoint is trained on expert demonstrations only. GRPO gets a dense reward signal but no preference ranking.

---

## References

- [Mind2Web dataset](https://huggingface.co/datasets/osunlp/Mind2Web): Deng et al., NeurIPS 2023. Static web-navigation trajectories across 137 real websites.
- [TRL GRPOTrainer](https://huggingface.co/docs/trl/main/en/grpo_trainer): group-relative policy optimization; reference-policy KL regularization; sample-k advantage.
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct): base model.
- [PEFT](https://github.com/huggingface/peft): LoRA adapters.
- [vLLM](https://github.com/vllm-project/vllm): eval-time inference server.

---

## License

Apache-2.0
