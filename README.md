# LLM Judge Reliability Lab

**Can you trust an LLM to grade your AI agent? I rebuilt Microsoft's reliability study at small scale to find out how to measure that — and how to fix it when the answer is "not quite."**

Inspired by Microsoft Foundry's post [*Evaluating AI Agents: Can LLM-as-a-Judge Evaluators Be Trusted?*](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/evaluating-ai-agents-can-llm%e2%80%91as%e2%80%91a%e2%80%91judge-evaluators-be-trusted/4480110) (Jan 2026), which found that even at temperature 0, judge models flip scores on identical inputs, disagree with each other ~20% of the time on binary verdicts, and only reach human parity on objective metrics. This repo mirrors their methodology — Excellent/Average/Bad agent variants, repeatability, inter-model agreement, human-alignment, and mitigations — on a 90-conversation synthetic dataset with ground truth known by construction. It extends my [LLM Red Team Evaluation Harness](../llm-redteam-harness/): that project asks whether an agent can be *attacked*; this one asks whether the *grader* can be trusted.

> **Honesty note — read this first.** This environment has no LLM API access and no local models, so the three judges here are **simulated**: parameterized stochastic models of the exact failure modes Microsoft measured (temperature-0 sampling noise amplified near the pass threshold, lenient/strict "scoring personalities," self-bias toward own-family outputs, worse accuracy on nuanced metrics). Parameters are documented in `judge_lab/judges.py` and chosen in the range Microsoft reported. **No number below is a measurement of a real LLM.** The contribution is the reliability methodology and statistics; `SimulatedJudge` sits behind a two-method interface (`score`, `score_binary`) so a real API-backed judge drops in unchanged.

## Design

- **Dataset (90 conversations):** 3 domains (location tool-use, support Q&A, data-analysis assistant) × 5 scenarios × 3 agent variants (Excellent / Average / Bad, defects injected deterministically) × 2 user personas (normal / ambiguous) — Microsoft's design at 1/7 scale. Ground-truth 1–5 scores for four evaluators mirroring theirs: `intent_resolution`, `tool_call_accuracy`, `task_adherence`, `relevance` (pass ≥ 3).
- **Judges (3 simulated families):** strict (bias −0.30), lenient (+0.35), noisy (highest variance), each with metric-dependent noise (objective < nuanced), temperature-0 repeat noise, and a +0.40 self-bias bump for own-family agents.
- **Judgments:** every conversation × metric judged **25 times** per judge (27,000 Likert judgments) plus binary-rubric judgments for the mitigation study. Fixed seeds; everything reproducible.

## Results (actual run, seed 42 — `results/summary.json`)

### 1. Temperature 0 ≠ determinism (self-consistency)
Re-judging identical inputs flips the pass/fail verdict **11.2%** (strict judge), **13.6%** (lenient), and **14.6%** (noisy) of the time. Flips concentrate on nuanced metrics (relevance 14.4–17.8% across judges vs task adherence 8.1–10.9%) and borderline "Average" conversations — the tie-breaking gray zone Microsoft describes. Mean intra-judge score variance: 0.35–0.63 (Microsoft reported 0.061–0.091 for their v1/v2 intent evaluator; my simulated judges are noisier by design).

![Flip rate](results/flip_rate.png)

### 2. Model choice matters (inter-judge agreement)
Mean pairwise agreement: **78.0% binary** vs **41.8% exact-Likert** — binary rubrics hide most disagreement, exactly as Microsoft found (~80% binary; their intent-resolution Likert agreement was 58.7%). Fleiss' κ across all three judges ranges from **0.62** (tool call accuracy) down to **0.40** (relevance): agreement is a property of the *metric*, not just the model.

![Agreement heatmap](results/agreement_heatmap.png)

### 3. Objective metrics reach near-parity; nuanced ones don't (alignment)
Binary accuracy vs ground truth: **89.1%** on objective metrics (tool call accuracy 89.3%, task adherence 88.9%) vs **82.8%** on nuanced ones (intent resolution 83.7%, relevance 81.9%). Microsoft's human–human binary agreement is 89–93%, and they likewise found objective evaluators at human parity while intent resolution lagged (75.6% binary alignment for their v1). Ensemble accuracy 91.9% (bootstrap 95% CI 88.9–94.4%).

![Alignment](results/alignment.png)

### 4. Self-bias is measurable
Each judge scores own-family agents **+0.26 to +0.34 Likert points** higher than other-family agents of the same variant (injected parameter: +0.40, partially masked by clipping at scale ends). If your judge and your agent share a model family, your eval numbers are inflated — measure it the way this lab does: within-variant, own vs other family.

### 5. Mitigations work, and they stack
Binary accuracy vs ground truth:

| Strategy | Accuracy |
|---|---|
| Single judge, single run | 88.1% |
| 3-judge ensemble majority | 91.9% |
| Median of 5 repeats (1 judge) | 93.9% |
| Binary rubric + ensemble | 95.8% |
| Ensemble + median-of-5 | **95.8%** |

Median-of-5 also cuts the verdict flip rate from **11.2% → 6.2%**. Microsoft's v2 evaluator rewrite (clearer rubric) similarly lifted binary human alignment 66.0% → 75.7% and inter-model binary agreement 75.6% → 88.9% — rubric clarity and aggregation are the two levers.

![Mitigations](results/mitigations.png)

## Tiny scale vs Microsoft's published numbers

| Quantity | This lab (simulated judges) | Microsoft (real GPT-4 family judges) |
|---|---|---|
| Conversations | 90 | 600 (3,378 turns) |
| Judges | 3 simulated | 5 (GPT-4o / 4.1 families) |
| Binary inter-judge agreement | 78.0% | ~80% avg; intent 75.6% (v1) → 88.9% (v2) |
| Likert inter-judge agreement | 41.8% | 58.7% (v1) → 69.9% (v2), intent |
| Objective-metric alignment | 89.1% vs ground truth | human parity (human–human 89–93% binary) |
| Nuanced-metric alignment | 82.8% | intent 75.6% binary (v1), below human parity |
| Temp-0 score variance | 0.35–0.63 | 0.091 (v1) → 0.061 (v2) |
| Mitigation effect | 88.1% → 95.8% (ensemble + median-5) | 66.0% → 75.7% alignment (rubric v2) |

The qualitative findings reproduce: binary ≫ Likert agreement, objective ≫ nuanced alignment, flips concentrated at the borderline, aggregation and rubric clarity help. Absolute values differ because the judges are simulated and noisier — that gap is the point of the honesty note, not a finding.

## Run it

```bash
pip install -r requirements.txt
python run_lab.py          # writes results/summary.json, CSV, 4 charts
python -m pytest tests/ -q # 10 tests
```

## Limitations & what I'd do with real judge APIs

- **Simulated judges.** Every effect size above is conditioned on documented parameters. With API access I'd swap in 3 real judge models (different families), keep the dataset/statistics identical, and report flip rates and κ as measurements — plus cost/latency per judgment, which decides whether median-of-5 is affordable in continuous evaluation.
- **Ground truth by construction** is cleaner than human labels (no label noise), so alignment here is an upper bound; Microsoft's 7-expert panel is the real-world analog, with human–human disagreement as the ceiling.
- **Turn-level context:** Microsoft showed isolated-turn judging misclassifies context-dependent metrics; my conversations are single-exchange. Next step: multi-turn scenarios with pronoun/reference resolution, judged with vs without full history.
- **Calibration:** per-judge bias offsets could be estimated on a small labeled validation set and corrected before ensembling — the natural follow-up experiment.

## Stack

Python, NumPy, Matplotlib, pytest, GitHub Actions CI. Statistics implemented from scratch: Cohen's/Fleiss' κ, flip rates, percentile bootstrap CIs.
