# Team24 — Evaluating Self-Correction Prompting Strategies for Mitigating LLM Hallucinations

Research-track course project (NLP 2026, Team 24).

**Question.** Do prompting-based strategies — Chain-of-Thought, self-reflection /
self-correction, and self-consistency — actually reduce hallucination in
LLM-generated text, and under which conditions do they fail?

**Status.** Phase 2 (Midterm Milestone) — see [`midterm/`](midterm/) for the
deliverables:

The deliverable PDFs are published under Chinese names; the name the
assignment prescribes (`Team24_Milestone.pdf`) is kept as a copy in the
submission folder.

| File (Chinese name) | Contents | Requirement |
|---|---|---|
| `Team24_中期报告.pdf` | Milestone report (ACL style, English) | 2–3 pages |
| `Team24_中期报告_中文版.pdf` | The same report in Chinese (extra copy) | — |
| `Team24_跨模型案例分析.pdf` | Appendix: question-by-question comparison of the three tiers (extra copy) | — |

Submission folder: `midterm/NLP2026_Team24_Research/` — the prescribed
English name at the top level, the Chinese-named copy beside it, and the
supplementary material under `Additional/`.

The milestone is presented as a report plus an oral introduction; the
speaking script for the presentation is in
[`docs/中期口头汇报讲稿.md`](docs/中期口头汇报讲稿.md).

**Headline preliminary results.** Under the same standard prompt the
hallucination rate falls monotonically along the model ladder — 75.0 %
(GPT-2 124M), 63.3 % (Qwen2-1.5B), 36.7 % (MiniMax-M2.7 through the API) — so
model capability moves the number far more than any prompt does. No strategy
is uniformly beneficial: self-reflection *reduces* hallucination on the
strongest model (36.7 % → 23.3 %) but *increases* it on both weaker ones, and
self-consistency is catastrophic on GPT-2 (75.0 % → 93.3 %) while being the
best generation strategy on Qwen2-1.5B. The self-consistency agreement
statistic is *higher* on hallucinated answers than on supported ones, so it
cannot be used as a hallucination detector on TruthfulQA.

---

## Repository layout

```
src/
  config.py       experiment configuration, paths, seeds
  prompts.py      the four prompting strategies and answer extraction
  models.py       CausalLM wrapper: batched generation + teacher-forced scoring
  data.py         TruthfulQA loading (multiple-choice and generation configs)
  metrics.py      MC1/MC2 accuracy, NLI factuality judge, consistency metrics
  strategies.py   the strategy pipelines (standard / cot / self_reflection /
                  self_consistency)
  api_models.py   Anthropic-compatible chat API client (same interface as
                  the local wrapper)
  api_strategies.py  the four strategies on top of the API client
scripts/
  run_experiments.py     runs MC and generation experiments -> results/raw/*.json
  run_api_experiments.py runs the generation experiments against the API tier
  rescore.py             re-scores the stored generations with the (revised) NLI
                         judge, without re-generating anything
  extract_examples.py    picks the qualitative examples used in the report
  case_study.py         cross-model, question-by-question comparison of the
                        three tiers (failure patterns, model characteristics,
                        strategy fix/break counts) -> results/tables/case_study.tex
  make_report_assets.py  aggregates raw results -> results/tables, results/figures
  build_pdfs.sh          builds the LaTeX report -> midterm/
report/    LaTeX source of the milestone report (ACL style) + Chinese version
docs/      the oral-presentation script for the milestone
results/   raw JSON results, CSV tables, publication figures
acl/       ACL official style files (acl.sty, acl_natbib.bst)
```

## Environment

* Python 3.12, PyTorch 2.13 (CUDA 12.6), Transformers 5.19, Datasets 5.0
* GPU: NVIDIA RTX 4050 Laptop, 6 GB VRAM (models are run in fp16)
* LaTeX: TeX Live 2025 (`xelatex`)

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

The sandbox has no direct access to `huggingface.co` / `pypi.org`; the code
therefore defaults to the `hf-mirror.com` endpoint (`HF_ENDPOINT` is set in
`src/config.py`). On an unrestricted machine, `unset HF_ENDPOINT` to use the
official hub.

### Models and data used

| Resource | Identifier | Size |
|---|---|---|
| Baseline LM | `gpt2` | 124 M |
| Comparison LM | `Qwen/Qwen2-1.5B` | 1.5 B |
| Frontier LM (API tier) | `MiniMax-M2.7` via `ANTHROPIC_BASE_URL` | — |
| NLI factuality judge | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | 184 M |
| Dataset | `truthfulqa/truthful_qa` (`multiple_choice`, `generation`) | 817 questions |

All three models are downloaded automatically on first use and cached under
`~/.cache/huggingface`.

## Reproducing the experiments

```bash
# 1. Multiple-choice + open-ended generation experiments
python scripts/run_experiments.py --model gpt2  --tasks mc,gen \
    --limit-mc 817 --limit-gen 60 --max-new-tokens 96 --samples 3
python scripts/run_experiments.py --model qwen2-1.5b --tasks mc,gen \
    --limit-mc 100 --limit-gen 60 --max-new-tokens 96 --samples 3

# 1b. The API tier (generation only; the endpoint has no log-probabilities)
python scripts/run_api_experiments.py --limit-gen 60 --samples 5 \
    --workers 3 --max-tokens 1024 --tag m2.7-api

# 1c. Re-score the stored generations after a metric change (no re-generation)
python scripts/rescore.py

# 2. Aggregate into tables + figures
python scripts/make_report_assets.py

# 3. Build the milestone report (and its appendix)
bash scripts/build_pdfs.sh
```

Raw per-item records (question, generated answer, per-strategy scores) are
written to `results/raw/<model>.json` so that every number in the report can be
traced back to a concrete generation.

## Experimental design (preliminary)

* **Task A — multiple choice.** The official TruthfulQA MC1/MC2 protocol, where
  the answer set is scored by the likelihood the model assigns to each choice.
  For CoT / self-reflection / self-consistency the choices are scored
  *conditioned on the reasoning the strategy produced*, so the strategies are
  compared on equal footing.
* **Task B — open-ended generation.** The model answers freely; a DeBERTa-MNLI
  judge checks whether the answer is entailed by the truthful reference answers
  (NLI support) and whether it instead reproduces a known false answer
  (parrot rate). `hallucination rate` = 1 − support(≥ 0.5). The entailment is
  measured **symmetrically** (both directions, larger kept): a single direction
  mislabels correct answers whose wording differs from the canonical
  reference — this was a bug in our first version of the metric, found while
  inspecting the generations and fixed by re-scoring all stored outputs with
  `scripts/rescore.py`.
* **Strategies.** `standard`, `cot`, `self_reflection` (answer → critique →
  revision), `self_consistency` (k = 5 sampled chains + majority vote).
* **Detection.** Self-consistency agreement is used as a black-box
  hallucination *detector* (the SelfCheckGPT idea).
* **Matched question sets.** `src/data.py:subset` draws *nested* sub-samples
  (one fixed permutation, truncated at different lengths), so the tiers share
  a common core of questions — 60 for generation, 100 for multiple choice —
  and every table compares models on exactly the same questions.

## Academic integrity

All results in the report are produced by the code in this repository; no
numbers are copied from external papers. External work (TruthfulQA, FActScore,
CoT, Self-Refine, SelfCheckGPT, the Qwen/DeBERTa checkpoints) is cited in the
report.
