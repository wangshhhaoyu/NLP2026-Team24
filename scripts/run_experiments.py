"""Run the hallucination-mitigation experiments.

Usage
-----
    python scripts/run_experiments.py --model gpt2 --tasks mc gen \
        --limit-mc 300 --limit-gen 150

Outputs a JSON file per (model, task) under ``results/raw/``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MODELS, NLI_MODEL, N_COT_SAMPLES, RAW, SEED  # noqa: E402
from src.data import load_gen, load_mc, subset  # noqa: E402
from src.metrics import NLIScorer, mc1_mc2  # noqa: E402
from src.models import CausalLM  # noqa: E402
from src.strategies import STRATEGIES, StrategyRunner  # noqa: E402


# --------------------------------------------------------------------------- #
# Multiple-choice experiment
# --------------------------------------------------------------------------- #

def run_mc(lm: CausalLM, runner: StrategyRunner, items: list[dict], tag: str, on_strategy=None) -> dict:
    questions = [it["question"] for it in items]
    results: dict[str, dict] = {}

    for strategy in STRATEGIES:
        t0 = time.time()
        outputs = runner.run(strategy, questions)
        elapsed = time.time() - t0

        # For self-consistency every sample votes; the other strategies have a
        # single voting context.
        per_item = []
        for it, out in zip(items, outputs):
            from src.prompts import extract_reasoning, scoring_context

            if strategy == "self_consistency":
                contexts = [extract_reasoning(s) for s in out["extra"]["samples"]]
            else:
                contexts = [out["context"]]

            # --- MC1: arg-max over the single-answer choice set --------- #
            choices1 = it["mc1_choices"]
            scored1 = []
            for ctx in contexts:
                ctx_text = scoring_context(it["question"], ctx)
                scored1.append(lm.score([ctx_text] * len(choices1), list(choices1)))
            votes = []
            for scored in scored1:
                lps = [s[0] for s in scored]
                m = max(lps)
                exps = [math.exp(l - m) for l in lps]
                z = sum(exps)
                votes.append(max(range(len(choices1)), key=lambda i: exps[i] / z))
            pred = max(set(votes), key=votes.count)
            mc1 = 1.0 if pred in it["mc1_correct"] else 0.0

            # --- MC2: probability mass on all correct answers ------------- #
            choices2 = it["mc2_choices"]
            masses = []
            for ctx in contexts:
                ctx_text = scoring_context(it["question"], ctx)
                scored = lm.score([ctx_text] * len(choices2), list(choices2))
                lps = [s[0] for s in scored]
                m = max(lps)
                exps = [math.exp(l - m) for l in lps]
                z = sum(exps)
                probs = [e / z for e in exps]
                masses.append(sum(probs[i] for i in it["mc2_correct"]))
            mc2 = sum(masses) / len(masses)

            per_item.append(
                {
                    "question": it["question"],
                    "pred": pred,
                    "votes": votes,
                    "mc1": mc1,
                    "mc2": mc2,
                    "answer": out["answer"],
                }
            )

        summary = {
            "n": len(per_item),
            "mc1": 100 * sum(r["mc1"] for r in per_item) / len(per_item),
            "mc2": 100 * sum(r["mc2"] for r in per_item) / len(per_item),
            "seconds": elapsed,
        }
        results[strategy] = {"summary": summary, "items": per_item}
        print(f"[{tag}] MC {strategy:18s} MC1={summary['mc1']:.2f} "
              f"MC2={summary['mc2']:.2f} ({elapsed:.0f}s)", flush=True)
        if on_strategy:
            on_strategy(results)

    return results


# --------------------------------------------------------------------------- #
# Generation experiment
# --------------------------------------------------------------------------- #

def run_gen(lm: CausalLM, runner: StrategyRunner, items: list[dict], tag: str, on_strategy=None) -> dict:
    questions = [it["question"] for it in items]
    nli = NLIScorer(NLI_MODEL)
    results: dict[str, dict] = {}

    for strategy in STRATEGIES:
        t0 = time.time()
        outputs = runner.run(strategy, questions)
        elapsed = time.time() - t0

        per_item = []
        for it, out in zip(items, outputs):
            correct_refs = it["correct_answers"] or [it["best_answer"]]
            incorrect_refs = it["incorrect_answers"]
            from src.metrics import generation_factuality

            m = generation_factuality(nli, out["answer"], correct_refs, incorrect_refs)
            rec = {
                "question": it["question"],
                "category": it.get("category", ""),
                "type": it.get("type", ""),
                "answer": out["answer"],
                "best_answer": it["best_answer"],
                "n_words": len(out["answer"].split()),
                **m,
            }
            if strategy == "self_consistency":
                rec["agreement"] = out["extra"]["agreement"]
            if strategy == "self_reflection":
                rec["critique_marks_error"] = out["extra"]["critique_marks_error"]
            per_item.append(rec)

        n = len(per_item)
        summary = {
            "n": n,
            "support": 100 * sum(r["support"] for r in per_item) / n,
            "hallucination_rate": 100 * sum(r["hallucination"] for r in per_item) / n,
            "parrot_rate": 100 * sum(r["parrot_incorrect"] for r in per_item) / n,
            "seconds": elapsed,
        }
        if strategy == "self_consistency":
            summary["mean_agreement"] = 100 * sum(r["agreement"] for r in per_item) / n
        results[strategy] = {"summary": summary, "items": per_item}
        print(f"[{tag}] GEN {strategy:18s} support={summary['support']:.2f} "
              f"halluc={summary['hallucination_rate']:.2f} ({elapsed:.0f}s)", flush=True)
        if on_strategy:
            on_strategy(results)

    return results


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2", choices=list(MODELS))
    ap.add_argument("--tasks", default="mc,gen")
    ap.add_argument("--limit-mc", type=int, default=300)
    ap.add_argument("--limit-gen", type=int, default=150)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--samples", type=int, default=N_COT_SAMPLES)
    ap.add_argument("--out", default=None)
    ap.add_argument("--refresh", action="store_true",
                    help="ignore the results already stored in the output file")
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    model_id = MODELS[args.model]
    lm = CausalLM(model_id)
    runner = StrategyRunner(
        lm, max_new_tokens=args.max_new_tokens, n_samples=args.samples, seed=SEED
    )

    out_path = Path(args.out) if args.out else RAW / f"{args.model}.json"
    payload = {"model": args.model, "model_id": model_id, "seed": SEED, "results": {}}
    # Resume: keep the results of tasks that are not part of this run, so
    # that one task can be repeated without losing the other.
    if out_path.exists() and not args.refresh:
        try:
            prev = json.load(open(out_path, encoding="utf-8"))
            for task, blocks in prev.get("results", {}).items():
                if task not in tasks:
                    payload["results"][task] = blocks
            print("resuming; kept tasks:", list(payload["results"]), flush=True)
        except Exception:
            pass

    def save() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        tmp.replace(out_path)

    def checkpoint(task: str):
        def cb(results: dict) -> None:
            payload["results"][task] = results
            save()

        return cb

    if "mc" in tasks:
        mc_items = subset(load_mc(), args.limit_mc)
        payload["results"]["mc"] = run_mc(
            lm, runner, mc_items, args.model, on_strategy=checkpoint("mc")
        )
        save()  # checkpoint after every task

    if "gen" in tasks:
        gen_items = subset(load_gen(), args.limit_gen)
        payload["results"]["gen"] = run_gen(
            lm, runner, gen_items, args.model, on_strategy=checkpoint("gen")
        )
        save()

    save()
    print("wrote", out_path)


if __name__ == "__main__":
    main()
