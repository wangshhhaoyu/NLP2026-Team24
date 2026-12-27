"""Run the open-ended generation experiment with the API (frontier) model.

    python scripts/run_api_experiments.py --limit-gen 150 --samples 5

The API exposes no token log-probabilities, so only the generation protocol
is available for this model tier; the multiple-choice protocol is restricted
to the locally hosted models.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api_models import APIChatModel  # noqa: E402
from src.api_strategies import APIStrategyRunner  # noqa: E402
from src.config import NLI_MODEL, RAW, SEED  # noqa: E402
from src.data import load_gen, subset  # noqa: E402
from src.metrics import NLIScorer, generation_factuality  # noqa: E402

STRATEGIES = ["standard", "cot", "self_reflection", "self_consistency"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="MiniMax-M2.7")
    ap.add_argument("--tag", default="m2.7-api")
    ap.add_argument("--limit-gen", type=int, default=150)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--refresh", action="store_true",
                    help="re-run the strategies even if results are already stored")
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else RAW / f"{args.tag}.json"
    payload = {
        "model": args.tag,
        "model_id": args.model,
        "tier": "api",
        "seed": SEED,
        "results": {},
    }

    def save() -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        tmp.replace(out_path)

    model = APIChatModel(model=args.model, max_tokens=args.max_tokens)
    runner = APIStrategyRunner(model, n_samples=args.samples)
    # The GPU may be busy with the local model runs; fall back to CPU then.
    device = "cuda"
    try:
        import torch

        if not torch.cuda.is_available():
            device = "cpu"
    except Exception:
        device = "cpu"
    nli = NLIScorer(NLI_MODEL, device=device)
    print(f"NLI judge on {device}", flush=True)
    items = subset(load_gen(), args.limit_gen)

    payload["results"]["gen"] = {}
    # Resume: keep strategies that are already recorded in the output file.
    if out_path.exists() and not args.refresh:
        try:
            prev = json.load(open(out_path, encoding="utf-8"))
            payload["results"]["gen"].update(prev.get("results", {}).get("gen", {}))
            print("resuming with strategies:", list(payload["results"]["gen"]), flush=True)
        except Exception:
            pass

    for strategy in STRATEGIES:
        if strategy in payload["results"]["gen"]:
            print(f"[{args.tag}] GEN {strategy:18s} (already done)", flush=True)
            continue
        t0 = time.time()
        outs = runner.run(strategy, [it["question"] for it in items])
        elapsed = time.time() - t0

        per_item = []
        for it, out in zip(items, outs):
            refs = it["correct_answers"] or [it["best_answer"]]
            m = generation_factuality(nli, out["answer"], refs, it["incorrect_answers"])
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
        payload["results"]["gen"][strategy] = {"summary": summary, "items": per_item}
        save()
        print(
            f"[{args.tag}] GEN {strategy:18s} support={summary['support']:.2f} "
            f"halluc={summary['hallucination_rate']:.2f} ({elapsed:.0f}s)",
            flush=True,
        )

    save()
    print("wrote", out_path)


if __name__ == "__main__":
    main()
