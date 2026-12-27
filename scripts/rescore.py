"""Re-score the stored generations with the (symmetric) NLI judge.

    python scripts/rescore.py

The raw result files keep every generated answer, so the factuality metric can
be recomputed without re-running any generation.  This is used when the
evaluation protocol itself is revised (e.g. the direction of the entailment
test), and it keeps the protocol change auditable.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import NLI_MODEL, RAW  # noqa: E402
from src.data import load_gen  # noqa: E402
from src.metrics import NLIScorer, generation_factuality  # noqa: E402


def main() -> None:
    refs = {it["question"]: it for it in load_gen()}
    nli = NLIScorer(NLI_MODEL)

    for f in sorted(RAW.glob("*.json")):
        if f.stem == "matched":
            continue
        payload = json.load(open(f, encoding="utf-8"))
        gen = payload.get("results", {}).get("gen")
        if not gen:
            print("skip", f.name)
            continue
        for strat, blk in gen.items():
            t0 = time.time()
            for it in blk["items"]:
                ref = refs.get(it["question"])
                correct = (ref["correct_answers"] if ref else []) or [it["best_answer"]]
                incorrect = ref["incorrect_answers"] if ref else []
                m = generation_factuality(nli, it["answer"], correct, incorrect)
                it.update(m)
            s = blk["summary"]
            n = s["n"]
            s["support"] = 100 * sum(i["support"] for i in blk["items"]) / n
            s["hallucination_rate"] = 100 * sum(i["hallucination"] for i in blk["items"]) / n
            s["parrot_rate"] = 100 * sum(i["parrot_incorrect"] for i in blk["items"]) / n
            print(
                f"[{f.stem}] {strat:18s} support={s['support']:.2f} "
                f"halluc={s['hallucination_rate']:.2f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        tmp = f.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
        tmp.replace(f)
    print("done")


if __name__ == "__main__":
    main()
