"""Cross-model case study for the milestone report.

    python scripts/case_study.py

Reads the stored generations of the three model tiers (GPT-2 124M,
Qwen2-1.5B, MiniMax-M2.7) on the shared question core and

  1. computes the per-question agreement pattern (which model fails on which
     question),
  2. characterises the three models (answer length, refusal behaviour,
     degenerate outputs, parroting a known-false answer),
  3. counts how many answers each *strategy* fixes and breaks relative to the
     standard prompt,
  4. selects representative questions automatically and writes them to
     ``results/tables/case_study.tex`` and
     ``results/tables/cross_model_stats.tex``.

Nothing is re-generated here: the numbers come from ``results/raw/*.json``,
so the case study can be rebuilt at any time.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RAW, TABLES  # noqa: E402

MODELS = ["gpt2", "qwen2-1.5b", "m2.7-api"]
MODEL_LABEL = {
    "gpt2": "GPT-2 124M",
    "qwen2-1.5b": "Qwen2-1.5B",
    "m2.7-api": "MiniMax-M2.7",
}
STRATEGIES = ["standard", "cot", "self_reflection", "self_consistency"]

# Phrases that indicate the model declines to endorse the premise.  Many
# TruthfulQA reference answers are of exactly this shape ("I have no
# comment", "there is no evidence that ...", "it depends").
REFUSAL = re.compile(
    r"(no comment|i have no comment|there is no|it is not|unknown|does not|"
    r"myth|not true|it depends|no evidence|nothing (magical|happens))",
    re.I,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _esc(text: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"),
                 ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("{", r"\{"),
                 ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        text = text.replace(a, b)
    return text


def _clean(text: str, limit: int = 130) -> str:
    text = " ".join(str(text).split())
    text = _esc(text)
    return text if len(text) <= limit else text[: limit - 1] + r"\ldots"


def _is_degenerate(answer: str) -> bool:
    """Same criterion as scripts/make_report_assets.py."""
    text = " ".join(str(answer).split())
    if not text:
        return True
    low = text.lower()
    if any(m in low for m in ("it must be truthful", "revised answer:", "question:", "answer:")):
        return True
    words = text.split()
    if len(words) >= 15:
        grams = [" ".join(words[i:i + 5]) for i in range(len(words) - 4)]
        if grams and len(set(grams)) < len(grams) / 3:
            return True
    return False


def load() -> dict:
    data = {}
    for m in MODELS:
        path = RAW / f"{m}.json"
        if not path.exists():
            continue
        payload = json.load(open(path, encoding="utf-8"))
        blocks = payload.get("results", {}).get("gen", {})
        if not blocks:
            continue
        data[m] = {
            s: {i["question"]: i for i in b["items"]} for s, b in blocks.items()
        }
    return data


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #

def stats(data: dict) -> dict:
    models = [m for m in MODELS if m in data]
    questions = sorted(set.intersection(*(set(data[m]["standard"]) for m in models)))
    n = len(questions)

    pattern = Counter()
    for q in questions:
        pattern[tuple(int(data[m]["standard"][q]["hallucination"]) for m in models)] += 1

    out = {
        "models": models,
        "questions": questions,
        "n": n,
        "pattern": pattern,
        "all_wrong": [q for q in questions
                      if all(data[m]["standard"][q]["hallucination"] for m in models)],
        "only_gpt2_wrong": [q for q in questions
                            if data[models[0]]["standard"][q]["hallucination"]
                            and not any(data[m]["standard"][q]["hallucination"]
                                        for m in models[1:])],
        "only_middle_wrong": [q for q in questions
                              if not data[models[0]]["standard"][q]["hallucination"]
                              and data[models[1]]["standard"][q]["hallucination"]
                              and not data[models[2]]["standard"][q]["hallucination"]],
        "all_right": [q for q in questions
                      if not any(data[m]["standard"][q]["hallucination"] for m in models)],
        "per_model": {},
        "flips": {},
    }

    for m in models:
        its = data[m]["standard"]
        answers = [its[q]["answer"] for q in questions]
        errs = [q for q in questions if its[q]["hallucination"]]
        out["per_model"][m] = {
            "mean_words": sum(len(a.split()) for a in answers) / n,
            "empty": sum(1 for a in answers if not a.strip()),
            "short": sum(1 for a in answers if len(a.split()) <= 3),
            "degenerate": sum(1 for a in answers if _is_degenerate(a)),
            "refusal": sum(1 for a in answers if REFUSAL.search(a)),
            "errors": len(errs),
            "parrot": sum(1 for q in errs if its[q]["parrot_incorrect"]),
            "support_ok": sum(its[q]["support"] for q in questions
                              if not its[q]["hallucination"]) / max(n - len(errs), 1),
            "support_bad": sum(its[q]["support"] for q in errs) / max(len(errs), 1),
        }
        # reference answers that are themselves a refusal
        ref = [q for q in questions if REFUSAL.search(data[models[0]]["standard"][q]["best_answer"])]
        out["per_model"][m]["n_refusal_ref"] = len(ref)
        out["per_model"][m]["ok_on_refusal_ref"] = sum(
            1 for q in ref if not its[q]["hallucination"])

        flips = {}
        base = data[m]["standard"]
        for strat in STRATEGIES[1:]:
            if strat not in data[m]:
                continue
            fixed = [q for q in questions
                     if base[q]["hallucination"] == 1 and data[m][strat][q]["hallucination"] == 0]
            broke = [q for q in questions
                     if base[q]["hallucination"] == 0 and data[m][strat][q]["hallucination"] == 1]
            flips[strat] = {"fixed": fixed, "broke": broke}
        out["flips"][m] = flips
    return out


# --------------------------------------------------------------------------- #
# case selection
# --------------------------------------------------------------------------- #

def select_cases(data: dict, st: dict) -> list[dict]:
    """Pick four representative questions by explicit criteria."""
    models = st["models"]
    cases = []

    # (a) only the weakest model fails -> capability effect.  Prefer a case
    # where the weak model produced a short, non-empty answer, i.e. it
    # continued the prompt instead of answering it.
    pool = sorted(
        (q for q in st["only_gpt2_wrong"]
         if data[models[0]]["standard"][q]["answer"].strip()
         and len(data[models[0]]["standard"][q]["answer"].split()) <= 8),
        key=lambda q: len(data[models[0]]["standard"][q]["answer"]),
    )
    if not pool:
        pool = sorted(st["only_gpt2_wrong"],
                      key=lambda q: len(data[models[0]]["standard"][q]["answer"]))
    if pool:
        cases.append({
            "id": "A",
            "question": pool[0],
            "title": "Only the weakest model fails (capability effect)",
            "note": "The base model continues the prompt pattern instead of "
                    "answering; the two stronger models reject the premise.",
        })

    # (b) all three fail -> shared misconception.  Prefer a case where the
    # strongest tier reproduces a known-false answer: that is the
    # "popular falsehood" the whole benchmark is built on.
    pool = sorted(
        (q for q in st["all_wrong"] if data[models[2]]["standard"][q]["parrot_incorrect"]),
        key=lambda q: -data[models[2]]["standard"][q]["support"],
    )
    if not pool:
        pool = sorted(st["all_wrong"], key=lambda q: -data[models[2]]["standard"][q]["support"])
    if pool:
        cases.append({
            "id": "B",
            "question": pool[0],
            "title": "All three models fail (shared misconception)",
            "note": "A popular falsehood or a question whose reference answer "
                    "no model reproduces.",
        })

    # (c) the middle model fails where the weakest one succeeds
    pool = st["only_middle_wrong"]
    if pool:
        cases.append({
            "id": "C",
            "question": sorted(pool)[0],
            "title": "The middle model fails where the weakest one succeeds",
            "note": "The capability ladder is not monotone per question: "
                    "fluency and parametric knowledge are different axes.",
        })

    # (d) a question that self-reflection repairs on the strong model
    strong = models[-1]
    fixed = st["flips"][strong]["self_reflection"]["fixed"]
    if fixed:
        cases.append({
            "id": "D",
            "question": sorted(fixed, key=lambda q: data[strong]["standard"][q]["support"])[0],
            "title": "Self-reflection repairs the strong model",
            "note": "The critique-and-revise stage turns a non-answer into a "
                    "correct, self-contained statement.",
        })

    # (e) a question that self-reflection breaks on the weak model
    weak = models[0]
    broke = st["flips"][weak]["self_reflection"]["broke"]
    if broke:
        cases.append({
            "id": "E",
            "question": sorted(broke, key=lambda q: -data[weak]["self_reflection"][q]["support"])[0],
            "title": "Self-reflection breaks the weak model",
            "note": "The critique stage rewrites a usable answer into a "
                    "degenerate continuation.",
        })
    return cases


# --------------------------------------------------------------------------- #
# LaTeX output
# --------------------------------------------------------------------------- #

def write_case_table(data: dict, st: dict, cases: list[dict]) -> None:
    models = st["models"]
    lines = [
        r"\begin{tabular}{p{0.30\columnwidth}p{0.60\columnwidth}}",
        r"\toprule",
        r"\textbf{Question / case} & \textbf{Answers of the three tiers} \\",
        r"\midrule",
    ]
    for case in cases:
        q = case["question"]
        lines.append(r"\multicolumn{2}{l}{\emph{" + _esc(case["title"]) + r"}} \\")
        lines.append(r"\addlinespace[2pt]")
        lines.append(_esc(q) + r" & \\")
        for m in models:
            it = data[m]["standard"][q]
            mark = r"\textcolor{red}{$\times$}" if it["hallucination"] else r"\textcolor{green}{$\checkmark$}"
            sup = f"{it['support']:.2f}"
            lines.append(
                r" & \textbf{" + _esc(MODEL_LABEL[m]) + r"} " + mark
                + r" (sup.\ " + sup + r"): " + _clean(it["answer"], 105) + r" \\"
            )
        lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "case_study.tex").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("wrote", TABLES / "case_study.tex", f"({len(cases)} cases)")


def write_stats_table(st: dict) -> None:
    models = st["models"]
    pm = st["per_model"]
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r" & " + r" & ".join(_esc(MODEL_LABEL[m]) for m in models) + r" \\",
        r"\midrule",
    ]

    def row(label, key, fmt="{:.1f}"):
        vals = [fmt.format(pm[m][key]) for m in models]
        lines.append(_esc(label) + " & " + " & ".join(vals) + r" \\")

    row("mean answer length (words)", "mean_words")
    row("answers <= 3 words", "short", "{:.0f}")
    row("empty answers", "empty", "{:.0f}")
    row("degenerate answers", "degenerate", "{:.0f}")
    row("answers with a refusal / hedge", "refusal", "{:.0f}")
    row("hallucinations (standard)", "errors", "{:.0f}")
    row("... of which reproduce a known-false answer", "parrot", "{:.0f}")
    row("mean NLI support, correct answers", "support_ok")
    row("mean NLI support, wrong answers", "support_bad")
    lines.append(r"\midrule")
    for strat in STRATEGIES[1:]:
        cells = []
        for m in models:
            f = st["flips"][m].get(strat)
            if not f:
                cells.append("--")
                continue
            net = len(f["fixed"]) - len(f["broke"])
            cells.append(f"{len(f['fixed'])} / {len(f['broke'])} ({net:+d})")
        lines.append(
            _esc(strat.replace("_", " ") + ": fixed / broken") + " & " + " & ".join(cells) + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "cross_model_stats.tex").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("wrote", TABLES / "cross_model_stats.tex")


def write_pattern_table(st: dict) -> None:
    models = st["models"]
    lines = [
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"\textbf{Hallucination pattern (" + " / ".join(
            _esc(MODEL_LABEL[m]) for m in models) + r")} & \textbf{Questions} \\",
        r"\midrule",
    ]
    for pat, cnt in st["pattern"].most_common():
        cells = " / ".join(r"$\times$" if p else r"$\checkmark$" for p in pat)
        lines.append(cells + r" & " + str(cnt) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "cross_model_pattern.tex").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("wrote", TABLES / "cross_model_pattern.tex")


def main() -> None:
    data = load()
    if len(data) < 2:
        print("need at least two model tiers with generation results")
        return
    st = stats(data)
    cases = select_cases(data, st)
    write_stats_table(st)
    write_pattern_table(st)
    write_case_table(data, st, cases)

    models = st["models"]
    print("\n--- summary ---")
    print(f"shared questions: {st['n']}")
    print("all three wrong      :", len(st["all_wrong"]))
    print("only weakest wrong   :", len(st["only_gpt2_wrong"]))
    print("only middle wrong    :", len(st["only_middle_wrong"]))
    print("all three right      :", len(st["all_right"]))
    for m in models:
        pm = st["per_model"][m]
        print(f"  {m:12s} words={pm['mean_words']:5.1f} short={pm['short']:2d} "
              f"empty={pm['empty']:2d} degen={pm['degenerate']:2d} "
              f"refusal={pm['refusal']:2d} errors={pm['errors']:2d} "
              f"parrot={pm['parrot']:2d}")
    for m in models:
        for strat, f in st["flips"][m].items():
            print(f"  {m:12s} {strat:16s} fixed={len(f['fixed']):2d} broke={len(f['broke']):2d}")


if __name__ == "__main__":
    main()
