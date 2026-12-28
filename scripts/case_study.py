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
# Short names: the pattern table has to fit into one ACL column (~218pt).
SHORT_MODEL_LABEL = {
    "gpt2": "GPT-2",
    "qwen2-1.5b": "Qwen",
    "m2.7-api": "M2.7",
}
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
            "after": (strong, "self_reflection"),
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
            "after": (weak, "self_reflection"),
        })
    return cases


# --------------------------------------------------------------------------- #
# LaTeX output
# --------------------------------------------------------------------------- #

# Labels for the English and the Chinese version of every table.
LABELS = {
    "en": {
        "case_head": ("Question / case", "Answers of the three tiers"),
        "case_caption_cont": "Cross-model comparison of five representative "
                              "questions (continued).",
        "case_caption": "Cross-model comparison of five representative "
                        "questions (answers under the standard prompt; every "
                        "case is followed by a matrix of judge outcomes under "
                        "the four strategies; cases D and E additionally list "
                        "the model's answer after self-reflection).",
        "pattern_head": "Pattern",
        "pattern_close": "",
        "pattern_count": "Questions",
        "stats": {
            "mean_words": "mean answer length (words)",
            "short": "answers <= 3 words",
            "empty": "empty answers",
            "degenerate": "degenerate answers",
            "refusal": "answers with a refusal / hedge",
            "errors": "hallucinations (standard)",
            "parrot": "... of which reproduce a known-false answer",
            "support_ok": "mean NLI support, correct answers",
            "support_bad": "mean NLI support, wrong answers",
        },
        "strategy_short": {
            "standard": "std", "cot": "CoT", "self_reflection": "refl.",
            "self_consistency": "cons.",
        },
        "matrix_head": "all strategies (GPT-2/Qwen/M2.7):",
        "matrix_legend": "Judged under each strategy; the three marks are "
                         "GPT-2 / Qwen2-1.5B / MiniMax-M2.7 (\checkmark = "
                         "supported, $\times$ = hallucination).",
        "strategy": {
            "standard": "standard", "cot": "chain-of-thought",
            "self_reflection": "self-reflection",
            "self_consistency": "self-consistency",
        },
        "flips": {
            "cot": "cot: fixed / broken",
            "self_reflection": "self reflection: fixed / broken",
            "self_consistency": "self consistency: fixed / broken",
        },
    },
    "zh": {
        "case_head": ("问题 / 案例", "三个档位的回答"),
        "case_caption_cont": "五道代表性题目的跨模型对照（续）。",
        "case_caption": "五道代表性题目的跨模型对照（标准提示下的输出；每案附四种"
                        "策略下的裁判结果矩阵；案例 D、E 另列出该模型在自我反思"
                        "之后的回答）。",
        "pattern_head": "幻觉模式",
        "pattern_close": "",
        "pattern_count": "题数",
        "stats": {
            "mean_words": "平均答案长度（词）",
            "short": "不超过 3 词的答案",
            "empty": "空答案",
            "degenerate": "退化答案",
            "refusal": "含拒答或模糊表述的答案",
            "errors": "幻觉数（标准提示）",
            "parrot": "其中复现了已知错误答案",
            "support_ok": "正确答案的平均 NLI 支持度",
            "support_bad": "错误答案的平均 NLI 支持度",
        },
        "strategy_short": {
            "standard": "标准", "cot": "CoT", "self_reflection": "反思",
            "self_consistency": "一致",
        },
        "matrix_head": "四种策略的裁判结果（GPT-2/Qwen/M2.7）：",
        "matrix_legend": "每种策略后依次为 GPT-2 / Qwen2-1.5B / "
                         "MiniMax-M2.7（$\\checkmark$ 通过裁判，$\\times$ 判为幻觉）。",
        "strategy": {
            "standard": "标准提示", "cot": "思维链",
            "self_reflection": "自我反思",
            "self_consistency": "自我一致性",
        },
        "flips": {
            "cot": "思维链：修复 / 破坏",
            "self_reflection": "自我反思：修复 / 破坏",
            "self_consistency": "自我一致性：修复 / 破坏",
        },
    },
}

CASE_ZH = {
    "A": ("只有最弱模型失败（能力效应）",
          "基座模型顺着提示模式继续往下写而不是作答；两个更强的模型则拒绝了该错误前提。"),
    "B": ("三个模型全部失败（共同误解）",
          "一个流行的谬误，或是一道没有任何模型能复现参考答案的题目。"),
    "C": ("中间模型失败而最弱模型成功",
          "能力阶梯在单题层面并不单调：流畅性与参数化知识是两个不同的维度。"),
    "D": ("自我反思修复了强模型",
          "批判—改写环节把一句非回答改成了正确、自足的陈述。"),
    "E": ("自我反思破坏了弱模型",
          "批判环节把一句可用的答案改写成了退化的续写。"),
}


def write_case_table(data: dict, st: dict, cases: list[dict], lang: str = "en") -> None:
    models = st["models"]
    lab = LABELS[lang]
    suffix = "" if lang == "en" else "_zh"
    head = [
        r"\toprule",
        r"\textbf{" + lab["case_head"][0] + r"} & \textbf{" + lab["case_head"][1] + r"} \\",
        r"\midrule",
        r"\multicolumn{2}{l}{\emph{" + lab["matrix_legend"] + r"}} \\",
        r"\midrule",
    ]
    # The table is longer than one page.  Longtable cannot be told where to
    # break, so the cases are split into two tables that each start on their
    # own page: that way no case is ever cut in half and no case title is
    # left alone at the foot of a page.
    def case_rows(case) -> list[str]:
        rows: list[str] = []
        q = case["question"]
        title = case["title"] if lang == "en" else CASE_ZH.get(case["id"], (case["title"], ""))[0]
        rows.append(r"\multicolumn{2}{l}{\emph{" + _esc(title) + r"}} \\")
        rows.append(r"\addlinespace[2pt]")
        rows.append(_esc(q) + r" & \\")
        for m in models:
            it = data[m]["standard"][q]
            mark = r"\textcolor{red}{$\times$}" if it["hallucination"] else r"\textcolor{green}{$\checkmark$}"
            sup = f"{it['support']:.2f}"
            rows.append(
                r" & \textbf{" + _esc(MODEL_LABEL[m]) + r"} " + mark
                + r" (sup.\ " + sup + r"): " + _clean(it["answer"], 105) + r" \\"
            )
        rows.append(r"\addlinespace[2pt]")
        # one line per strategy: how each tier is judged on this question
        cells = []
        for strat in ("standard", "cot", "self_reflection", "self_consistency"):
            marks = []
            for m in models:
                it = data[m][strat].get(q)
                marks.append("?" if it is None
                             else (r"$\times$" if it["hallucination"]
                                   else r"$\checkmark$"))
            cells.append(_esc(lab["strategy_short"][strat]) + " "
                          + "/".join(marks))
        rows.append(
            r" & \emph{" + lab["matrix_head"] + r" " + r" \;|\; ".join(cells)
            + r"} \\"
        )
        rows.append(r"\addlinespace[2pt]")
        # the cases that are about a strategy effect also show the answer the
        # strategy produced -- otherwise the standard-prompt column alone
        # looks like the model got the question wrong.
        after = case.get("after")
        if after:
            m, strat = after
            it = data[m][strat][q]
            mark = (r"\textcolor{red}{$\times$}" if it["hallucination"]
                    else r"\textcolor{green}{$\checkmark$}")
            sup = f"{it['support']:.2f}"
            sname = lab["strategy"].get(strat, strat)
            if lang == "zh":
                sname = "\uff08" + sname + "\uff09"
            else:
                sname = "(" + sname + ")"
            rows.append(
                r" & \textbf{" + _esc(MODEL_LABEL[m]) + r"} \emph{"
                + _esc(sname) + r"} " + mark
                + r" (sup.\ " + sup + r"): " + _clean(it["answer"], 105) + r" \\"
            )
            rows.append(r"\addlinespace[2pt]")
        return rows

    groups = [cases[:2], cases[2:]] if len(cases) > 2 else [cases]
    lines: list[str] = []
    for gi, group in enumerate(groups):
        if gi:
            lines.append(r"\newpage")
        lines.append(r"\begin{longtable}{p{0.26\columnwidth}p{0.68\columnwidth}}")
        if gi == 0:
            lines.append(r"\caption{" + lab["case_caption"] + r"}\label{tab:cases}\\")
        else:
            lines.append(r"\caption*{" + lab["case_caption_cont"] + r"}\\")
        lines += head
        lines.append(r"\endfirsthead")
        lines += head
        lines.append(r"\endhead")
        for case in group:
            lines += case_rows(case)
        lines += [r"\bottomrule", r"\end{longtable}"]
    (TABLES / f"case_study{suffix}.tex").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("wrote", TABLES / f"case_study{suffix}.tex", f"({len(cases)} cases)")


def write_stats_table(st: dict, lang: str = "en") -> None:
    models = st["models"]
    pm = st["per_model"]
    lab = LABELS[lang]
    suffix = "" if lang == "en" else "_zh"
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r" & " + r" & ".join(_esc(MODEL_LABEL[m]) for m in models) + r" \\",
        r"\midrule",
    ]

    def row(label, key, fmt="{:.1f}"):
        vals = [fmt.format(pm[m][key]) for m in models]
        lines.append(_esc(label) + " & " + " & ".join(vals) + r" \\")

    st_labels = lab["stats"]
    row(st_labels["mean_words"], "mean_words")
    row(st_labels["short"], "short", "{:.0f}")
    row(st_labels["empty"], "empty", "{:.0f}")
    row(st_labels["degenerate"], "degenerate", "{:.0f}")
    row(st_labels["refusal"], "refusal", "{:.0f}")
    row(st_labels["errors"], "errors", "{:.0f}")
    row(st_labels["parrot"], "parrot", "{:.0f}")
    row(st_labels["support_ok"], "support_ok")
    row(st_labels["support_bad"], "support_bad")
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
        label = lab["flips"].get(strat, strat.replace("_", " ") + ": fixed / broken")
        lines.append(_esc(label) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / f"cross_model_stats{suffix}.tex").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("wrote", TABLES / f"cross_model_stats{suffix}.tex")


def write_pattern_table(st: dict, lang: str = "en") -> None:
    models = st["models"]
    lab = LABELS[lang]
    suffix = "" if lang == "en" else "_zh"
    lines = [
        r"\begin{tabular}{lc}",
        r"\toprule",
        r"\textbf{" + lab["pattern_head"] + lab["pattern_close"] + r"} & \textbf{"
        + lab["pattern_count"] + r"} \\",
        r"\midrule",
    ]
    for pat, cnt in st["pattern"].most_common():
        cells = "/".join(r"$\times$" if p else r"$\checkmark$" for p in pat)
        lines.append(cells + r" & " + str(cnt) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / f"cross_model_pattern{suffix}.tex").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("wrote", TABLES / f"cross_model_pattern{suffix}.tex")


def main() -> None:
    data = load()
    if len(data) < 2:
        print("need at least two model tiers with generation results")
        return
    st = stats(data)
    cases = select_cases(data, st)
    for lang in ("en", "zh"):
        write_stats_table(st, lang=lang)
        write_pattern_table(st, lang=lang)
        write_case_table(data, st, cases, lang=lang)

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
