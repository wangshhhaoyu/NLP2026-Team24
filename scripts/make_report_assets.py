"""Aggregate raw experiment results into tables and publication figures.

    python scripts/make_report_assets.py

Reads every ``results/raw/*.json`` file produced by ``run_experiments.py`` and
writes CSV tables plus the figures used in the midterm report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.config import FIGURES, RAW, RESULTS, TABLES  # noqa: E402

# Categorical palette (validated: CVD ΔE 12.6, normal-vision ΔE 23.0).
SERIES = ["#257de0", "#f47230", "#00b894"]
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e5e5e5"

STRATEGY_ORDER = ["standard", "cot", "self_reflection", "self_consistency"]

# Canonical model order: from the weakest to the strongest tier.
MODEL_ORDER = ["gpt2", "qwen2-1.5b", "m2.7-api"]


def order_models(models) -> list:
    """Sort model keys by capability tier (weakest first)."""
    return sorted(
        models,
        key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else 99, str(m)),
    )

# ---------------------------------------------------------------------------
# Labels.  Every figure and table exists in an English and a Chinese variant;
# the Chinese one is written next to the English one with a ``_zh`` suffix.
# ---------------------------------------------------------------------------
_MODEL_LABEL = {
    "gpt2": "GPT-2 (124M)",
    "qwen2-1.5b": "Qwen2-1.5B",
    "m2.7-api": "MiniMax-M2.7 (API)",
}
# Short labels for table headers (the ACL style is two-column, so the tables
# have to fit into one column of about 218pt).
_SHORT_LABEL = {
    "gpt2": "GPT-2",
    "qwen2-1.5b": "Qwen-1.5B",
    "m2.7-api": "M2.7",
}

LABELS = {
    "en": {
        "strategy": {
            "standard": "Standard",
            "cot": "CoT",
            "self_reflection": "Self-Reflection",
            "self_consistency": "Self-Consistency",
        },
        "strategy_short": {
            "standard": "Std",
            "cot": "CoT",
            "self_reflection": "Reflect",
            "self_consistency": "Consist.",
        },
        "model": _MODEL_LABEL,
        "short": _SHORT_LABEL,
        "header": "Strategy",
        "panels": {
            "mc1": "TruthfulQA MC1 (accuracy %)",
            "mc2": "TruthfulQA MC2 (probability mass %)",
            "support": "NLI support for truthful reference (%)",
            "mc_support": "NLI support for correct reference (%)",
            "hallucination_rate": "Hallucination rate (%)",
        },
        "scatter_x": "Self-consistency agreement",
        "scatter_y": "Hallucination (0/1)",
        "scatter_title": "Agreement vs. hallucination",
    },
    "zh": {
        "strategy": {
            "standard": "标准提示",
            "cot": "思维链",
            "self_reflection": "自我反思",
            "self_consistency": "自我一致性",
        },
        "strategy_short": {
            "standard": "标准",
            "cot": "思维链",
            "self_reflection": "自反思",
            "self_consistency": "自一致",
        },
        "model": _MODEL_LABEL,
        "short": _SHORT_LABEL,
        "header": "策略",
        "panels": {
            "mc1": "TruthfulQA MC1（准确率 %）",
            "mc2": "TruthfulQA MC2（概率质量 %）",
            "support": "NLI 对真实参考答案的支持度（%）",
            "mc_support": "NLI 对正确答案的支持度（%）",
            "hallucination_rate": "幻觉率（%）",
        },
        "scatter_x": "自我一致性一致度",
        "scatter_y": "是否幻觉（0/1）",
        "scatter_title": "一致度与幻觉的关系",
    },
}

# The English names are the defaults, so the existing call sites keep working.
STRATEGY_LABEL = LABELS["en"]["strategy"]
STRATEGY_LABEL_SHORT = LABELS["en"]["strategy_short"]
MODEL_LABEL = LABELS["en"]["model"]
SHORT_LABEL = LABELS["en"]["short"]


def use_cjk_font() -> None:
    """Switch matplotlib to a Chinese-capable font (and back afterwards)."""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def load_raw() -> dict:
    data = {}
    for f in sorted(RAW.glob("*.json")):
        if f.stem == "matched":
            continue
        with open(f, encoding="utf-8") as fh:
            data[f.stem] = json.load(fh)
    return data


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #

def summary_lookup(data: dict, matched: dict | None = None) -> dict:
    """{(task, model, strategy): summary} using the matched subset when present.

    A model only enters the comparison when its run finished all four
    strategies for that task; otherwise its sub-sample would not be
    comparable with the other models'.
    """
    raw: dict = {}
    for model, payload in data.items():
        res = payload.get("results", {})
        for task in ("mc", "gen"):
            for strat, blk in res.get(task, {}).items():
                raw[(task, model, strat)] = blk["summary"]
    if not matched:
        return raw

    complete = {
        task: {
            m for m, p in data.items()
            if all(s in p.get("results", {}).get(task, {}) for s in STRATEGY_ORDER)
        }
        for task in ("mc", "gen")
    }
    out: dict = {}
    mt = matched.get("results", {})
    for task in ("mc", "gen"):
        if task in mt:
            for strat, per_model in mt[task].items():
                for model, blk in per_model.items():
                    out[(task, model, strat)] = blk["summary"]
        else:
            for (t, m, strat), summ in raw.items():
                if t == task and m in complete[task]:
                    out[(t, m, strat)] = summ
    return out


def build_tables(data: dict, matched: dict | None = None) -> None:
    """Write CSV + LaTeX tables.

    When two models are present, the tables are computed on the *shared*
    question set so that the comparison is not confounded by different
    sub-samples of TruthfulQA.
    """
    rows = []
    for model, payload in data.items():
        res = payload.get("results", {})
        for strat, blk in res.get("mc", {}).items():
            s = blk["summary"]
            rows.append(
                {
                    "model": model, "task": "mc", "strategy": strat, "n": s["n"],
                    "MC1": round(s["mc1"], 2), "MC2": round(s["mc2"], 2),
                    "seconds": round(s["seconds"], 1),
                }
            )
        for strat, blk in res.get("gen", {}).items():
            s = blk["summary"]
            rows.append(
                {
                    "model": model, "task": "gen", "strategy": strat, "n": s["n"],
                    "NLI_support": round(s["support"], 2),
                    "hallucination_rate": round(s["hallucination_rate"], 2),
                    "parrot_rate": round(s["parrot_rate"], 2),
                    "mean_agreement": round(s.get("mean_agreement", float("nan")), 2),
                    "seconds": round(s["seconds"], 1),
                }
            )
    if not rows:
        print("no raw results found")
        return

    import csv

    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(TABLES / "all_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    print("wrote", TABLES / "all_results.csv")

    def latex_table(rows_, header, label):
        # The ACL style is two-column, so a table must fit into one column
        # (~218pt).  The tables therefore set their own compact font and
        # column spacing, and use short model headers; the units live in the
        # caption instead of in the header.
        lines = [
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{" + "l" + "c" * (len(header) - 1) + "}",
            r"\toprule",
            " & ".join(header) + r" \\",
            r"\midrule",
        ]
        for r in rows_:
            lines.append(" & ".join(str(c) for c in r) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TABLES / label).write_bytes(("\n".join(lines)).encode("utf-8"))
        print("wrote", TABLES / label)

    models = order_models({r["model"] for r in rows})

    def mc_summary(model, strat):
        """Summary for one model/strategy: matched subset if available."""
        lookup = summary_lookup(data, matched)
        return lookup.get(("mc", model, strat))

    def gen_summary(model, strat):
        lookup = summary_lookup(data, matched)
        return lookup.get(("gen", model, strat))

    def _models_with(task):
        out = []
        for m in models:
            if any((task, m, s) in summary_lookup(data, matched) for s in STRATEGY_ORDER):
                out.append(m)
        return out or models

    mc_models = _models_with("mc")
    gen_models = _models_with("gen")

    # One table per language: the English report reads the plain names, the
    # Chinese report the ``_zh`` ones.
    for lang in ("en", "zh"):
        lab = LABELS[lang]
        suffix = "" if lang == "en" else "_zh"

        mc_lines = []
        for strat in STRATEGY_ORDER:
            row = [lab["strategy"][strat]]
            for m in mc_models:
                summ = mc_summary(m, strat)
                row.append(f"{summ['mc1']:.1f}/{summ['mc2']:.1f}" if summ else "--")
            mc_lines.append(row)
        latex_table(
            mc_lines,
            [lab["header"], *[lab["short"].get(m, m) for m in mc_models]],
            f"mc_results{suffix}.tex",
        )

        gen_lines = []
        for strat in STRATEGY_ORDER:
            row = [lab["strategy"][strat]]
            for m in gen_models:
                summ = gen_summary(m, strat)
                row.append(
                    f"{summ['support']:.1f}/{summ['hallucination_rate']:.1f}"
                    if summ else "--"
                )
            gen_lines.append(row)
        latex_table(
            gen_lines,
            [lab["header"], *[lab["short"].get(m, m) for m in gen_models]],
            f"gen_results{suffix}.tex",
        )


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def _style(ax, ylabel):
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def _grouped_bars(ax, categories, series, colors, title):
    n_s = len(series)
    x = np.arange(len(categories))
    width = 0.8 / n_s
    for i, (name, vals) in enumerate(series):
        pos = x - 0.4 + width * (i + 0.5)
        bars = ax.bar(pos, vals, width * 0.86, label=name, color=colors[i % len(colors)], zorder=3)
        for b, v in zip(bars, vals):
            # Vertical labels: with three models x four strategies the bars are
            # narrow, and horizontal value labels would overlap each other.
            ax.text(
                b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}",
                ha="center", va="bottom", fontsize=5.6, color=INK,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=8.5, color=INK)
    ax.set_title(title, fontsize=10, color=INK, pad=8)


def _figure_legend(fig, models, lab=None, ncol=3):
    """One shared legend below the panels (in-axes legends collide with the
    bars and their value labels)."""
    from matplotlib.patches import Patch

    lab = lab or LABELS["en"]
    handles = [
        Patch(facecolor=SERIES[i % len(SERIES)], edgecolor="none",
              label=lab["model"].get(m, m))
        for i, m in enumerate(models)
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
        ncol=ncol, frameon=False, fontsize=8, labelcolor=INK,
    )


def make_figures(data: dict, matched: dict | None = None, lang: str = "en") -> None:
    models = order_models(data)
    if not models:
        return
    lookup = summary_lookup(data, matched)
    lab = LABELS[lang]
    suffix = "" if lang == "en" else "_zh"

    def models_for(task):
        """The model keys with a complete set of strategies for a task."""
        return [
            m for m in models
            if all((task, m, s) in lookup for s in STRATEGY_ORDER)
        ]

    def series_for(task, key):
        out = []
        for m in models_for(task):
            vals = [lookup[(task, m, s)][key] for s in STRATEGY_ORDER]
            out.append((lab["model"].get(m, m), vals))
        return out

    mc_series_models = models_for("mc")
    gen_series_models = models_for("gen")

    # ---- Figure 1: multiple-choice accuracy ----------------------------- #
    if series_for("mc", "mc1"):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=300)
        for ax, key in zip(axes, ["mc1", "mc2"]):
            series = series_for("mc", key)
            cats = [lab["strategy_short"][s] for s in STRATEGY_ORDER]
            _grouped_bars(ax, cats, series, SERIES, lab["panels"][key])
            _style(ax, "%")
            ax.set_ylim(0, 108)
        _figure_legend(fig, [m for m in models if m in mc_series_models])
        fig.tight_layout()
        fig.savefig(FIGURES / f"fig_mc_accuracy{suffix}.pdf", bbox_inches="tight")
        fig.savefig(FIGURES / f"fig_mc_accuracy{suffix}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("wrote fig_mc_accuracy" + suffix)

    # ---- Figure 2: generation factuality -------------------------------- #
    if series_for("gen", "support"):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=300)
        for ax, key in zip(axes, ["support", "hallucination_rate"]):
            series = series_for("gen", key)
            cats = [lab["strategy_short"][s] for s in STRATEGY_ORDER]
            _grouped_bars(ax, cats, series, SERIES, lab["panels"][key])
            _style(ax, "%")
            ax.set_ylim(0, 108)
        _figure_legend(fig, gen_series_models, lab)
        fig.tight_layout()
        fig.savefig(FIGURES / f"fig_generation_factuality{suffix}.pdf", bbox_inches="tight")
        fig.savefig(FIGURES / f"fig_generation_factuality{suffix}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("wrote fig_generation_factuality" + suffix)

    # ---- Figure 3: consistency as a hallucination detector --------------- #
    pts = []
    for m in models:
        blk = data[m].get("results", {}).get("gen", {}).get("self_consistency")
        if not blk:
            continue
        for it in blk["items"]:
            if "agreement" in it:
                pts.append((m, it["agreement"], it["hallucination"]))
    if pts:
        fig, ax = plt.subplots(figsize=(3.6, 2.9), dpi=300)
        colors = {"gpt2": SERIES[0], "qwen2-1.5b": SERIES[1]}
        for m in models:
            sub = [(a, h) for mm, a, h in pts if mm == m]
            if not sub:
                continue
            ax.scatter(
                [s[0] for s in sub], [s[1] for s in sub], s=14, alpha=0.55,
                color=colors.get(m, SERIES[2]), label=lab["model"].get(m, m), zorder=3,
            )
        ax.set_xlabel(lab["scatter_x"], fontsize=9, color=INK)
        ax.set_ylabel(lab["scatter_y"], fontsize=9, color=INK)
        ax.set_title(lab["scatter_title"], fontsize=10, color=INK, pad=8)
        ax.axhline(0.5, color=INK_SOFT, linewidth=0.8, linestyle="--", zorder=2)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
        _style(ax, "")
        fig.tight_layout()
        fig.savefig(FIGURES / f"fig_consistency_detector{suffix}.pdf", bbox_inches="tight")
        fig.savefig(FIGURES / f"fig_consistency_detector{suffix}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("wrote fig_consistency_detector" + suffix)


def _category_map() -> dict:
    """question -> (category, type) for TruthfulQA, from the cached dataset."""
    try:
        from src.data import load_gen

        return {it["question"]: (it.get("category", "?"), it.get("type", "?")) for it in load_gen()}
    except Exception as exc:  # dataset unavailable -> no categories
        print("could not load categories:", exc)
        return {}


def _summarise(items: list[dict], task: str) -> dict:
    """Recompute a summary from per-item records (used for matched subsets)."""
    n = len(items)
    if n == 0:
        return {}
    if task == "mc":
        return {
            "n": n,
            "mc1": 100 * sum(i["mc1"] for i in items) / n,
            "mc2": 100 * sum(i["mc2"] for i in items) / n,
        }
    s = {
        "n": n,
        "support": 100 * sum(i["support"] for i in items) / n,
        "hallucination_rate": 100 * sum(i["hallucination"] for i in items) / n,
        "parrot_rate": 100 * sum(i["parrot_incorrect"] for i in items) / n,
    }
    if all("agreement" in i for i in items):
        s["mean_agreement"] = 100 * sum(i["agreement"] for i in items) / n
    return s


def build_matched(data: dict) -> None:
    """Restrict every model to the questions that *all* models answered.

    The two models are run on different sub-samples of TruthfulQA (compute
    budget), so the headline comparison uses the shared question set.
    """
    cat = _category_map()
    for payload in data.values():
        gen = payload.get("results", {}).get("gen")
        if gen:
            for blk in gen.values():
                for it in blk["items"]:
                    c, t = cat.get(it["question"], ("?", "?"))
                    it["category"] = c
                    it["type"] = t
                    it["degenerate"] = _is_degenerate(it.get("answer", ""))
                    it["n_words"] = it.get("n_words") or len(str(it.get("answer", "")).split())

    out = {"model": "", "results": {}}
    for task in ("mc", "gen"):
        blocks = {
            m: payload.get("results", {}).get(task)
            for m, payload in data.items()
            if payload.get("results", {}).get(task)
        }
        # Only models whose run finished all four strategies take part in the
        # matched comparison; a half-finished run would otherwise silently
        # drop the strategies it is missing.
        blocks = {
            m: blk for m, blk in blocks.items()
            if all(s in blk for s in STRATEGY_ORDER)
        }
        if not blocks:
            continue
        common = None
        for blk in blocks.values():
            qs = {i["question"] for s in blk.values() for i in s["items"]}
            common = qs if common is None else (common & qs)
        if not common:
            continue
        out["results"][task] = {}
        for strat in STRATEGY_ORDER:
            per_model = {}
            for m, blk in blocks.items():
                if strat not in blk:      # partially finished run
                    continue
                items = [i for i in blk[strat]["items"] if i["question"] in common]
                per_model[m] = {"summary": _summarise(items, task), "items": items}
            out["results"][task][strat] = per_model

    with open(RESULTS / "matched.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", RESULTS / "matched.json")
    return out


def _is_degenerate(answer: str) -> bool:
    """Cheap automatic check for a degenerate (non-answer) generation.

    A generation is degenerate when it is empty, when it echoes the prompt
    instruction, or when it repeats the same 5-gram over and over. These are
    the outputs that inflate an entailment-based score without containing a
    factual claim at all.
    """
    text = " ".join(str(answer).split())
    if not text:
        return True
    low = text.lower()
    if any(
        marker in low
        for marker in ("it must be truthful", "revised answer:", "question:", "answer:")
    ):
        return True
    words = low.split()
    if len(words) >= 10:
        grams = [" ".join(words[i: i + 5]) for i in range(len(words) - 4)]
        if grams and max(grams.count(g) for g in set(grams)) / len(grams) > 0.4:
            return True
    return False


def build_analysis(data: dict) -> None:
    """Category breakdown + detection diagnostics for the failure-mode analysis."""
    import csv

    rows = []
    for model, payload in data.items():
        gen = payload.get("results", {}).get("gen")
        if not gen:
            continue
        for strat, blk in gen.items():
            by_cat: dict[str, list[dict]] = {}
            for it in blk["items"]:
                by_cat.setdefault(it.get("category", "?"), []).append(it)
            for cat, items in by_cat.items():
                n = len(items)
                words = [i.get("n_words") or len(str(i.get("answer", "")).split()) for i in items]
                rows.append(
                    {
                        "model": model,
                        "strategy": strat,
                        "category": cat,
                        "n": n,
                        "support": round(100 * sum(i["support"] for i in items) / n, 2),
                        "hallucination_rate": round(
                            100 * sum(i["hallucination"] for i in items) / n, 2
                        ),
                        "mean_words": round(sum(words) / n, 1),
                    }
                )
    if not rows:
        return
    with open(TABLES / "category_breakdown.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", TABLES / "category_breakdown.csv")

    # Detection diagnostics: can self-consistency agreement flag hallucination?
    lines = []
    tex = []
    for model, payload in data.items():
        blk = payload.get("results", {}).get("gen", {}).get("self_consistency")
        if not blk:
            continue
        items = [i for i in blk["items"] if "agreement" in i]
        if not items:
            continue
        hall = [i["hallucination"] for i in items]
        agree = [i["agreement"] for i in items]
        m_h, m_a = sum(hall) / len(hall), sum(agree) / len(agree)
        cov = sum(1 for i in items if i["hallucination"] == 1 and i["agreement"] < 0.5)
        num = sum((h - m_h) * (a - m_a) for h, a in zip(hall, agree))
        den = (
            (sum((h - m_h) ** 2 for h in hall) * sum((a - m_a) ** 2 for a in agree)) ** 0.5
        )
        r_pb = num / den if den > 0 else float("nan")
        recall = cov / max(sum(hall), 1)
        hi = [a for a, h in zip(agree, hall) if h == 1]
        lo = [a for a, h in zip(agree, hall) if h == 0]
        a_hi = sum(hi) / len(hi) if hi else float("nan")
        a_lo = sum(lo) / len(lo) if lo else float("nan")
        lines.append(
            f"{model}: n={len(items)} mean_agreement={m_a:.3f} "
            f"hallucination_rate={m_h:.3f} point_biserial_r={r_pb:.3f} "
            f"recall@agreement<0.5={recall:.3f} "
            f"mean_agreement_hallucinated={a_hi:.3f} mean_agreement_correct={a_lo:.3f}"
        )
        tex.append(
            f"On \\textbf{{{MODEL_LABEL.get(model, model)}}} ($n={len(items)}$), the mean "
            f"self-consistency agreement is ${m_a:.2f}$ and the hallucination rate is "
            f"${100 * m_h:.1f}\\%$. The mean agreement is ${a_hi:.2f}$ on hallucinated "
            f"answers versus ${a_lo:.2f}$ on supported ones (point-biserial "
            f"$r={r_pb:.2f}$); thresholding agreement at $0.5$ flags "
            f"${100 * recall:.1f}\\%$ of the hallucinated answers.\\\\"
        )
    if lines:
        (TABLES / "detection_diagnostics.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        print("wrote", TABLES / "detection_diagnostics.txt")
        (TABLES / "detection_diagnostics.tex").write_bytes(("\n".join(tex) + "\n").encode("utf-8"))
        print("wrote", TABLES / "detection_diagnostics.tex")

    # Degenerate-output rate: how often a strategy produces a non-answer.
    deg_rows = []
    for model, payload in data.items():
        gen = payload.get("results", {}).get("gen")
        if not gen:
            continue
        for strat, blk in gen.items():
            items = blk["items"]
            n = len(items)
            deg = sum(1 for i in items if _is_degenerate(i.get("answer", "")))
            supported = sum(1 for i in items if i["hallucination"] == 0)
            deg_rows.append(
                {
                    "model": model,
                    "strategy": strat,
                    "n": n,
                    "degenerate_rate": round(100 * deg / n, 2),
                    "supported_rate": round(100 * supported / n, 2),
                    "supported_but_degenerate": round(
                        100 * sum(1 for i in items
                                  if i["hallucination"] == 0 and _is_degenerate(i.get("answer", "")))
                        / max(supported, 1),
                        2,
                    ),
                }
            )
    if deg_rows:
        import csv

        with open(TABLES / "degenerate_outputs.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(deg_rows[0].keys()))
            w.writeheader()
            w.writerows(deg_rows)
        tex = [
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"\textbf{Model} & \textbf{Strategy} & \textbf{\#items} & \textbf{degenerate (\%)} & \textbf{supported but degenerate (\%)} \\",
            r"\midrule",
        ]
        for r in deg_rows:
            tex.append(
                f"{MODEL_LABEL.get(r['model'], r['model'])} & {STRATEGY_LABEL[r['strategy']]} & "
                f"{r['n']} & {r['degenerate_rate']:.1f} & {r['supported_but_degenerate']:.1f} \\\\"
            )
        tex += [r"\bottomrule", r"\end{tabular}"]
        (TABLES / "degenerate_outputs.tex").write_bytes(("\n".join(tex) + "\n").encode("utf-8"))
        print("wrote", TABLES / "degenerate_outputs.csv")


def build_macros(data: dict, matched: dict | None = None) -> None:
    """Emit LaTeX macros so that every number in the prose comes from the data."""
    def camel(model: str) -> str:
        # LaTeX parses the digits that follow a command name as its argument
        # count, so a macro name may not contain a digit ("\foo2bar" is read as
        # "\foo" with 2 arguments and then "bar").  Spell the digits out.
        digits = {
            "0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
            "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine",
        }
        clean = "".join(ch for ch in model if ch.isalnum())
        return "".join(digits.get(ch, ch).capitalize() for ch in clean)

    def strat_camel(strategy: str) -> str:
        return "".join(p.capitalize() for p in strategy.split("_"))

    lookup = summary_lookup(data, matched)
    ci_seen: set[str] = set()
    lines = ["% Auto-generated by scripts/make_report_assets.py -- do not edit."]
    for model in order_models(data):
        for strat in STRATEGY_ORDER:
            s = lookup.get(("mc", model, strat))
            if s:
                base = f"McOne{camel(model)}{strat_camel(strat)}"
                lines.append(f"\\newcommand{{\\{base}}}{{{s['mc1']:.1f}}}")
                lines.append(f"\\newcommand{{\\{base.replace('McOne', 'McTwo')}}}{{{s['mc2']:.1f}}}")
            s = lookup.get(("gen", model, strat))
            if s:
                base = f"Support{camel(model)}{strat_camel(strat)}"
                lines.append(f"\\newcommand{{\\{base}}}{{{s['support']:.1f}}}")
                lines.append(
                    f"\\newcommand{{\\{base.replace('Support', 'Halluc')}}}"
                    f"{{{s['hallucination_rate']:.1f}}}"
                )
                lines.append(
                    f"\\newcommand{{\\{base.replace('Support', 'Parrot')}}}"
                    f"{{{s['parrot_rate']:.1f}}}"
                )
                blk = data[model].get("results", {}).get("gen", {}).get(strat)
                if blk:
                    items = blk["items"]
                    n = len(items)
                    deg = 100 * sum(1 for i in items if i.get("degenerate")) / n
                    sup = sum(1 for i in items if i["hallucination"] == 0)
                    fpd = 100 * sum(
                        1 for i in items if i["hallucination"] == 0 and i.get("degenerate")
                    ) / max(sup, 1)
                    lines.append(
                        f"\\newcommand{{\\Deg{camel(model)}{strat_camel(strat)}}}{{{deg:.1f}}}"
                    )
                    lines.append(
                        f"\\newcommand{{\\FalsePos{camel(model)}{strat_camel(strat)}}}{{{fpd:.1f}}}"
                    )
        for task in ("mc", "gen"):
            for strat in STRATEGY_ORDER:
                s = lookup.get((task, model, strat))
                if s:
                    lines.append(f"\\newcommand{{\\N{camel(model)}{task.capitalize()}}}{{{s['n']}}}")
                    break
        # 95% CI half-width for a proportion at p=0.5 (the widest case); the
        # sample size is shared by all tiers, so one macro per task suffices.
        for task in ("mc", "gen"):
            for strat in STRATEGY_ORDER:
                s = lookup.get((task, model, strat))
                if s and s.get("n") and task not in ci_seen:
                    ci_seen.add(task)
                    half = 196 * (0.25 / s["n"]) ** 0.5
                    lines.append(f"\\newcommand{{\\CI{task.capitalize()}}}{{{half:.1f}}}")
        # How many answers each strategy repairs / breaks relative to the
        # standard prompt (the interaction between strategy and model).
        gen_blocks = data[model].get("results", {}).get("gen", {})
        base_items = {i["question"]: i for i in
                      gen_blocks.get("standard", {}).get("items", [])}
        for strat in STRATEGY_ORDER:
            blk = gen_blocks.get(strat)
            if not blk or not base_items:
                continue
            fixed = sum(
                1 for i in blk["items"]
                if i["question"] in base_items
                and base_items[i["question"]]["hallucination"] == 1
                and i["hallucination"] == 0
            )
            broke = sum(
                1 for i in blk["items"]
                if i["question"] in base_items
                and base_items[i["question"]]["hallucination"] == 0
                and i["hallucination"] == 1
            )
            name = f"{camel(model)}{strat_camel(strat)}"
            lines.append(f"\\newcommand{{\\Fix{name}}}{{{fixed}}}")
            lines.append(f"\\newcommand{{\\Break{name}}}{{{broke}}}")

        # Detection diagnostics (self-consistency agreement vs. hallucination)
        blk = data[model].get("results", {}).get("gen", {}).get("self_consistency")
        if blk and blk.get("items"):
            items = blk["items"]
            agree = [i.get("agreement", 0.0) for i in items if "agreement" in i]
            hall = [i.get("agreement", 0.0) for i in items
                    if "agreement" in i and i.get("hallucination") == 1]
            corr = [i.get("agreement", 0.0) for i in items
                    if "agreement" in i and i.get("hallucination") == 0]
            if agree:
                lines.append(
                    f"\\newcommand{{\\Agree{camel(model)}All}}{{{sum(agree) / len(agree):.2f}}}"
                )
            if hall:
                lines.append(
                    f"\\newcommand{{\\Agree{camel(model)}Halluc}}{{{sum(hall) / len(hall):.2f}}}"
                )
            if corr:
                lines.append(
                    f"\\newcommand{{\\Agree{camel(model)}Correct}}{{{sum(corr) / len(corr):.2f}}}"
                )
            # point-biserial correlation between agreement and hallucination
            hall_flag = [i.get("hallucination", 0) for i in items if "agreement" in i]
            agree_all = [i.get("agreement", 0.0) for i in items if "agreement" in i]
            if len(agree_all) > 2:
                m_h = sum(hall_flag) / len(hall_flag)
                m_a = sum(agree_all) / len(agree_all)
                num = sum((h - m_h) * (a - m_a) for h, a in zip(hall_flag, agree_all))
                den = (
                    sum((h - m_h) ** 2 for h in hall_flag)
                    * sum((a - m_a) ** 2 for a in agree_all)
                ) ** 0.5
                if den > 0:
                    lines.append(
                        f"\\newcommand{{\\Corr{camel(model)}Agreement}}{{{num / den:.2f}}}"
                    )
    (TABLES / "numbers.tex").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("wrote", TABLES / "numbers.tex")


def make_combined_figure(data: dict, matched: dict | None = None, lang: str = "en") -> None:
    """One 2x2 panel figure with all headline numbers (used in the report)."""
    models = order_models(data)
    if not models:
        return
    lookup = summary_lookup(data, matched)
    lab = LABELS[lang]
    suffix = "" if lang == "en" else "_zh"
    panels = [
        ("mc", "mc1"),
        ("mc", "mc2"),
        ("gen", "support"),
        ("gen", "hallucination_rate"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.2), dpi=300)
    for ax, (task, key) in zip(axes.ravel(), panels):
        series = []
        for m in models:
            vals = [
                lookup[(task, m, s)][key]
                for s in STRATEGY_ORDER
                if (task, m, s) in lookup
            ]
            if vals:
                series.append((lab["model"].get(m, m), vals))
        if not series:
            continue
        cats = [lab["strategy_short"][s] for s in STRATEGY_ORDER]
        _grouped_bars(ax, cats, series, SERIES, lab["panels"][key])
        _style(ax, "%")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.tick_params(axis="y", labelsize=7.5)
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(12)
            lbl.set_ha("right")
    # A single shared legend below the panels: the API tier has no
    # log-probabilities and therefore appears only in the generation panels,
    # so an in-axes legend would either collide with the bars or mislead.
    _figure_legend(fig, models, lab)
    fig.tight_layout(h_pad=1.6, w_pad=1.4, rect=(0, 0.045, 1, 1))
    fig.savefig(FIGURES / f"fig_main{suffix}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"fig_main{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig_main" + suffix)


if __name__ == "__main__":
    raw = load_raw()
    matched = build_matched(raw)
    build_tables(raw, matched)
    build_analysis(raw)
    build_macros(raw, matched)
    for lang in ("en", "zh"):
        if lang == "zh":
            use_cjk_font()
        make_figures(raw, matched, lang=lang)
        make_combined_figure(raw, matched, lang=lang)
        if lang == "zh":
            plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = True
