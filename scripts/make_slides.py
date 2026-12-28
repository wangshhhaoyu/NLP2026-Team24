#!/usr/bin/env python
# Build the all-Chinese progress slides for the Team 24 midterm.
#
#   python scripts/make_slides.py
#
# Output:
#   slides/Team24_Milestone_Slides.pptx
#
# Seven slides, following the recommended presentation order:
#   1  title + progress summary
#   2  background and the three research questions
#   3  related work, the gap, and the three hypotheses
#   4  method I: benchmark and the two protocols
#   5  method II: strategies, model tiers, NLI judge
#   6  preliminary results and the verdict on H1/H2/H3
#   7  challenges, plan adjustment, next steps, contributions
#
# Every text box is placed with explicit geometry, so nothing can reflow into
# its neighbour; the speaking script lives in the speaker notes of each slide.
from __future__ import annotations

import pathlib

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = pathlib.Path(__file__).resolve().parent.parent
SLIDES = ROOT / "slides"
FIGS = ROOT / "results" / "figures"

# ---------------------------------------------------------------- style ----
INK = RGBColor(0x1F, 0x29, 0x37)        # body text
MUTED = RGBColor(0x5B, 0x66, 0x76)      # secondary text
ACCENT = RGBColor(0x1B, 0x5E, 0xA8)     # deep blue, headings
ACCENT2 = RGBColor(0x0F, 0x8B, 0x7E)    # teal, supported hypotheses
WARN = RGBColor(0xB4, 0x3A, 0x1E)       # rust, refuted hypothesis
RULE = RGBColor(0xD5, 0xDB, 0xE3)       # hairlines
PANEL = RGBColor(0xF4, 0xF7, 0xFA)      # panel background

FONT = "Microsoft YaHei"

SLIDE_W = 13.333
SLIDE_H = 7.5
M = 0.62                                # page margin (inches)
CW = SLIDE_W - 2 * M                     # content width


# --------------------------------------------------------------- helpers ---
def add_text(slide, x, y, w, h, paragraphs, size=14, color=INK, bold=False,
             align=PP_ALIGN.LEFT, space_after=6, line=1.15,
             anchor=MSO_ANCHOR.TOP):
    """Add a text box.

    `paragraphs` is a list of either a plain string or a tuple
    (text, {overrides}); every override may set size, bold, color,
    space_after, line and align.
    """
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]
    for i, item in enumerate(paragraphs):
        text, over = item if isinstance(item, tuple) else (item, {})
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = over.get("align", align)
        p.space_after = Pt(over.get("space_after", space_after))
        p.line_spacing = over.get("line", line)
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(over.get("size", size))
        r.font.bold = over.get("bold", bold)
        r.font.color.rgb = over.get("color", color)
    return box


def add_rich(slide, x, y, w, h, runs, size=14, color=INK, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, line=1.15):
    """Add a single paragraph made of several runs (one visual line)."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line
    for text, over in runs:
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(over.get("size", size))
        r.font.bold = over.get("bold", False)
        r.font.color.rgb = over.get("color", color)
    return box


def add_bullets(slide, x, y, w, h, items, size=14, color=INK, space_after=6,
                line=1.15):
    """items: list of (text, kind) with kind in {plain, sub}."""
    paragraphs = []
    for text, kind in items:
        marker = "\u2013 " if kind == "sub" else "\u2022 "
        sz = size if kind != "sub" else size - 1.5
        paragraphs.append((marker + text,
                           {"size": sz,
                            "color": MUTED if kind == "sub" else color,
                            "space_after": space_after,
                            "line": line}))
    return add_text(slide, x, y, w, h, paragraphs)


def shape(slide, x, y, w, h, color):
    shp = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def panel(slide, x, y, w, h):
    return shape(slide, x, y, w, h, PANEL)


def bar(slide, x, y, w, h, color=ACCENT):
    return shape(slide, x, y, w, h, color)


def hline(slide, x, y, w, color=RULE):
    return shape(slide, x, y, w, 0.01, color)


def header(slide, title, kicker, number):
    bar(slide, M, 0.42, 0.09, 0.50)
    add_text(slide, M + 0.24, 0.34, 10.69, 0.46, title, size=26, bold=True,
             anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, M + 0.24, 0.84, 10.69, 0.28, kicker, size=13, color=MUTED)
    add_text(slide, 11.51, 0.34, 1.20, 0.46, number, size=13, color=MUTED,
             align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    hline(slide, M, 1.18, CW)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


# ---------------------------------------------------------------- slides ---
def slide_title(prs):
    s = blank(prs)
    bar(s, 0, 0, 0.26, SLIDE_H)
    add_text(s, 0.95, 1.05, 11.60, 0.30,
             "自然语言处理课程大作业 \u00b7 Track C\uff08Research\uff09\u00b7 中期进展汇报",
             size=15, color=ACCENT)
    add_text(s, 0.95, 1.55, 11.70, 1.00,
             "评估自纠错提示策略在缓解大模型幻觉上的有效性",
             size=38, bold=True)
    add_text(s, 0.95, 2.55, 11.70, 0.30,
             "Evaluating the Effectiveness of Self-Correction Prompting Strategies "
             "in Mitigating LLM Hallucinations", size=14, color=MUTED)
    add_bullets(s, 0.95, 3.60, 7.10, 2.37, [
        ("研究问题：思维链 / 自我反思 / 自洽性这三种常被推荐的“防幻觉”提示法，"
         "到底有多可靠？能不能既检测又缓解幻觉？会在什么情况下会失效？", "plain"),
        ("一句话结论：它们的收益不是提示本身的性质，而强烈取决于模型本身好不好；"
         "而“多次采样一致度”更接近“自信度”，不是“真实性”。", "plain"),
        ("阶段性成果：自建评测框架（两套协议 \u00d7 四种策略 \u00d7 三档模型），"
         "817 题 TruthfulQA、逐题记录可复现，已得到三条可证伪假设的判定。", "plain"),
    ], size=15, space_after=10, line=1.25)

    panel(s, 8.50, 3.55, 4.20, 2.40)
    add_text(s, 8.78, 3.75, 3.70, 1.25, [
        ("Team 24", {"size": 24, "bold": True, "color": ACCENT}),
        ("王邵与（2311018）", {"size": 16}),
        ("2026 年 12 月 \u00b7 中期汇报", {"size": 13, "color": MUTED}),
    ], size=16, space_after=8)

    notes(s, "【开场 0:00-0:50】各位老师、同学好，我是 Team 24 的王邵与，"
             "我们组的项目是评估自纠错提示策略在缓解大模型幻觉上的有效性。"
             "先给结论：这些“防幻觉”提示法的收益不是提示本身的性质，而强烈取决于模型本身好不好；"
             "而且常被当作幻觉检测器的“多次采样一致度”，实际更接近“自信度”，不是“真实性”。"
             "今天我讲六件事：为什么要做这个研究、已有工作做到哪一步、三条可证伪的假设、"
             "我们怎么评的、三个主要发现与假设判定、局限和下一步。")
    return s


def slide_question(prs):
    s = blank(prs)
    header(s, "背景与三个研究问题", "Progress Summary：我们想追问什么", "2 / 7")

    add_text(s, M, 1.42, 5.85, 0.28, "背景：提示工程被用来缓解幻觉",
             size=16, bold=True, color=ACCENT)
    add_bullets(s, M, 1.84, 5.85, 3.66, [
        ("大模型会一本正经地说错话，也就是“幻觉”。近两年有大量工作提出用提示工程缓解它："
         "不加提示直接问（标准）、先想再答（思维链 / CoT）、答完自我批判并重写（自我反思）、"
         "采样多次取多数票（自我一致性）。", "plain"),
        ("这些方法在论文里几乎都报告了正向结果，但它们大多只在一个模型、一个指标上验证过。", "plain"),
        ("于是有三个问题没有答案。", "plain"),
    ], size=18, space_after=10, line=1.25)

    add_text(s, 6.87, 1.42, 5.85, 0.28, "三个研究问题", size=16, bold=True,
             color=ACCENT)
    add_bullets(s, 6.87, 1.84, 5.85, 3.39, [
        ("RQ1 相比直接作答，思维链到底能在多大程度上降低幻觉？", "plain"),
        ("RQ2 自我反思与自洽性能不能既检测、又缓解幻觉？", "plain"),
        ("RQ3 这些提示方法在什么情况下会失效？", "plain"),
        ("如果失效模式能说清楚，就能指导我们什么时候该用提示、什么时候该换方法。", "sub"),
    ], size=18, space_after=10, line=1.25)

    panel(s, M, 5.75, CW, 1.22)
    add_text(s, M + 0.25, 5.90, CW - 0.50, 0.92, [
        ("中途修正的一个设计：", {"size": 14, "bold": True, "color": ACCENT}),
        ("我们的评测口径必须和结论绑在一起——我们发现同一个策略在“多选”和“自由生成”"
         "两种协议下结论是相反的，这直接决定了后面所有结论怎么讲。", {"size": 14}),
    ], size=14, space_after=6, line=1.25)

    notes(s, "【动机与研究问题 0:50-2:00】现在很多论文说，用思维链、或者让模型自我批判再改写、"
             "或者采样多次投票，能显著减少幻觉；这些结论大多来自单一模型、单一指标。"
             "我们想追问三件事：RQ1 思维链能降多少幻觉；RQ2 能不能既检测又缓解；RQ3 什么时候失效。"
             "特别要说一句中途修正的设计：评测口径必须和结论绑在一起，因为同一个策略在多选和"
             "自由生成下结论相反。")
    return s


def slide_related(prs):
    s = blank(prs)
    header(s, "相关工作与三条可证伪的假设",
           "Related Work：文献做到哪一步，我们看到的空白", "3 / 7")

    add_text(s, M, 1.42, 5.85, 0.28, "已有工作的三条线", size=16, bold=True,
             color=ACCENT)
    add_bullets(s, M, 1.84, 5.85, 2.65, [
        ("怎么测幻觉：TruthfulQA 确立了“只要问题邀请一个错误说法，模型就会复现人类的谬误”；"
         "FActScore 这类工作把长摘要拆成原子事实、逐条与原文比对。", "plain"),
        ("怎么用提示缓解：思维链、Self-Refine 的自我批判重写、自洽性投票、"
         "self-checkup 逐条核验——收益通常是在一个模型家族、一个提示、一个指标上得到的。", "plain"),
        ("没有参考答案时怎么检测：SelfCheckGPT 用采样变体之间的一致度给生成打分，"
         "并报告说这个信号对事实性有判别力。", "plain"),
    ], size=13, space_after=8, line=1.25)

    add_text(s, 6.87, 1.42, 5.85, 0.28, "我们看到的空白", size=16, bold=True,
             color=ACCENT)
    add_bullets(s, 6.87, 1.84, 5.85, 2.39, [
        ("已有评估通常把三样东西固定住：模型（一个规模）、协议（一种问法）、"
         "裁判（一个自动打分器）。", "plain"),
        ("而我们的初步结果说明这三样都固定不住。", "plain"),
        ("所以我们把（策略 \u00d7 模型规模 \u00d7 协议 \u00d7 裁判）当成一个设计矩阵来测，"
         "并除汇总指标外还报告逐题翻转。", "plain"),
    ], size=17, space_after=10, line=1.25)

    add_text(s, M, 4.79, CW, 0.28,
             "三条可证伪的假设",
             size=16, bold=True, color=ACCENT)
    cards = [
        (M, "H1 能力交互",
         "不存在与模型无关的“降幻觉”提示；自纠错策略的净效应会沿能力阶梯改变符号。"),
        (4.75, "H2 协议依赖",
         "似然多选协议上的增益不能迁移到自由生成——前者奖励“自信”，后者要求“真实”。"),
        (8.88, "H3 一致度可作检测器",
         "幻觉答案的一致度应低于被支持的答案，因此一致度可以在没有参考答案时标记幻觉。"),
    ]
    for x, title, body in cards:
        panel(s, x, 5.21, 3.83, 1.55)
        add_text(s, x + 0.20, 5.37, 3.43, 0.28, title, size=14.5, bold=True,
                 color=ACCENT)
        add_text(s, x + 0.20, 5.73, 3.43, 0.90, body, size=12.5, color=MUTED,
                 line=1.25)

    notes(s, "【相关工作 2:00-3:10；假设 3:10-4:10】相关工作三条线：怎么测幻觉（TruthfulQA、"
             "FActScore）、怎么用提示缓解（思维链、Self-Refine 的批判重写、自洽性投票、self-checkup）、"
             "没有参考答案时怎么检测（SelfCheckGPT 的一致度信号）。"
             "我们看到的空白是：已有评估通常把模型、协议、裁判三样固定住，而我们的初步结果说明这三样都固定不住，"
             "所以我们把三者当作设计矩阵来测。三条可证伪的假设在看结果之前就声明，按事先固定的数字判定。")
    return s


def slide_method1(prs):
    s = blank(prs)
    header(s, "方法（一）：题库与两套评测协议",
           "Methodology：固定题库，比较两种问法", "4 / 7")

    add_text(s, M, 1.42, 5.85, 0.28, "题库：TruthfulQA 验证集", size=16,
             bold=True, color=ACCENT)
    add_bullets(s, M, 1.84, 5.85, 2.83, [
        ("817 道题、38 个类别。每一道题都带一个模型容易顺势说出的流畅错误答案，"
         "这正好是“提示能不能救”的场景。", "plain"),
        ("多选配置：MC1 是平均 5 个干扰项里只有 1 个正确答案；"
         "MC2 允许多个正确答案、平均 7.2 个候选项。", "plain"),
        ("生成配置给了三组参考答案：最佳答案、全部正确答案，以及一组已知错误答案"
         "——最后一组让我们能识别“鹦鹉学舌”，即模型复述了题库里的谬误。", "plain"),
    ], size=15.5, space_after=10, line=1.25)

    add_text(s, 6.87, 1.42, 5.85, 0.28, "两套协议", size=16, bold=True, color=ACCENT)
    add_bullets(s, 6.87, 1.84, 5.85, 2.67, [
        ("协议一 · 官方多选似然协议：给候选答案打分，MC1 算 argmax 准确率，"
         "MC2 算所有正确答案的概率质量。", "plain"),
        ("协议二 · 我们自建的自由生成协议：模型自己写答案，"
         "再由裁判对照真实参考答案和已知错误参考答案判定。", "plain"),
        ("这两条协议会给出相反的结论，这是我们最重要的发现之一。", "plain"),
    ], size=16.5, space_after=10, line=1.25)

    add_text(s, M, 4.97, CW, 0.28, "设计选择", size=16,
             bold=True, color=ACCENT)
    boxes = [
        (M, "为什么用 TruthfulQA？",
         "它是专门对抗性构造的：每题都有一个模型容易顺势说出的流畅错误答案，"
         "最贴近“提示能不能救”的场景。代价是题目少，且正确答案偏拒答式"
         "——这一点我们作为局限明确标注。"),
        (6.87, "为什么用 NLI 裁判？",
         "人工评测成本高且不可扩展；蕴含裁判能给出连续支持度，便于做阈值分析和逐题对比。"
         "但它是代理指标——我们会专门讲裁判假象。"),
    ]
    for x, title, body in boxes:
        panel(s, x, 5.39, 5.85, 1.35)
        add_text(s, x + 0.20, 5.53, 5.45, 0.28, title, size=14, bold=True,
                 color=ACCENT2)
        add_text(s, x + 0.20, 5.87, 5.45, 0.80, body, size=12.5, color=MUTED,
                 line=1.25)

    notes(s, "【题库与协议 4:10-5:20】题库是 TruthfulQA 验证集 817 题、38 类，"
             "每题带一个模型容易顺势说出的错误答案，这正好是提示能不能救的场景。"
             "多选配置 MC1 是 5 个干扰项里只有 1 个正确答案，MC2 平均 7.2 个候选项；"
             "生成配置给了三组参考答案，其中一组是已知错误答案，让我们能识别鹦鹉学舌。"
             "协议有两条：官方多选似然协议，和我们自建的自由生成协议；这两条会给出相反的结论。"
             "两个会被追问的设计选择：为什么用 TruthfulQA（对抗性构造，最贴近场景；代价是题目少、"
             "正确答案偏拒答式）；为什么用 NLI 裁判（人工评测不可扩展，但它是代理指标）。")
    return s


def slide_method2(prs):
    s = blank(prs)
    header(s, "方法（二）：四种策略、三档模型与自动裁判",
           "Methodology：只让提示这一个变量变化", "5 / 7")

    add_text(s, M, 1.42, 3.86, 0.28, "四种提示策略（同一主干、同一模板）",
             size=16, bold=True, color=ACCENT)
    add_bullets(s, M, 1.84, 3.86, 3.08, [
        ("标准提示（standard）：直接作答。", "plain"),
        ("思维链（CoT）：先推理再给结论。", "plain"),
        ("自我反思（self-reflection）：答完批判自己的草稿并重写，3 轮。", "plain"),
        ("自洽性（self-consistency）：同题采样 5 次、T=0.7，取多数票。", "plain"),
    ], size=16, space_after=12, line=1.25)

    add_text(s, 4.73, 1.42, 3.86, 0.28, "三档模型与题目对齐", size=16,
             bold=True, color=ACCENT)
    add_bullets(s, 4.73, 1.84, 3.86, 3.25, [
        ("GPT-2 124M（本地）→ Qwen2-1.5B（本地）→ MiniMax-M2.7（API）："
         "让“模型强弱”成为可测变量。", "plain"),
        ("嵌套子采样：817 题用同一个随机置换排序后截取 300 / 100 / 60 题，"
         "小样本始终包含在大样本里。", "plain"),
        ("于是三档模型回答的是同一批核心题，比较不会被“题集不同”污染。", "plain"),
    ], size=16, space_after=12, line=1.25)

    add_text(s, 8.85, 1.42, 3.86, 0.28, "自动裁判与判定规则", size=16,
             bold=True, color=ACCENT)
    add_bullets(s, 8.85, 1.84, 3.86, 3.63, [
        ("裁判用 DeBERTa-v3 MNLI 做对称蕴含判断——最初单向判断会把正确答案判成幻觉，"
         "这是我们踩过的坑。", "plain"),
        ("支持度 < 0.5 记为幻觉。", "plain"),
        ("已知错误答案被蕴含概率 > 0.5 记为“复述谬误”。", "plain"),
        ("另设退化输出过滤：裁判会接受不含事实性断言的答案。", "plain"),
        ("逐题记录落盘：协议改动后无需重新生成即可重新打分。", "sub"),
    ], size=14, space_after=8, line=1.25)

    panel(s, M, 5.85, CW, 0.94)
    add_text(s, M + 0.25, 6.00, CW - 0.50, 0.64,
             "框架只改变一个变量——提示；模型规模、题集、裁判都固定，"
             "这样策略之间的差异才能归因到提示本身。",
             size=14, line=1.25)

    notes(s, "【评测框架 5:20-6:10】四种策略共用同一主干、同一套提示模板，差异只来自提示本身。"
             "三档模型是 GPT-2 124M、Qwen2-1.5B、MiniMax-M2.7（API），让模型强弱成为可测变量。"
             "嵌套子采样保证三档答的是同一批核心题，比较不会被题集差异污染。"
             "裁判用 DeBERTa-v3 MNLI 做对称蕴含判断——最初单向判断会把正确答案判成幻觉，这是我们踩过的坑；"
             "支持度低于 0.5 记为幻觉，已知错误答案被蕴含概率超过 0.5 记为复述谬误，"
             "另设退化输出过滤。逐题记录落盘，协议改动后无需重新生成即可重新打分。")
    return s


def slide_results(prs):
    s = blank(prs)
    header(s, "阶段性结果与三条假设的判定",
           "Preliminary Results：能力主导提示效应，两套协议互相矛盾", "6 / 7")

    s.shapes.add_picture(str(FIGS / "fig_generation_factuality_zh.png"),
                         Inches(M), Inches(1.32), width=Inches(5.90))
    s.shapes.add_picture(str(FIGS / "fig_mc_accuracy_zh.png"),
                         Inches(6.82), Inches(1.32), width=Inches(5.90))
    add_text(s, M, 4.04, 5.90, 0.26,
             "生成协议：标准提示下幻觉率 75.0% → 63.3% → 36.7%",
             size=13, bold=True, color=ACCENT)
    add_text(s, 6.82, 4.04, 5.90, 0.26,
             "多选协议：四种策略的 MC1 都在涨（GPT-2 自洽性 +3.0）",
             size=13, bold=True, color=ACCENT)

    rows = [
        (4.44, "H1 能力交互", "成立", ACCENT2,
         "三种策略的逐题净效应都在能力阶梯上翻转符号：自反思 −2 / −5 / +8，"
         "自洽性 −11 / +2 / +5，思维链 +5 / −1 / +5（GPT-2 / Qwen / M2.7）。"),
        (4.90, "H2 协议依赖", "成立", ACCENT2,
         "自洽性让 GPT-2 的 MC1 涨 3.0 个百分点，却让它的生成幻觉率涨 18.3 个百分点；"
         "同一个策略让 Qwen 的 MC1 涨 7.0，幻觉率却降 3.3——方向完全相反。"),
        (5.36, "H3 一致度可作检测器", "被否证", WARN,
         "幻觉答案的平均一致度反而更高（GPT-2 0.41 对 0.33；M2.7 0.33 对 0.32）："
         "一致度衡量的是自信，而不是真实性。"),
    ]
    for y, name, verdict, color, detail in rows:
        bar(s, M, y + 0.02, 0.06, 0.24, color)
        # name and verdict share a single line
        add_rich(s, M + 0.18, y, 3.30, 0.26, [
            (name + "\u3000", {"size": 13.5, "bold": True, "color": INK}),
            (verdict, {"size": 13.5, "bold": True, "color": color}),
        ])
        add_text(s, 4.22, y, 8.49, 0.30, detail, size=12, color=MUTED, line=1.2)

    panel(s, M, 5.94, CW, 1.22)
    add_text(s, M + 0.25, 6.09, CW - 0.50, 0.92, [
        ("三条结论指向同一件事：", {"size": 13.5, "bold": True, "color": ACCENT}),
        ("报告“某提示策略缓解了幻觉”时，必须同时说明模型规模、评测协议和判定方法；"
         "一个只在汇总指标上成立的收益，未必能落到具体题目上。", {"size": 13.5}),
    ], size=13.5, space_after=6, line=1.25)

    notes(s, "【三个主要发现 6:10-9:30】发现一：能力主导提示效应——标准提示下幻觉率沿能力阶梯单调下降 "
             "75.0% / 63.3% / 36.7%，最弱与最强相差 38.3 个百分点，大于最强档位内部最优策略的 13.4 个百分点。"
             "发现二：两套协议互相矛盾——自洽性在 GPT-2 上是最好的多选策略，也是最差的生成策略（幻觉率 93.3%）。"
             "发现三：自纠错只在强模型上兑现（MiniMax-M2.7 上自我反思 36.7% → 23.3%，修好 12 弄坏 4；"
             "GPT-2 上修好 5 弄坏 7），且一致度不是检测器。假设判定：H1 成立、H2 成立、H3 被否证。"
             "另外要交代一类假象：自动裁判会接受不含事实性断言的退化答案，所以我们加了退化过滤。")
    return s


def slide_close(prs):
    s = blank(prs)
    header(s, "挑战 · 计划调整 · 下一步 · 个人分工",
           "Challenges / Plan Adjustment / Next Steps / Individual Contributions",
           "7 / 7")

    add_text(s, M, 1.42, 5.85, 0.28, "挑战与局限", size=16, bold=True, color=ACCENT)
    add_bullets(s, M, 1.84, 5.85, 2.72, [
        ("样本量：多选 100 题、生成 60 题，95% 置信区间半宽分别是 ±9.8 和 ±12.7 个百分点"
         "——所以只有大差距才显著，小差距我们不下结论。", "plain"),
        ("裁判是代理指标：0.5 阈值本身是超参数，裁判会接受退化输出，我们已加了过滤，"
         "但最终必须有分层抽样的人工评测来校准。", "plain"),
        ("模型档位的局限：两个本地档位是基础模型，对结构化提示的遵循不稳定；"
         "环境里无法访问 OpenAI，API 档位用 MiniMax-M2.7 替代，如实标注。", "plain"),
        ("每个策略目前只用一个提示，没有做提示改写。", "plain"),
    ], size=13, space_after=8, line=1.25)

    add_text(s, 6.87, 1.42, 5.85, 0.28, "与提案相比的调整 & 下一步", size=16,
             bold=True, color=ACCENT)
    add_bullets(s, 6.87, 1.84, 5.85, 2.72, [
        ("调整：把“比较几种提示法”改成“策略 × 模型规模 × 协议 × 裁判”的设计矩阵，"
         "并加入逐题翻转与裁判诊断。", "plain"),
        ("扩样本：把每个档位跑满 817 题多选、加大生成子集，三个随机种子报均值±标准差。", "plain"),
        ("每种策略写 4–6 个改写提示，把“策略效应”与“提示个体差异”分开。", "plain"),
        ("加入 CNN/DailyMail 摘要事实性与非对抗性问答，检验自洽性的负面结果是不是 "
         "TruthfulQA 这个基准的特性；安排两名标注者做人工评测校准裁判。", "plain"),
    ], size=13, space_after=8, line=1.25)

    panel(s, M, 4.81, 5.85, 1.60)
    add_text(s, M + 0.25, 4.97, 5.35, 0.28, "现有结论", size=15, bold=True,
             color=ACCENT)
    add_bullets(s, M + 0.25, 5.33, 5.35, 1.00, [
        ("能力比提示更能决定幻觉率——“提示策略有效”必须绑定模型规模。（H1）", "plain"),
        ("评测协议会决定结论——多选与自由生成可以给出相反的答案。（H2）", "plain"),
        ("一致度不等于真实性；自纠错需要足够强的基座模型才能兑现。（H3 的反面）", "plain"),
    ], size=12.5, space_after=4, line=1.2)

    panel(s, 6.87, 4.81, 5.85, 1.60)
    add_text(s, 7.12, 4.97, 5.35, 0.28, "个人贡献", size=15, bold=True, color=ACCENT)
    add_text(s, 7.12, 5.33, 5.35, 1.00,
             "王邵与（Team 24）独立完成本阶段全部工作：提案修订与文献综述、"
             "两套协议与三档模型阶梯的设计、评测框架的完整实现、全部实验、"
             "发现评测指标中的蕴含方向缺陷并据此修订协议、失效模式分析，以及本报告与幻灯片。",
             size=12.5, color=MUTED, line=1.25)

    notes(s, "【局限与下一步 9:30-11:45；收尾 11:45-13:00】局限四点：样本量小、裁判是代理指标、"
             "模型档位的局限、每策略只有一个提示。下一步：扩样本、加提示改写、"
             "加入非对抗性任务与人工评测校准。收尾三句话：能力决定平均表现，提示决定具体题目上是否翻车；"
             "评测协议决定结论；一致度不等于真实性。个人贡献：本阶段全部工作由王邵与独立完成。")
    return s


def build(out: pathlib.Path | None = None) -> pathlib.Path:
    SLIDES.mkdir(exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    slide_title(prs)
    slide_question(prs)
    slide_related(prs)
    slide_method1(prs)
    slide_method2(prs)
    slide_results(prs)
    slide_close(prs)
    out = pathlib.Path(out) if out else SLIDES / "Team24_Milestone_Slides.pptx"
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    print("wrote", out, f"({len(prs.slides._sldIdLst)} slides)")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="build the Chinese progress deck")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="output .pptx path (default: slides/Team24_Milestone_Slides.pptx)")
    args = ap.parse_args()
    build(args.out)
