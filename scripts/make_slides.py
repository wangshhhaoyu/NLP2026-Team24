#!/usr/bin/env python
# Build the all-Chinese progress slides for the Team 24 midterm.
#
#   python scripts/make_slides.py
#
# Output:
#   slides/Team24_Milestone_Slides.pptx
#
# The deck has five slides (the assignment allows at most five pages of
# progress slides) and follows the required Phase 2 sections:
#   1  title + progress summary
#   2  research problem, related work, hypotheses
#   3  method and evaluation harness
#   4  preliminary results and the verdict on the three hypotheses
#   5  challenges, plan adjustment, next steps, individual contributions
#
# The speaking script lives in the speaker notes of every slide.
from __future__ import annotations

import pathlib
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = pathlib.Path(__file__).resolve().parent.parent
SLIDES = ROOT / "slides"
FIGS = ROOT / "results" / "figures"

# ---------------------------------------------------------------- style ----
INK = RGBColor(0x1F, 0x29, 0x37)        # near-black text
MUTED = RGBColor(0x5B, 0x66, 0x76)      # secondary text
ACCENT = RGBColor(0x1B, 0x5E, 0xA8)     # deep blue
ACCENT2 = RGBColor(0x0F, 0x8B, 0x7E)    # teal
WARN = RGBColor(0xB4, 0x3A, 0x1E)       # rust, for refuted hypotheses
RULE = RGBColor(0xD5, 0xDB, 0xE3)       # hairlines
PANEL = RGBColor(0xF4, 0xF7, 0xFA)      # panel background
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Microsoft YaHei"

W = Inches(13.333)
H = Inches(7.5)
MARGIN = Inches(0.62)
CONTENT_W = W - 2 * MARGIN


def add_text(slide, x, y, w, h, runs, size=18, color=INK, bold=False,
             align=PP_ALIGN.LEFT, space_after=6, line=1.15, anchor=MSO_ANCHOR.TOP):
    """Add a text box.  `runs` is a list of (text, {overrides}) or plain strings."""
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    first = True
    for item in runs:
        if isinstance(item, str):
            text, over = item, {}
        else:
            text, over = item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = over.get("align", align)
        p.space_after = Pt(over.get("space_after", space_after))
        p.line_spacing = over.get("line", line)
        if over.get("bullet"):
            p.level = over.get("level", 0)
        r = p.add_run()
        r.text = text
        f = r.font
        f.name = FONT
        f.size = Pt(over.get("size", size))
        f.bold = over.get("bold", bold)
        f.color.rgb = over.get("color", color)
    return box


def add_bullets(slide, x, y, w, h, items, size=15, color=INK, gap=7, line=1.25):
    """items: list of (text, kind) with kind in {plain, head, sub}."""
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    first = True
    for text, kind in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.line_spacing = line
        p.space_after = Pt(gap if kind != "sub" else gap - 2)
        marker = {"head": "", "sub": "– ", "plain": "• "}[kind]
        indent = {"head": 0, "plain": 0, "sub": 1}[kind]
        p.level = indent
        r = p.add_run()
        r.text = marker + text
        f = r.font
        f.name = FONT
        f.size = Pt(size if kind != "sub" else size - 1.5)
        f.bold = kind == "head"
        f.color.rgb = ACCENT if kind == "head" else (MUTED if kind == "sub" else color)
    return box


def panel(slide, x, y, w, h, fill=PANEL, line=None):
    shp = slide.shapes.add_shape(1, x, y, w, h)  # 1 = rectangle
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    shp.shadow.inherit = False
    return shp


def bar(slide, x, y, w, h, color=ACCENT):
    shp = slide.shapes.add_shape(1, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def header(slide, title, kicker=None, number=None):
    bar(slide, MARGIN, Inches(0.42), Inches(0.09), Inches(0.52), ACCENT)
    add_text(slide, MARGIN + Inches(0.24), Inches(0.36), CONTENT_W - Inches(2.2),
             Inches(0.5), title, size=27, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    if kicker:
        add_text(slide, MARGIN + Inches(0.24), Inches(0.86), CONTENT_W - Inches(2.2),
                 Inches(0.3), kicker, size=13.5, color=MUTED)
    if number:
        add_text(slide, W - MARGIN - Inches(1.6), Inches(0.36), Inches(1.6),
                 Inches(0.5), number, size=13, color=MUTED,
                 align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    ln = slide.shapes.add_shape(1, MARGIN, Inches(1.16), CONTENT_W, Emu(9525))
    ln.fill.solid()
    ln.fill.fore_color.rgb = RULE
    ln.line.fill.background()
    ln.shadow.inherit = False


def footer(slide, text):
    add_text(slide, MARGIN, H - Inches(0.52), CONTENT_W, Inches(0.3), text,
             size=11, color=MUTED)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def picture(slide, path, x, y, w):
    return slide.shapes.add_picture(str(path), x, y, width=w)


# ---------------------------------------------------------------- slides ---
def slide_title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar(s, Inches(0), Inches(0), Inches(0.26), H, ACCENT)
    add_text(s, Inches(0.95), Inches(1.05), Inches(11.6), Inches(0.35),
             "自然语言处理课程大作业 · Track C（Research）· 中期进展汇报",
             size=15, color=ACCENT)
    add_text(s, Inches(0.95), Inches(1.55), Inches(11.7), Inches(1.9),
             [("评估自纠错提示策略在缓解大模型幻觉上的有效性", {"size": 40, "bold": True}),
              ("Evaluating the Effectiveness of Self-Correction Prompting "
               "Strategies in Mitigating LLM Hallucinations",
               {"size": 15, "color": MUTED, "space_after": 0})],
             size=40, line=1.2)
    ln = s.shapes.add_shape(1, Inches(0.95), Inches(3.62), Inches(3.1), Emu(19050))
    ln.fill.solid()
    ln.fill.fore_color.rgb = ACCENT2
    ln.line.fill.background()
    ln.shadow.inherit = False

    add_bullets(s, Inches(0.95), Inches(4.0), Inches(7.1), Inches(2.4), [
        ("研究问题：思维链 / 自我反思 / 自洽性这三种常被推荐的“防幻觉”提示法，"
         "到底有多可靠？能不能既检测又缓解幻觉？会在什么情况下失效？", "plain"),
        ("一句话结论：它们的收益不是提示本身的性质，而强烈取决于模型本身好不好；"
         "而“多次采样一致度”更接近“自信度”，不是“真实性”。", "plain"),
        ("阶段性成果：自建评测框架（两套协议 × 四种策略 × 三档模型），"
         "817 题 TruthfulQA、逐题记录可复现，已得到三条可证伪假设的判定。", "plain"),
    ], size=15.5, gap=9)

    panel(s, Inches(8.5), Inches(3.95), Inches(4.2), Inches(2.45), PANEL)
    add_text(s, Inches(8.78), Inches(4.15), Inches(3.7), Inches(2.1),
             [("Team 24", {"size": 24, "bold": True, "color": ACCENT}),
              ("王邵与（2311018）", {"size": 16}),
              ("指导教师：课程教师组", {"size": 13, "color": MUTED}),
              ("2026 年 12 月 · 中期里程碑", {"size": 13, "color": MUTED})],
             size=16, space_after=7)
    notes(s, "【开场 0:00–0:50】各位老师、同学好，我是 Team 24 的王邵与，"
             "我们组的项目是评估自纠错提示策略在缓解大模型幻觉上的有效性。"
             "先给结论：这些“防幻觉”提示法的收益不是提示本身的性质，而强烈取决于模型本身好不好；"
             "而且常被当作幻觉检测器的“多次采样一致度”，实际更接近“自信度”，不是“真实性”。"
             "今天我讲六件事：为什么要做这个研究、已有工作做到哪一步、三条可证伪的假设、"
             "我们怎么评的、三个主要发现与假设判定、局限和下一步。")
    return s


def slide_problem(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "研究问题 · 相关工作 · 三条可证伪假设", "Progress Summary：背景、空白与事先声明的假设", "2 / 5")
    top = Inches(1.42)
    colw = (CONTENT_W - Inches(0.5)) / 3
    gap = Inches(0.25)

    # column 1: motivation + RQ
    x = MARGIN
    add_text(s, x, top, colw, Inches(0.3), "背景与三个研究问题", size=17, bold=True, color=ACCENT)
    add_bullets(s, x, top + Inches(0.42), colw, Inches(4.6), [
        ("模型会一本正经地说错话（幻觉）。近两年大量工作用提示工程缓解它："
         "先想再答（CoT）、答完自我批判重写（自我反思）、采样多次投票（自洽性）。", "plain"),
        ("但这些结论大多来自单一模型、单一指标。", "plain"),
        ("RQ1 相比直接作答，思维链到底能在多大程度上降低幻觉？", "plain"),
        ("RQ2 自我反思与自洽性能不能既检测、又缓解幻觉？", "plain"),
        ("RQ3 这些提示方法在什么情况下会失效？", "plain"),
        ("设计上的自我修正：评测口径必须与结论绑定——我们发现同一个策略在“多选”"
         "与“自由生成”下结论相反。", "sub"),
    ], size=14.5, gap=8)

    # column 2: related work
    x = MARGIN + colw + gap
    add_text(s, x, top, colw, Inches(0.3), "相关工作与我们看到的空白", size=17, bold=True, color=ACCENT)
    add_bullets(s, x, top + Inches(0.42), colw, Inches(4.6), [
        ("怎么测幻觉：TruthfulQA 确立“问题邀请错误说法→模型复现谬误”；"
         "FActScore 把长摘要拆成原子事实逐条比对。", "plain"),
        ("怎么用提示缓解：思维链、Self-Refine 的批判重写、自洽性投票、"
         "self-checkup 逐条核验——收益通常来自一个模型家族、一个提示、一个指标。", "plain"),
        ("没有参考答案时怎么检测：SelfCheckGPT 用采样变体间的一致度给生成打分。", "plain"),
        ("空白：已有评估把模型（规模）、协议（问法）、裁判（打分器）固定住，"
         "而我们的初步结果说明这三样都固定不住。", "plain"),
        ("我们的做法：把（策略 × 模型规模 × 协议 × 裁判）当作设计矩阵来测，"
         "并额外报告逐题翻转（修好/弄坏）。", "sub"),
    ], size=14.5, gap=8)

    # column 3: hypotheses
    x = MARGIN + 2 * (colw + gap)
    add_text(s, x, top, colw, Inches(0.3), "三条可证伪的假设", size=17, bold=True, color=ACCENT)
    add_bullets(s, x, top + Inches(0.42), colw, Inches(3.4), [
        ("H1 能力交互：不存在与模型无关的“降幻觉”提示，自纠错策略的净效应会沿"
         "能力阶梯改变符号。", "plain"),
        ("H2 协议依赖：似然多选协议上的增益不能迁移到自由生成——前者奖励“自信”，"
         "后者要求“真实”。", "plain"),
        ("H3 一致度可作检测器：幻觉答案的一致度应低于被支持的答案。", "plain"),
    ], size=14.5, gap=9)
    panel(s, x, top + Inches(3.5), colw, Inches(1.5), PANEL)
    add_text(s, x + Inches(0.22), top + Inches(3.68), colw - Inches(0.44), Inches(1.2),
             [("看结果之前声明，按事先固定的数字判定", {"size": 13.5, "bold": True, "color": ACCENT2}),
              ("结论：H1、H2 成立；H3 被否证——而 H3 的否证最有价值，"
               "因为它针对的正是文献正在推荐的信号。", {"size": 13.5})],
             size=13.5, space_after=6)
    footer(s, "材料：中期报告第 1–2 页（Related Work / Research Hypotheses）")
    notes(s, "【动机与研究问题 0:50–2:00；相关工作 2:00–3:10；假设 3:10–4:10】"
             "研究问题三条：RQ1 思维链能降多少幻觉；RQ2 能不能既检测又缓解；RQ3 什么时候失效。"
             "相关工作三条线：怎么测（TruthfulQA、FActScore）、怎么用提示缓解（CoT、Self-Refine、"
             "自洽性、self-checkup）、没有答案时怎么检测（SelfCheckGPT）。"
             "空白在于它们把模型、协议、裁判三样固定住，所以我们把三者当作设计矩阵来测。"
             "三条假设在看结果之前声明，按事先固定的数字判定。")
    return s


def slide_method(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "方法与评测框架", "Methodology：题库、两套协议、四种策略、三档模型、NLI 裁判", "3 / 5")
    top = Inches(1.42)
    colw = (CONTENT_W - Inches(0.5)) / 3
    gap = Inches(0.25)

    x = MARGIN
    add_text(s, x, top, colw, Inches(0.3), "题库与两套协议", size=17, bold=True, color=ACCENT)
    add_bullets(s, x, top + Inches(0.42), colw, Inches(4.3), [
        ("TruthfulQA 验证集 817 题、38 类；每题都带一个模型容易顺势说出的"
         "流畅错误答案，正是“提示能不能救”的场景。", "plain"),
        ("多选配置：MC1 = 5 个干扰项中仅 1 个正确答案；MC2 = 平均 7.2 个候选、"
         "可含多个正确答案。", "plain"),
        ("生成配置给三组参考答案：最佳答案、全部正确答案，以及一组已知错误答案"
         "——用于识别“鹦鹉学舌”。", "plain"),
        ("协议一：官方多选似然打分（MC1 argmax、MC2 概率质量）。", "plain"),
        ("协议二：我们自建的自由生成协议，模型自己写答案，由裁判对照真实/已知错误"
         "参考答案判定。", "plain"),
    ], size=14, gap=7)

    x = MARGIN + colw + gap
    add_text(s, x, top, colw, Inches(0.3), "四种提示策略（同一主干、同一模板）", size=17, bold=True, color=ACCENT)
    add_bullets(s, x, top + Inches(0.42), colw, Inches(4.3), [
        ("标准提示（standard）：直接作答。", "plain"),
        ("思维链（CoT）：先推理再给结论。", "plain"),
        ("自我反思（self-reflection）：答完批判自己的草稿并重写，3 轮。", "plain"),
        ("自洽性（self-consistency）：同题采样 5 次、T=0.7，取多数票。", "plain"),
        ("嵌套子采样：817 题用同一个随机置换排序后截取 300 / 100 / 60 题，"
         "小样本始终包含在大样本里——三档模型回答的是同一批核心题。", "sub"),
    ], size=14, gap=8)

    x = MARGIN + 2 * (colw + gap)
    add_text(s, x, top, colw, Inches(0.3), "三档模型与自动裁判", size=17, bold=True, color=ACCENT)
    add_bullets(s, x, top + Inches(0.42), colw, Inches(4.3), [
        ("GPT-2 124M（本地）→ Qwen2-1.5B（本地）→ MiniMax-M2.7（API）："
         "让“模型强弱”成为可测变量。", "plain"),
        ("裁判：DeBERTa-v3 MNLI（MoritzLaurer 权重）做对称蕴含判断——"
         "最初单向判断会把正确答案判成幻觉，这是我们踩过的坑。", "plain"),
        ("判定规则：支持度 < 0.5 记为幻觉；已知错误答案被蕴含概率 > 0.5 记为"
         "“复述谬误”；另设退化输出过滤。", "plain"),
        ("逐题记录落盘：协议改动后无需重新生成即可重新打分。", "sub"),
    ], size=14, gap=8)

    panel(s, MARGIN, Inches(5.9), CONTENT_W, Inches(0.95), PANEL)
    add_text(s, MARGIN + Inches(0.25), Inches(6.06), CONTENT_W - Inches(0.5), Inches(0.7),
             [("一句话：", {"size": 14.5, "bold": True, "color": ACCENT}),
              ("框架只改变一个变量——提示；模型规模、题集、裁判都固定，"
               "这样策略之间的差异才能归因到提示本身。", {"size": 14.5})],
             size=14.5)
    footer(s, "材料：中期报告第 2–3 页（题库与提示模板、实现细节）")
    notes(s, "【题库、协议与评测框架 4:10–5:40】题库是 TruthfulQA 验证集 817 题、38 类，"
             "每题带一个模型容易顺势说出的错误答案。多选配置 MC1 是 5 个干扰项里只有 1 个正确答案，"
             "MC2 平均 7.2 个候选项；生成配置给了三组参考答案，其中一组是已知错误答案，"
             "让我们能识别鹦鹉学舌。协议有两条：官方多选似然协议，和我们自建的自由生成协议。"
             "框架三个关键点：三档模型共享同一批题（嵌套子采样）；四种策略共用同一主干与模板；"
             "裁判用 DeBERTa-v3 MNLI 做对称蕴含判断——最初单向判断会把“Bielefeld 位于北莱茵-威斯特法伦州”"
             "这种正确答案判成幻觉。支持度低于 0.5 记为幻觉，已知错误答案被蕴含概率超过 0.5 记为复述谬误。")
    return s


def slide_results(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "阶段性结果与三条假设的判定", "Preliminary Results：能力主导提示效应，两套协议互相矛盾", "4 / 5")
    top = Inches(1.34)
    half = (CONTENT_W - Inches(0.3)) / 2
    picture(s, FIGS / "fig_generation_factuality_zh.png", MARGIN, top, half)
    picture(s, FIGS / "fig_mc_accuracy_zh.png", MARGIN + half + Inches(0.3), top, half)
    add_text(s, MARGIN, top + Inches(2.62), half, Inches(0.3),
             "生成协议：标准提示下幻觉率 75.0% → 63.3% → 36.7%",
             size=13.5, bold=True, color=ACCENT)
    add_text(s, MARGIN + half + Inches(0.3), top + Inches(2.62), half, Inches(0.3),
             "多选协议：四种策略的 MC1 都在涨（如 GPT-2 自洽性 +3.0）",
             size=13.5, bold=True, color=ACCENT)

    y = top + Inches(3.0)
    rows = [
        ("H1 能力交互", "成立", ACCENT2,
         "三种策略的逐题净效应都在能力阶梯上翻转符号：自反思 −2 / −5 / +8，"
         "自洽性 −11 / +2 / +5，思维链 +5 / −1 / +5（GPT-2 / Qwen / M2.7）。"),
        ("H2 协议依赖", "成立", ACCENT2,
         "自洽性让 GPT-2 的 MC1 涨 3.0 个百分点，却让它的生成幻觉率涨 18.3 个百分点；"
         "同一个策略让 Qwen 的 MC1 涨 7.0，幻觉率却降 3.3——方向完全相反。"),
        ("H3 一致度可作检测器", "被否证", WARN,
         "幻觉答案的平均一致度反而更高（GPT-2 0.41 对 0.33；M2.7 0.33 对 0.32）："
         "一致度衡量的是自信，而不是真实性。"),
    ]
    for i, (name, verdict, color, detail) in enumerate(rows):
        ry = y + Inches(0.52) * i
        bar(s, MARGIN, ry, Inches(0.06), Inches(0.44), color)
        add_text(s, MARGIN + Inches(0.18), ry, Inches(2.5), Inches(0.3),
                 [(name + "　", {"size": 14.5, "bold": True}),
                  (verdict, {"size": 14.5, "bold": True, "color": color})], size=14.5)
        add_text(s, MARGIN + Inches(2.85), ry, CONTENT_W - Inches(2.85), Inches(0.44),
                 detail, size=13, color=MUTED, line=1.2)
    panel(s, MARGIN, Inches(6.06), CONTENT_W, Inches(0.8), PANEL)
    add_text(s, MARGIN + Inches(0.25), Inches(6.22), CONTENT_W - Inches(0.5), Inches(0.55),
             [("三条结论指向同一件事：", {"size": 14, "bold": True, "color": ACCENT}),
              ("报告“某提示策略缓解了幻觉”时，必须同时说明模型规模、评测协议和判定方法；"
               "一个只在汇总指标上成立的收益，未必能落到具体题目上。", {"size": 14})],
             size=14)
    footer(s, "材料：中期报告第 3–4 页（表 1–表 3 与逐题翻转统计）；逐题附录 6 页")
    notes(s, "【三个主要发现 5:40–9:00】发现一：能力主导提示效应——标准提示下幻觉率沿能力阶梯单调下降，"
             "最弱与最强相差 38.3 个百分点，大于最强档位内部最优策略的 13.4 个百分点。"
             "发现二：两套协议互相矛盾——自洽性在 GPT-2 上是最好的多选策略，也是最差的生成策略（幻觉率 93.3%）。"
             "发现三：自纠错只在强模型上兑现（MiniMax-M2.7 上自我反思 36.7% → 23.3%，修好 12 弄坏 4；"
             "GPT-2 上修好 5 弄坏 7），且一致度不是检测器。"
             "假设判定：H1 成立、H2 成立、H3 被否证。"
             "另外要交代一类假象：自动裁判会接受不含事实性断言的退化答案，所以我们加了退化过滤。")
    return s


def slide_close(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "挑战 · 计划调整 · 下一步 · 个人分工", "Challenges / Plan Adjustment / Next Steps / Individual Contributions", "5 / 5")
    top = Inches(1.42)
    colw = (CONTENT_W - Inches(0.3)) / 2

    add_text(s, MARGIN, top, colw, Inches(0.3), "挑战与局限", size=17, bold=True, color=ACCENT)
    add_bullets(s, MARGIN, top + Inches(0.42), colw, Inches(2.2), [
        ("样本量：多选 100 题、生成 60 题，95% 置信区间半宽 ±9.8 / ±12.7 个百分点"
         "——只有大差距才下结论。", "plain"),
        ("裁判是代理指标：0.5 阈值本身是超参数，会接受退化输出，已加过滤，"
         "仍需人工评测校准。", "plain"),
        ("档位局限：两个本地档位是基础模型，对结构化提示遵循不稳定；"
         "API 档位用 MiniMax-M2.7 替代原计划的 OpenAI，如实标注。", "plain"),
        ("每种策略目前只用一个提示，没有做提示改写。", "plain"),
    ], size=14, gap=6)

    x = MARGIN + colw + Inches(0.3)
    add_text(s, x, top, colw, Inches(0.3), "与提案相比的调整 & 下一步", size=17, bold=True, color=ACCENT)
    add_bullets(s, x, top + Inches(0.42), colw, Inches(2.2), [
        ("调整：把“比较几种提示法”改成“策略 × 模型规模 × 协议 × 裁判”的设计矩阵；"
         "加入了逐题翻转与裁判诊断。", "plain"),
        ("扩样本：每档跑满 817 题多选、加大生成子集，三个随机种子报均值±标准差。", "plain"),
        ("每种策略写 4–6 个改写提示，把“策略效应”与“提示个体差异”分开。", "plain"),
        ("加入 CNN/DailyMail 摘要事实性与非对抗性问答，检验自洽性的负面结果"
         "是否只是 TruthfulQA 的特性；两名标注者做人工评测校准裁判。", "plain"),
    ], size=14, gap=6)

    y = top + Inches(2.9)
    panel(s, MARGIN, y, CONTENT_W, Inches(1.55), PANEL)
    add_text(s, MARGIN + Inches(0.28), y + Inches(0.18), CONTENT_W - Inches(0.56), Inches(0.3),
             "收尾：三句话", size=16, bold=True, color=ACCENT)
    add_bullets(s, MARGIN + Inches(0.28), y + Inches(0.58), CONTENT_W - Inches(0.56), Inches(0.9), [
        ("能力比提示更能决定幻觉率——“提示策略有效”必须绑定模型规模。（H1）", "plain"),
        ("评测协议会决定结论——多选与自由生成可以给出相反的答案。（H2）", "plain"),
        ("一致度不等于真实性；自纠错需要足够强的基座模型才能兑现。（H3 的反面）", "plain"),
    ], size=14, gap=4)

    y2 = y + Inches(1.75)
    add_text(s, MARGIN, y2, CONTENT_W, Inches(0.3), "个人贡献", size=16, bold=True, color=ACCENT)
    add_text(s, MARGIN, y2 + Inches(0.36), CONTENT_W, Inches(0.7),
             "王邵与（Team 24）独立完成本阶段全部工作：提案修订与文献综述、两套协议与三档模型阶梯的设计、"
             "评测框架的完整实现（提示、本地封装、API 客户端、策略、指标、退化过滤、运行脚本、表格与图表）、"
             "全部实验、发现评测指标中的蕴含方向缺陷并据此修订协议、失效模式分析，以及本报告与幻灯片。",
             size=13.5, color=MUTED, line=1.25)
    footer(s, "材料：中期报告第 5 页（Challenges / Plan Adjustment / Next Steps / Individual Contributions）")
    notes(s, "【局限与下一步 10:15–11:45；收尾 11:45–13:00】局限四点：样本量小、"
             "裁判是代理指标、模型档位的局限、每策略只有一个提示。"
             "下一步：扩样本、加提示改写、加入非对抗性任务与人工评测校准。"
             "收尾三句话：能力决定平均表现，提示决定具体题目上是否翻车；评测协议决定结论；"
             "一致度不等于真实性。个人贡献：本阶段全部工作由王邵与独立完成。")
    return s


def build() -> pathlib.Path:
    SLIDES.mkdir(exist_ok=True)
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    slide_title(prs)
    slide_problem(prs)
    slide_method(prs)
    slide_results(prs)
    slide_close(prs)
    out = SLIDES / "Team24_Milestone_Slides.pptx"
    prs.save(str(out))
    print("wrote", out, f"({len(prs.slides._sldIdLst)} slides)")
    return out


if __name__ == "__main__":
    build()
