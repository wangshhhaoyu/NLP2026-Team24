#!/usr/bin/env bash
# Build the midterm report and progress slides from LaTeX sources.
#
#   bash scripts/build_pdfs.sh
#
# Requires: TeX Live (xelatex), the ACL style files in ./acl, and
# `python scripts/make_report_assets.py` to have been run at least once.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# The ACL style files live in ./acl; acl.sty is installed in the user's local
# texmf tree (see README), the .bst must be next to the .tex for bibtex.
cp acl/acl_natbib.bst report/ 2>/dev/null || true
cp acl/acl_natbib.bst slides/ 2>/dev/null || true

echo "==> regenerating tables and figures"
python scripts/make_report_assets.py

echo "==> building report/milestone.tex"
cd report
xelatex -interaction=nonstopmode milestone.tex >/dev/null
bibtex milestone >/dev/null || true
xelatex -interaction=nonstopmode milestone.tex >/dev/null
xelatex -interaction=nonstopmode milestone.tex >/dev/null
cd "$ROOT"

echo "==> building report/milestone_zh.tex (Chinese version)"
cd report
xelatex -interaction=nonstopmode milestone_zh.tex >/dev/null
bibtex milestone_zh >/dev/null || true
xelatex -interaction=nonstopmode milestone_zh.tex >/dev/null
xelatex -interaction=nonstopmode milestone_zh.tex >/dev/null
cd "$ROOT"

echo "==> building slides/milestone_slides.tex"
cd slides
xelatex -interaction=nonstopmode milestone_slides.tex >/dev/null
xelatex -interaction=nonstopmode milestone_slides.tex >/dev/null
cd "$ROOT"

echo "==> building report/case_study_zh.tex (cross-model case study, appendix)"
cd report
xelatex -interaction=nonstopmode case_study_zh.tex >/dev/null
xelatex -interaction=nonstopmode case_study_zh.tex >/dev/null
cd "$ROOT"

# ---------------------------------------------------------------- names ---
# The deliverable PDFs are published under Chinese names; the two names the
# assignment prescribes (Team24_Milestone.pdf / Team24_Milestone_Slides.pdf)
# are kept as copies inside the submission folder.
CN_REPORT="Team24_中期报告.pdf"
CN_SLIDES="Team24_中期幻灯片.pdf"
CN_REPORT_ZH="Team24_中期报告_中文版.pdf"
CN_CASESTUDY="Team24_跨模型案例分析.pdf"

# Copy helper: a PDF that is open in a viewer cannot be overwritten on
# Windows.  In that case we stage the new file next to it as "<name>.new.pdf"
# and keep the build going instead of aborting.
copy_or_warn() {
    local src="$1" dst="$2"
    if cp "$src" "$dst" 2>/dev/null; then
        rm -f "${dst%.pdf}.new.pdf"
    else
        echo "!! could not write $dst (file in use?) -- staged as ${dst%.pdf}.new.pdf"
        cp "$src" "${dst%.pdf}.new.pdf"
    fi
}

mkdir -p midterm
# drop the old English-named copies so that only one naming scheme is shipped
rm -f midterm/Team24_Milestone.pdf midterm/Team24_Milestone_Slides.pdf \
      midterm/Team24_Milestone_ZH.pdf midterm/Team24_CaseStudy_CrossModel.pdf
copy_or_warn report/milestone.pdf "midterm/$CN_REPORT"
copy_or_warn slides/milestone_slides.pdf "midterm/$CN_SLIDES"
copy_or_warn report/milestone_zh.pdf "midterm/$CN_REPORT_ZH"
copy_or_warn report/case_study_zh.pdf "midterm/$CN_CASESTUDY"

# Keep the submission folder in sync with the freshly built PDFs.
SUB="midterm/NLP2026_Team24_Research"
if [ -d "$SUB" ]; then
    mkdir -p "$SUB/Additional"
    # the names the assignment prescribes
    cp report/milestone.pdf "$SUB/Team24_Milestone.pdf"
    cp slides/milestone_slides.pdf "$SUB/Team24_Milestone_Slides.pdf"
    # the same files under their Chinese names
    cp report/milestone.pdf "$SUB/$CN_REPORT"
    cp slides/milestone_slides.pdf "$SUB/$CN_SLIDES"
    # supplementary material
    cp report/milestone_zh.pdf "$SUB/Additional/$CN_REPORT_ZH"
    cp report/case_study_zh.pdf "$SUB/Additional/$CN_CASESTUDY"
    rm -f "$SUB/Additional/Team24_Milestone_ZH.pdf" \
          "$SUB/Additional/Team24_CaseStudy_CrossModel.pdf"
    # phase 1 material (kept in the team folder, per the submission rules)
    if [ -f proposal/Team24_Research_Proposal.pdf ]; then
        mkdir -p "$SUB/Proposal"
        cp proposal/Team24_Research_Proposal.pdf "$SUB/Proposal/Team24_Proposal.pdf"
    fi
    # phase 2 material also inside its phase folder
    mkdir -p "$SUB/Midterm"
    cp report/milestone.pdf "$SUB/Midterm/Team24_Milestone.pdf"
    cp slides/milestone_slides.pdf "$SUB/Midterm/Team24_Milestone_Slides.pdf"
    cp report/milestone.pdf "$SUB/Midterm/$CN_REPORT"
    cp slides/milestone_slides.pdf "$SUB/Midterm/$CN_SLIDES"
fi

echo "==> done"
ls -la midterm
