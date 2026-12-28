#!/usr/bin/env bash
# Build the midterm report (and its appendix) from LaTeX sources.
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

echo "==> building report/case_study_zh.tex (cross-model case study, appendix)"
cd report
xelatex -interaction=nonstopmode case_study_zh.tex >/dev/null
xelatex -interaction=nonstopmode case_study_zh.tex >/dev/null
cd "$ROOT"

echo "==> building the Chinese progress slides"
python scripts/make_slides.py
python scripts/export_pptx_pdf.py

# ---------------------------------------------------------------- names ---
# The assignment prescribes English file names for everything that is
# uploaded, so the delivery uses English names only.
REPORT="Team24_Milestone.pdf"          # milestone report (English, ACL style)
REPORT_ZH="Team24_Milestone_ZH.pdf"    # the same report in Chinese
CASESTUDY="Team24_CaseStudy_CrossModel.pdf"  # cross-model case study appendix
SLIDES="Team24_Milestone_Slides.pdf"   # progress slides (5 pages, Chinese)
SLIDES_PPTX="Team24_Milestone_Slides.pptx"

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
copy_or_warn report/milestone.pdf "midterm/$REPORT"
copy_or_warn report/milestone_zh.pdf "midterm/$REPORT_ZH"
copy_or_warn report/case_study_zh.pdf "midterm/$CASESTUDY"
copy_or_warn slides/Team24_Milestone_Slides.pdf "midterm/$SLIDES"

# Keep the submission folder in sync with the freshly built PDFs.
SUB="midterm/NLP2026_Team24_Research"
if [ -d "$SUB" ]; then
    mkdir -p "$SUB/Additional"
    # the names the assignment prescribes
    cp report/milestone.pdf "$SUB/$REPORT"
    # supplementary material (English names, as the assignment requires)
    cp report/milestone_zh.pdf "$SUB/Additional/$REPORT_ZH"
    cp report/case_study_zh.pdf "$SUB/Additional/$CASESTUDY"
    # phase 1 material (kept in the team folder, per the submission rules)
    if [ -f proposal/Team24_Research_Proposal.pdf ]; then
        mkdir -p "$SUB/Proposal"
        cp proposal/Team24_Research_Proposal.pdf "$SUB/Proposal/Team24_Proposal.pdf"
    fi
    # phase 2 material also inside its phase folder
    mkdir -p "$SUB/Midterm"
    cp report/milestone.pdf "$SUB/Midterm/$REPORT"
    cp slides/Team24_Milestone_Slides.pdf "$SUB/Midterm/$SLIDES"
    cp slides/Team24_Milestone_Slides.pptx "$SUB/Midterm/$SLIDES_PPTX"
fi

echo "==> done"
ls -la midterm
