#!/usr/bin/env python
# Export the slide deck to PDF with the locally installed PowerPoint.
#
#   python scripts/export_pptx_pdf.py
#
# PowerPoint has no command line exporter, so the deck is driven through COM.
# The COM bridge is written as a VBScript (cscript is part of Windows and
# needs no extra Python package) and it is executed on a temporary copy with
# an ASCII path, because the repository path contains non-ASCII characters.
#
# If PowerPoint is not available the script fails loudly instead of silently
# shipping a stale PDF.
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PPTX = ROOT / "slides" / "Team24_Milestone_Slides.pptx"
DEFAULT_PDF = ROOT / "slides" / "Team24_Milestone_Slides.pdf"

VBS = """Option Explicit
Dim pptApp, pres, base
base = "{base}" & "\\"
Set pptApp = CreateObject("PowerPoint.Application")
Set pres = pptApp.Presentations.Open(base & "deck.pptx", 0, 0, 0)
pres.SaveAs base & "deck.pdf", 32
pres.Close
pptApp.Quit
WScript.Echo "exported"
"""


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="export the deck to PDF via PowerPoint")
    ap.add_argument("--src", type=pathlib.Path, default=DEFAULT_PPTX)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_PDF)
    args = ap.parse_args()
    PPTX, PDF = args.src, args.out
    if not PPTX.exists():
        print(f"!! {PPTX} is missing -- run make_slides.py first")
        return 1
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="team24_slides_"))
    try:
        shutil.copy(PPTX, tmp / "deck.pptx")
        script = tmp / "export.vbs"
        script.write_text(VBS.format(base=str(tmp)), encoding="ascii")
        cscript = shutil.which("cscript") or r"C:\Windows\System32\cscript.exe"
        proc = subprocess.run([cscript, "//nologo", str(script)],
                              capture_output=True, text=True, timeout=300)
        if proc.returncode != 0 or not (tmp / "deck.pdf").exists():
            print("!! PowerPoint export failed:", proc.stdout.strip(), proc.stderr.strip())
            return 1
        shutil.copy(tmp / "deck.pdf", PDF)
        print("wrote", PDF)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
