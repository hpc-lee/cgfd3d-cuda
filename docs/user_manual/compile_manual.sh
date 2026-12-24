#!/bin/sh
set -e
cd "$(dirname "$0")"
rm -f *.aux *.log *.out *.toc *.lof *.lot *.dvi
pdflatex -interaction=nonstopmode -halt-on-error manual_CGFD3D.tex
pdflatex -interaction=nonstopmode -halt-on-error manual_CGFD3D.tex
pdflatex -interaction=nonstopmode -halt-on-error manual_CGFD3D.tex
rm -f *.aux *.log *.out *.toc *.lof *.lot *.dvi
