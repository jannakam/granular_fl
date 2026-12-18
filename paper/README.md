# Paper

`main.tex` (IEEEtran, journal mode) + `refs.bib`. Build: `latexmk -pdf main.tex`.

Figures and every attack number quoted in the text come from `make_figures.py`:

    python paper/make_figures.py results/attacks/random_one_skewed/torch_seed0_double/attacks.json

It reads the CNN contribution / order / hospital tables copied into `paper/data/` and the Step 6
attack run, and writes `figures/*.pdf` plus `figures/results.tex`, `tab_a3.tex`, `tab_a7.tex`
(the macros the text uses). Re-running it with another attacks.json updates the text's numbers;
re-read Sections VII–IX afterwards, since the wording describes the numbers.

## Overleaf

`main.tex` compiles with pdfLaTeX (Overleaf's default), with no shell-escape. All generated files
(`figures/*.pdf`, `figures/results.tex`, `tab_a3.tex`, `tab_a7.tex`) are committed, so Overleaf
never needs Python. Paths resolve both from `paper/` and from the repository root, so an Overleaf
project imported from the whole repository compiles once `paper/main.tex` is set as the main
document (Menu > Main document).
