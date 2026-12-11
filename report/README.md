# Final report

`report.pdf` is the final project report (ICASSP 2027 template, two columns, 14 pages).

| File | Content |
|---|---|
| `report.tex`, `refs.bib` | LaTeX source and references |
| `spconf.sty`, `IEEEbib.bst` | ICASSP 2027 paper kit (unchanged) |
| `make_tables.py` | writes the bodies of the result tables to `tables/` from the result files |
| `make_figures.py` | writes the charts to `figures/` from the result files and copies the photo montages |
| `check_numbers.py` | checks every number in the running text against the result files |

Build (MiKTeX or TeX Live), from this folder:

```
python make_tables.py
python make_figures.py
pdflatex report
bibtex report
pdflatex report
pdflatex report
python check_numbers.py
```

The three scripts read `../results/` by default; pass another results folder as the first argument.
