# Mars–Phobos nonspherical gravity

[![README views](https://hits.sh/github.com/trabajosindividuales/Paper-AstroSpace.svg?label=README%20views)](https://hits.sh/github.com/trabajosindividuales/Paper-AstroSpace/)

Reproducibility files for the numerical results in Section 5.8 of *From point electrostatic sources to extended electrostatic architectures near Lagrange points*, by Vladimir S. Aslanov and Juan A. Vera.

- [Initial estimate](article/estimate_nonspherical_l1.py) and [results](article/estimate_nonspherical_l1.json)
- [Refined calculation](article/refine_nonspherical_l1.py) and [results](article/refine_nonspherical_l1.json)

Run from the repository root with Python 3.12:

~~~
python -m pip install -r requirements.txt
python -B article/estimate_nonspherical_l1.py
python -B article/refine_nonspherical_l1.py
~~~

Each script regenerates its JSON output and runs the numerical assertions. The refinement imports the estimate and requires NumPy.

## Manuscript

The [clean final revision (PDF)](Paper_ASTRO_SPACE.pdf) and its [LaTeX source](Paper_ASTRO_SPACE.tex) are included with the bibliography, figures and journal template. Build from the repository root with:

~~~
latexmk -pdf -interaction=nonstopmode -halt-on-error Paper_ASTRO_SPACE.tex
~~~
