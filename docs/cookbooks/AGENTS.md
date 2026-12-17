# Cookbook notebooks - Agent Instructions

Rules for every notebook in `docs/cookbooks/`. The full guidance, with the card, jupytext and removal steps, is in [NOTES.md](NOTES.md); read it before adding or editing a notebook.

- Keep each notebook as simple as it can be: cells run top to bottom, and no wrapper function does what a library call or one command already does.
- Put the Open In Colab badge under the title in the first markdown cell, linking to the notebook's own file on `develop` (exact form in `NOTES.md`); the `cookbook-rules` pre-commit hook enforces it.
- Plot inline: put `%matplotlib inline` and `%config InlineBackend.close_figures = True` once in the imports cell, and never call `plt.show()`.
- Install with `%pip install ...`, never `!pip install`.
- Every `pip install` line in a notebook passes `-q` right after `install`, so the install cell prints no log; the `cookbook-rules` pre-commit hook enforces it.
- Run every other command as an IPython `!` line with `{name}` for Python variables, for example `!curl -sSfL --retry 5 -C - -o "{path}" "{url}"` or `!tar -xf "{archive}" -C "{folder}"`. Never use `subprocess` or `os.system`. Rerunnable commands need no existence check or completion marker.
- Use a package the project already installs before writing a helper: `rfdetr.config.DEVICE` for the device, `tqdm.auto` for progress, `supervision` for box overlap, OpenCV for sparse frame reads, `scipy` and `pandas` for numerics and binning. A package outside the `%pip install` line goes into it.
- Keep a helper that two or more cookbooks share in a private package module (see `AGENTS.md` at the repository root), and import it in the notebook.
- A local import goes first in its function body, right after the docstring.
- Do not add tests under `tests/` that read or execute a notebook: notebooks are verified by running them in Colab, not in the regular CI. Test the package helpers a notebook imports instead.
- The `cookbook-rules` pre-commit hook checks the badge and install commands in all cookbooks. It also checks the camera notebooks for shell pip, explicit plot display, and process-launch commands.
