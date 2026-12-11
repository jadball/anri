# Contributing

Thanks for considering contributing! Please read this document to learn the various ways you can contribute to this project and how to go about doing it.

## Bug reports and feature requests

### Did you find a bug?

First, do [a quick search](https://github.com/jadball/anri/issues) to see whether your issue has already been reported.
If your issue has already been reported, please comment on the existing issue.

Otherwise, open [a new GitHub issue](https://github.com/jadball/anri/issues).  Be sure to include a clear title
and description.  The description should include as much relevant information as possible.  The description should
explain how to reproduce the erroneous behavior as well as the behavior you expect to see.  Ideally you would include a
code sample or an executable test case demonstrating the expected behavior.

### Do you have a suggestion for an enhancement or new feature?

We use GitHub issues to track feature requests. Before you create a feature request:

* Make sure you have a clear idea of the enhancement you would like. If you have a vague idea, consider discussing it first on a GitHub issue.
* Check the documentation to make sure your feature does not already exist.
* Do [a quick search](https://github.com/jadball/anri/issues) to see whether your feature has already been suggested.

When creating your request, please:

* Provide a clear title and description.
* Explain why the enhancement would be useful. It may be helpful to highlight the feature in other libraries.
* Include code examples to demonstrate how the enhancement would be used.

## Making a pull request

When you're ready to contribute code to address an open issue, please follow these guidelines to help us be able to review your pull request (PR) quickly.

1. **Initial setup** (only do this once)

    <details><summary>Expand details 👇</summary><br/>

    If you haven't already done so, please [fork](https://help.github.com/en/enterprise/2.13/user/articles/fork-a-repo) this repository on GitHub.

    Then clone your fork locally with

        git clone https://github.com/USERNAME/anri.git

    or 

        git clone git@github.com:USERNAME/anri.git

    At this point the local clone of your fork only knows that it came from *your* repo, github.com/USERNAME/anri.git, but doesn't know anything the *main* repo, [https://github.com/jadball/anri.git](https://github.com/jadball/anri). You can see this by running

        git remote -v

    which will output something like this:

        origin https://github.com/USERNAME/anri.git (fetch)
        origin https://github.com/USERNAME/anri.git (push)

    This means that your local clone can only track changes from your fork, but not from the main repo, and so you won't be able to keep your fork up-to-date with the main repo over time. Therefore you'll need to add another "remote" to your clone that points to [https://github.com/jadball/anri.git](https://github.com/jadball/anri). To do this, run the following:

        git remote add upstream https://github.com/jadball/anri.git

    Now if you do `git remote -v` again, you'll see

        origin https://github.com/USERNAME/anri.git (fetch)
        origin https://github.com/USERNAME/anri.git (push)
        upstream https://github.com/jadball/anri.git (fetch)
        upstream https://github.com/jadball/anri.git (push)

    Finally, you'll need to create a Python 3 virtual environment suitable for working on this project. There a number of tools out there that making working with virtual environments easier.
    The most direct way is with the [`venv` module](https://docs.python.org/3.7/library/venv.html) in the standard library, but if you're new to Python or you don't already have a recent Python 3 version installed on your machine,
    we recommend [Miniconda](https://docs.conda.io/en/latest/miniconda.html).

    On Mac, for example, you can install Miniconda with [Homebrew](https://brew.sh/):

        brew install miniconda

    Then you can create and activate a new Python environment by running:

        conda create -n anri python=3.9
        conda activate anri

    Once your virtual environment is activated, you can install your local clone in "editable mode" with

        pip install -U pip setuptools wheel
        pip install -e .[dev]

    The "editable mode" comes from the `-e` argument to `pip`, and essential just creates a symbolic link from the site-packages directory of your virtual environment to the source code in your local clone. That way any changes you make will be immediately reflected in your virtual environment.

    </details>

2. **Ensure your fork is up-to-date**

    <details><summary>Expand details 👇</summary><br/>

    Once you've added an "upstream" remote pointing to [https://github.com/jadball/anri.git](https://github.com/jadball/anri), keeping your fork up-to-date is easy:

        git checkout main  # if not already on main
        git pull --rebase upstream main
        git push

    </details>

3. **Create a new branch to work on your fix or enhancement**

    <details><summary>Expand details 👇</summary><br/>

    Committing directly to the main branch of your fork is not recommended. It will be easier to keep your fork clean if you work on a separate branch for each contribution you intend to make.

    You can create a new branch with

        # replace BRANCH with whatever name you want to give it
        git checkout -b BRANCH
        git push -u origin BRANCH

    </details>

4. **Test your changes**

    <details><summary>Expand details 👇</summary><br/>

    Our continuous integration (CI) testing runs [a number of checks](https://github.com/jadball/anri/actions) for each pull request on [GitHub Actions](https://github.com/features/actions). You can run most of these tests locally, which is something you should do *before* opening a PR to help speed up the review process and make it easier for us.

    First, lint, format and type-check with [`ruff`](https://github.com/astral-sh/ruff) and
    [`ty`](https://github.com/astral-sh/ty), from the root of your clone:

        ruff format .
        ruff check .
        ty check .

    Tests are run with [`pytest`](https://docs.pytest.org/en/latest/), one file per process while you work (the
    whole suite also runs in one process, or on every logical CPU as CI runs it: `pytest -n logical --dist loadfile tests/unit
    tests/theory tests/reference`):

        pytest tests/theory/test_intensity.py

    Each computation is tested once, at its level, so put a new test where it belongs:

    - **`tests/theory/`: the maths and the code that computes it.** Each numbered equation of
      `docs/source/theory/` is proved with sympy from the definitions on the pages, symbolically wherever it can be.
      Each function a page names on a **Code:** line has a `_code` check comparing it with the proved expression,
      computed independently, at a tolerance derived from rounding (ulps times the condition of that value: see
      `tests/theory/common.py`), never a fixed number. Name the proof and the check on the page's **Proof:** line;
      `tests/theory/test_pages.py` checks that every named test exists. New maths goes on a page first, with its proof.
    - **`tests/unit/`: the code as software.** Compilation and recompiles, shapes and dtypes, batching agreeing with one
      call, options and code paths agreeing, stages, provenance and files, error handling, regressions, and the stage
      tests that check a method recovers a simulated truth. Not formulas: a numerical check of an identity belongs in
      `tests/theory`.
    - **`tests/reference/`: agreement with older software and published sources** (ImageD11, Dans_Diffraction, FABLE,
      NIST XCOM, Becker and Coppens), at the sources' own accuracy.

    If you fixed a bug, add the test that fails without your fix at the level where the bug was: a wrong formula in
    `tests/theory`, a wrong shape or a crash in `tests/unit`.

    If your contribution involves additions to any public part of the API, we require that you write docstrings
    for each function, method, class, or module that you add.
    See the [Writing docstrings](#writing-docstrings) section below for details on the syntax.
    You should test to make sure the documentation, theory pages included, builds without errors by running

        cd docs && sphinx-build -W -b html -D nbsphinx_execute=never source build/html

    (as the pre-push hook and the deploy job do; `make docs` serves a live preview while you edit).

    If the build fails, it's most likely due to small formatting issues. If the error message isn't clear, feel free to comment on this in your pull request.

    And finally, please update the [CHANGELOG](https://github.com/jadball/anri/blob/main/CHANGELOG.md) with notes on your contribution in the "Unreleased" section at the top.

    After all of the above checks have passed, you can now open [a new GitHub pull request](https://github.com/jadball/anri/pulls).
    Make sure you have a clear description of the problem and the solution, and include a link to relevant issues.

    We look forward to reviewing your PR!

    </details>

(writing-docstrings)=
### Writing docstrings

We use [Sphinx](https://www.sphinx-doc.org/en/master/index.html) to build our API docs, which automatically parses all docstrings
of public classes and methods using the [autodoc](https://www.sphinx-doc.org/en/master/usage/extensions/autodoc.html) extension.
Please refer to autoc's documentation to learn about the docstring syntax.

(citing-papers)=
### Citing papers

Docstrings and the Theory pages (`docs/source/theory`) use one citation style, the "Elsevier - Harvard (with titles)"
style that Zotero and Mendeley export:

    Thomas, D.J., 1992. Modern equations of diffractometry. Diffraction geometry. Acta Crystallographica Section A 48, 134–158. https://doi.org/10.1107/S0108767391008577

- **Authors:** surname, then initials with no spaces (`Poulsen, H.F.`), every author separated by commas, no "&".
- **Then:** year, title (as published), journal name in full (no abbreviations, no italics), volume, pages with an en
  dash (`134–158`), and the DOI as a `https://doi.org/` link. An article number replaces the pages (`22, 075013`).
- **Books:** title, edition, chapter if one is meant, publisher and city: `Kak, A.C., Slaney, M., 1988. Principles of
  Computerized Tomographic Imaging. IEEE Press, New York.`
- **Software and web pages:** author or organisation, `n.d.` for no date, name, link: `Wright, J.P., n.d. ImageD11.
  https://github.com/FABLE-3DXRD/ImageD11`
- **In the text:** `(Thomas, 1992)`, `(Milch and Minor, 1974)`, `(Rosca et al., 2014)` for three or more authors; add a
  place where it helps: `(Kabsch, 1988, p. 922)`.
- **Where the entry goes:** in a docstring, under a numpy-style `References` section as `.. [1] ...`, cited as `[1]_`;
  in the Theory pages, in `docs/source/theory/references.rst` under a label such as `[Thomas1992]`, cited as
  `[Thomas1992]_`.
- **Check before citing:** cite only what you have read, for what it says. Give a DOI only when it has been checked
  against the paper.
