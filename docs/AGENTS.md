# AGENTS.md

Instructions for `docs/`, in addition to the root `AGENTS.md`. `docs/README.md` explains the layout, the build and the preview.

## Content

- **`docs/en/platform/` describes Ultralytics Platform, whose code is not in this repository.** Do not add or change a claim about it from inference. Check it in the product or cite a confirmed source, and otherwise say in the PR that it is unverified.
- **Numbers in one table or comparison come from one measurement session,** with the hardware and the package versions stated. Mixed sessions make differences that are only noise look real. Never fill a gap with an estimate.
- **Run the code and commands you document,** and check behavior against the package, not against another page.
- **Change what a reader would notice.** Do not open PRs that only reword or satisfy a linter, do not repeat in prose what a chart or table next to it shows, and leave the introductions and banner images of the README files alone unless asked.
- **Citations** use a `!!! quote "Citation"` admonition that holds an `=== "BibTeX"` tab and a `bibtex` code fence, indented four spaces per level. A block that only thanks sources is titled "Acknowledgments".

## Publishing

Production is not built by `build_docs.py`. A central publisher, outside this repository, renders the same files with its own code, so a page can pass the local build and still be wrong online.

- **Keep Jinja as simple as the existing macros.** The publisher supports `{% include %}`, `{% set %}` with literal values, the imported `param_table`, plain variables, `name or "text"`, and `"a" if "x" in name else "b"`. It has no filters, other loops or computed values, and prints an expression it does not know as raw text.
- **Keep `<benchmark-chart>` and `<platform-annotation-models>`.** The publisher renders them. They are empty locally and on GitHub.
- **Link between pages with relative `.md` paths.** The publisher converts them.
- **Redirects are in the publisher, not here.** When you move, rename or delete a page, list the old and new URLs in the PR so that a maintainer can add them.

## Generated pages

- **`docs/en/reference/` is generated from docstrings,** except `reference/index.md`. Edit the docstring. `docs.yml` regenerates the pages and pushes them to PRs from branches of this repository; for a fork, run `python docs/build_reference.py` yourself after you add, remove or rename a public API.
- **Every parameter needs a type,** in the signature or the docstring. The full build fails without it.
- **Comparison pages** (`docs/en/compare/`) belong to the `ultralytics/docs` repository. Change them there.
- **Check `git diff --cached` after `python docs/build_docs.py`.** It restores the files it changed, but it stages new reference pages with `git add -f`, and the restore does not undo that.
