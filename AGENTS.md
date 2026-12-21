# AGENTS.md

`docs/AGENTS.md` covers `docs/`; read it whenever a change touches a public Python API, because docs reference pages are generated from docstrings.

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls. Never add base dependencies: use the standard library or existing ones, or lazily `check_requirements` a truly needed package where it is used.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree on a feature branch (`git fetch origin main && git worktree add <path> -b <branch> origin/main`) and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Review

- Require a reproducible production bug or a broadly useful feature; close incorrect, niche, speculative, or AI-generated bloat.
- Treat new arguments, new dependencies, and PRs with more than 50 net added non-documentation code lines, counting tests and offsetting additions with deletions, as high-barrier exceptions. The PR author must strongly justify why the complete change cannot be smaller or use an existing owner, and defend how it avoids duplication and improves maintainability or scalability.
- Delete mock tests, including monkeypatched platform or device state. Prefer focused validation of the real code path on real CI targets, adding only minimal regression coverage for a high-risk gap.
- Review the full live diff independently; approvals, comments, descriptions, and green CI are supporting evidence, not proof.
- Reject compatibility shims, duplicated helpers, dead code, unrelated cleanup, and complexity that does not pay for itself.
- Preserve an existing implementation when a maintainer explicitly requests it remain temporarily disabled at its owner
  with a linked tracking issue; require the issue to document the evidence needed to re-enable it.
- Require production-ready behavior across supported tasks, platforms, versions, and integrations affected by the owner change.
- Remind unsigned contributors to complete the CLA. Do not close PRs opened by Ultralytics organization team members.
- Merge only the exact cold-reviewed live head after terminal-green checks and zero unresolved review threads.
- Fix accepted contributions on their existing PR branches; never create replacement or follow-up PRs for review repairs.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, remove its local worktree and branch.

## Commands

```bash
# Editable install matching ci.yml's Tests job; [dev] does not include ruff
uv pip install -e ".[dev,export-base,export-openvino,solutions]" ruff

# Tests job suite (slow tests run only with --slow); single test
pytest -n auto --dist=loadfile tests/ --export-env base
pytest tests/test_python.py::test_predict_img -v

# Lint and format; [tool.ruff] in pyproject.toml (line length 120, Google docstrings) is what docs.yml enforces
ruff format . && ruff check --fix .

# Markdown with the bot's pinned Prettier: --tab-width 4 for docs/**/*.md (4-space list continuation), omit it elsewhere
uvx --from ultralytics-actions@latest ultralytics-actions-prettier --tab-width 4 --print-width 120 --write docs/en/page.md
```

- `ci.yml` Tests: Python 3.13 on ubuntu-latest, macos-latest, windows-latest and ubuntu-26.04-arm, plus Python 3.8 with torch 1.8.0 (the supported floors) and Python 3.15 (`solutions` extra only; ONNX Runtime and OpenVINO tests skipped). CI restores cached weights and datasets (`.github/actions/ci-assets`, built from `tests/cache_test_assets.py`) and sets `YOLO_AUTOINSTALL=false`.
- `--export-env` filters `tests/test_exports.py` by the env ids of `EXPORT_ENVS` in `engine/exporter.py` and never installs anything. The IsolatedExports job builds each env with `.github/scripts/create-export-env.py --env <id>` (`--list` prints the ids). GPU tests live in `tests/test_cuda.py` and skip without CUDA.

## Where to look

Paths are under `ultralytics/` unless they start with `docs/` or `tests/`.

- Training loop, AMP, EMA, resume, DDP → `engine/trainer.py`, `utils/torch_utils.py`, `utils/dist.py`; losses → `utils/loss.py`, `utils/tal.py`, `models/utils/loss.py` (RT-DETR), the model's `init_criterion()` in `nn/tasks.py`.
- Wrong mAP/metrics or val output → `engine/validator.py`, `models/yolo/<task>/val.py`, `utils/metrics.py`.
- Predict results, plotting, saving → `engine/predictor.py`, `engine/results.py`, `utils/plotting.py`; source routing → `data/build.py` `check_source`/`load_inference_source`, `data/loaders.py`; NMS/postprocess → `utils/nms.py`.
- New or changed argument → `cfg/default.yaml`, the matching `CFG_*_KEYS` type set, `_handle_deprecation` if renaming, then `docs/en/usage/cfg.md` and the shared tables in `docs/macros/`.
- New layer → the matching module under `nn/modules/`, exported from `nn/modules/__init__.py` and imported into `nn/tasks.py` so `parse_model` resolves it; touch `base_modules`/`repeat_modules` only if it needs channel or repeat handling.
- New export format → `export_formats()` row plus an `EXPORT_ENVS` recipe, `export_<fmt>` method, conversion code under `utils/export/`, a runtime class in `nn/backends/` exported from `nn/backends/__init__.py` and registered in `AutoBackend._BACKEND_MAP`, then `tests/test_exports.py`.
- New trainable YOLO task → Trainer/Validator/Predictor under `models/yolo/<task>/` wired into `task_map`, a model class with `init_criterion` in `nn/tasks.py`, a head in `nn/modules/head.py`, a YAML in `cfg/models/`, and `TASKS`, `TASK2DATA`, `TASK2CALIBRATIONDATA`, `TASK2MODEL`, `TASK2METRIC`; check `guess_model_task()`, `build_yolo_dataset()`, and the `Results` type it produces.
- Dataset load/label/cache errors → `data/utils.py`, `data/base.py`, `data/dataset.py` (delete the stale `.cache`); augmentation → `data/augment.py`, `utils/instance.py`.
- Download or asset failures → `utils/downloads.py`, `utils/checks.py` `check_file`.

## Conventions

- Versions are `MAJOR.MINOR.PATCH`, no suffixes. Bumping `__version__` in `ultralytics/__init__.py` releases: on push to main, `publish.yml` tags, creates the GitHub release, and publishes to PyPI.
- Ultralytics Actions adds license headers and pushes auto-format commits (`format.yml`), and `docs.yml` pushes ruff fixes and "Auto-update Ultralytics Docs Reference" commits to same-repo PR branches; don't add or revert headers by hand.
- Google-style docstrings with types in parentheses (`arg1 (int): ...`).
- Tasks and modes always appear in the order of the `TASKS` and `MODES` tuples in `cfg/__init__.py` (`detect, segment, semantic, depth, classify, pose, obb, s3d`; `train, val, predict, export, track, benchmark`) — in tables, navs, prose, code, and the Ultralytics Platform.
- Precision is the single `quantize` arg and `nms` is tri-state (`None` external NMS, `True` embed NMS on export, `False` NMS-free head where supported); `_handle_deprecation` maps legacy `half`/`int8`/`end2end` onto them, so never use those in new code or docs.

## Pitfalls

- Tests hit the network (weights and assets download into `WEIGHTS_DIR`; `MODEL` sits under a "path with spaces" directory on purpose). Even a focused run's session cleanup (`tests/conftest.py` `pytest_sessionfinish`) deletes `bus.jpg`, `yolo26n.onnx` and `yolo26n.torchscript` from the cwd and exported models under `WEIGHTS_DIR`, so run tests from a scratch cwd. Export tests use the `isolated_model` fixture (or `isolated_model_path(tmp_path, model)`) to avoid xdist filename races.
- pytest `addopts` includes `--doctest-modules`, but CI runs only `tests/`, so package doctests are not exercised in CI.
- Subclass the task-neutral engine and override hooks; do not fork training or prediction loops. Keep format-specific export behavior in `utils/export/` and bind it at export time; do not add `self.format` branches to `nn/modules/head.py`. Preserve lazy imports so importing Ultralytics does not eagerly load torchvision through SAM.
