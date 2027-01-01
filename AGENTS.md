# AGENTS.md

`docs/AGENTS.md` covers `docs/`; read it whenever a change touches a public Python API, because docs reference pages are generated from docstrings.

## Core Principles

**Delete > Replace > Add.** The best change removes code, the next best edits what exists, and new code is the last resort, because every line kept costs review, maintenance and runtime. Duplicated code, and work spent improving code that should not exist, are our most common failures. Apply these to code you write and to code you review:

1. **Question it first.** Reason from first principles, not from the code or request as given: what real problem does this solve, and what breaks without it? Never optimize, extend or fix something that should not exist. When it solves no real problem for anyone, outside users included, delete it if it is in scope, otherwise say so before building on it.
2. **Deduplicate: modify existing code before adding new code.** Most duplication is new code written where existing code should have changed. Before adding a function, component, route, setting, workflow or file, search the whole repository for code that already does the job or nearly does it. Search for what the code does (the calls, constants, messages and strings it would contain), because a copy rarely has the same name. Then change that code to cover the new case: add a parameter or hook, or extract the shared part and call it from both places. Never copy a function, parent method or component to change one step, and never paste the same block into several places. When you add a shared owner, move every existing copy to it and delete the old code in the same PR. When the same change belongs in two copies, merge them first. Before opening a PR, compare every addition with the rest of the diff and with existing code outside it, and merge any copies. Keep two similar pieces only when they must behave differently, cannot share code, or merging them would leave more code, never because merging them is more work.
3. **Fix causes, not symptoms, without growing the code.** Change the code that causes the problem instead of hiding it behind a guard, flag, retry or `try/except`, or keeping two copies of state in sync. A bug fix should add no net lines of code, not counting docs and comments: correct the faulty lines, or delete what made the bug possible. If it cannot, add the fewest lines that solve it, and be able to say what breaks without each one.
4. **Keep it small: every line must earn its place.** Build the simplest complete solution to the problem at hand: no speculative options, compatibility shims, helpers with one caller, handling for states that cannot occur, or unrelated cleanup. There is no fixed line limit, but the more code a PR adds, not counting docs and comments, the stronger its reason must be for why it cannot be smaller. Add a test only for a high-risk path that existing tests miss.
5. **Keep it fast.** Do not add latency, memory, network calls, bundle size or cost that the result does not need. Look for repeated work, extra requests and queries, and sequential calls that could be batched. When you touch a hot path or claim a speedup, measure the complete operation before and after, and drop an optimization that does not earn its code.
6. **Ship it working.** Keep existing behavior unless removing it is the point of the change and the evidence shows nobody needs it. Run the real changed path, but never against production, remove everything the change leaves unused, and say what you did not verify.

**Review gate: duplication comes first, before looking for bugs.** Take each function, method, component, route, script and block of several lines the diff under review adds, one by one but with the searches batched, and search for its twin as principle 2 describes: in the rest of its file and parent class, elsewhere in the diff, and in the rest of the repository. Report every twin as a blocking finding, with the other copy's `file:line` and the change that leaves one owner, unless the code shows that a principle 2 exception applies. Then ask whether each addition should exist at all, whether deleting or modifying existing code would have been enough, and whether it makes anything measurably slower than the result needs. Those are blocking findings too, never suggestions. Judge the code, not the PR's title or description: they may be missing, outdated or wrong, and that is never a finding.

**Follow-up reviews finish a review, they do not start it over.** Check that earlier findings are settled, then review everything that changed since the last review as strictly as the first time, including fixes the reviewer asked for. On code that was already reviewed, raise something new only if it is HIGH or CRITICAL. Accept a maintainer's decision, and any rejection that holds up in the code. In every review, give the smallest fix for each finding, preferably one that deletes or changes lines, and never ask for a guard, option, test or abstraction that the problem does not need.

## PR Review

Beyond the shared rules above:

- Accept only a fix for a reproducible production bug or a broadly useful feature. Close incorrect, niche, speculative or AI-generated bloat.
- New arguments and new dependencies are high-barrier exceptions: accept one only when nothing existing can do the job. Never add base dependencies: use the standard library or existing ones, or lazily `check_requirements` a truly needed package where it is used.
- Delete mock tests, including monkeypatched platform or device state. Validate the real code path on real CI targets.
- Keep an implementation that a maintainer asked to leave disabled at its owner, with a linked tracking issue that says what evidence is needed to re-enable it.
- Cover every supported task, platform, version and integration that the changed owner affects.
- Remind unsigned contributors to complete the CLA. Do not close PRs opened by Ultralytics organization team members.
- Fix accepted contributions on their existing PR branches; never create replacement or follow-up PRs for review repairs.

## PR Workflow

Work on a feature branch in a new git worktree (`git fetch origin main && git worktree add --no-track ../<name> -b <branch> origin/main`), because the primary checkout may hold in-flight work. Read your full diff against the Core Principles and fix what you find, then open a PR. Never push to `main` and never force-push. After opening a PR:

1. **Wait for the `actions` check and the review**, then pull. The check pushes an auto-format commit when needed. `UltralyticsAssistant` posts the opening review, except on PRs opened by bots or by that account. Every push runs the check, so a green check does not mean that a review you requested has arrived: look for the review itself.
2. **Handle every finding**, from `UltralyticsAssistant` and from people, suggestions included. Check each one against the code and the Core Principles first, since reviewers can be wrong:
   - **Accept:** fix it at its owner, everywhere it applies, push all fixes together, and reply with the commit.
   - **Reject:** reply with the evidence. Reject a finding whose fix would add code for a case that does not happen.
   - **Do not let fixes grow the PR.** Look first for the fix that deletes or changes code. When a round of fixes adds more code than it removes, ask whether the code that attracts the findings should exist at all.

   Reply in the finding's own thread and resolve it, or in the PR discussion if it has no thread. When you reject a person's finding, leave it for them to resolve. Silence is not an answer: the next review reads those replies.

3. **Request a new review** (`gh pr edit <number> --add-reviewer UltralyticsAssistant`) once your fixes are pushed, your replies are posted and the `actions` check for that push has finished, because a push does not start one. Then repeat from step 1. Skip it on that account's own PRs, when its last review left nothing blocking open on the live head, or when no commit or reply followed that review. Make **at most 3 requests per PR**, counting everyone's. Never flip code back and forth between findings: keep the version that fits the Core Principles and say why in the thread. Handle the last requested review like the others, then stop requesting. If a serious finding is still open, the approach is usually wrong: reconsider the change from principle 1, and comment on the PR with what is open and what you recommend, for a maintainer to decide.
4. **Read the full diff once more** against the Core Principles, or have a fresh agent do it when the automated review failed or did not run. Call the PR ready, or merge it, only when that read is clean on the live head, checks pass, every finding is answered, and no serious finding or person's objection is open.
5. **Share the branch.** Bots and people push to it too: `git pull --rebase` before pushing, and never reset or revert commits you did not author.
6. **Clean up after the merge:** remove the PR's worktree and branch, and fast-forward local `main` if nobody is working in it.

## Commands

```bash
# Editable install matching ci.yml's Tests job; [dev] does not include ruff
uv pip install -e ".[dev,export-base,export-openvino]" ruff

# Tests job suite (slow tests run only with --slow); single test
pytest -n auto --dist=loadfile tests/ --export-env base
pytest tests/test_python.py::test_predict_img -v

# Lint and format; [tool.ruff] in pyproject.toml (line length 120, Google docstrings) is what docs.yml enforces
ruff format . && ruff check --fix .

# Markdown with the bot's pinned Prettier: --tab-width 4 for docs/**/*.md (4-space list continuation), omit it elsewhere
uvx --from ultralytics-actions@latest ultralytics-actions-prettier --tab-width 4 --print-width 120 --write docs/en/page.md
```

- `ci.yml` Tests: Python 3.13 on ubuntu-latest, macos-latest, windows-latest and ubuntu-26.04-arm, plus Python 3.8 with torch 1.8.0 (the supported floors) and Python 3.15 (`export-openvino` only; ONNX Runtime tests skipped). CI restores cached weights and datasets (`.github/actions/ci-assets`, built from `tests/cache_test_assets.py`) and sets `YOLO_AUTOINSTALL=false`.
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
- The Ultralytics GitHub App adds license headers and pushes auto-format commits, and `docs.yml` pushes ruff fixes and "Auto-update Ultralytics Docs Reference" commits to same-repo PR branches; don't add or revert headers by hand.
- Google-style docstrings with types in parentheses (`arg1 (int): ...`).
- Tasks and modes always appear in the order of the `TASKS` and `MODES` tuples in `cfg/__init__.py` (`detect, segment, semantic, depth, classify, pose, obb`; `train, val, predict, export, track, benchmark`) — in tables, navs, prose, code, and the Ultralytics Platform.
- Precision is the single `quantize` arg and `nms` is tri-state (`None` external NMS, `True` embed NMS on export, `False` NMS-free head where supported); `_handle_deprecation` maps legacy `half`/`int8`/`end2end` onto them, so never use those in new code or docs.

## Pitfalls

- Tests hit the network (weights and assets download into `WEIGHTS_DIR`; `MODEL` sits under a "path with spaces" directory on purpose). Even a focused run's session cleanup (`tests/conftest.py` `pytest_sessionfinish`) deletes `bus.jpg`, `yolo26n.onnx` and `yolo26n.torchscript` from the cwd and exported models under `WEIGHTS_DIR`, so run tests from a scratch cwd. Export tests use the `isolated_model` fixture (or `isolated_model_path(tmp_path, model)`) to avoid xdist filename races.
- pytest `addopts` includes `--doctest-modules`, but CI runs only `tests/`, so package doctests are not exercised in CI.
- Subclass the task-neutral engine and override hooks; do not fork training or prediction loops. Keep format-specific export behavior in `utils/export/` and bind it at export time; do not add `self.format` branches to `nn/modules/head.py`. Preserve lazy imports so importing Ultralytics does not eagerly load torchvision through SAM.
