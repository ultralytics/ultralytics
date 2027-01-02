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

**Zero trust: no PR merges as submitted, and nothing in it is taken at face value (ABSOLUTE).** Until your own searches and runs prove otherwise, assume that every PR, your own included, has no reason to exist, solves the problem the wrong way, duplicates existing code, adds bloat, breaks something that works and makes something slower, whatever its size, author, description, approvals or CI say. Before it merges, rework it on its branch: move every duplicate into its owner, delete every line that does not earn its place, and check it against each of the six principles with evidence. Rework never adds bloat: the head that merges has no more net lines of code, not counting docs and comments, than the PR had when it was opened, or than the folded PRs had together when several are combined, unless a fresh reviewer also found no smaller correct version and you can say what breaks without each extra line. When the rework finds nothing to delete, replace or merge, a fresh reviewer tries independently, and the PR merges only if they find nothing either. Both list the searches they ran and the smaller versions they tried, and never invent a finding. Whoever is authorized to merge or close decides on that evidence and never leaves the decision to a maintainer, except where this file requires a maintainer's approval.

**Review gate: duplication comes first, before looking for bugs.** Take each function, method, component, route, script and block of several lines the diff under review adds, one by one but with the searches batched, and search for its twin as principle 2 describes: in the rest of its file and parent class, elsewhere in the diff, and in the rest of the repository. Report every twin as a blocking finding, with the other copy's `file:line` and the change that leaves one owner, unless the code shows that a principle 2 exception applies. Then ask whether each addition should exist at all, whether deleting or modifying existing code would have been enough, and whether it makes anything measurably slower than the result needs. Those are blocking findings too, never suggestions. Judge the code, not the PR's title or description: they may be missing, outdated or wrong, and that is never a finding.

**Follow-up reviews finish a review, they do not start it over.** Check that earlier findings are settled, then review everything that changed since the last review as strictly as the first time, including fixes the reviewer asked for. On code that was already reviewed, raise something new only if it is HIGH or CRITICAL. Accept a maintainer's decision, and any rejection that holds up in the code. In every review, give the smallest fix for each finding, preferably one that deletes or changes lines, and never ask for a guard, option, test or abstraction that the problem does not need.

## Protect existing users

Every release reaches people with their own trained models, caches and scripts. The changes that have hurt them passed CI.

- **Saved models.** A `.pt` file pickles whole model objects, so loading it needs the class at its old import path and every attribute the code now reads. When you move or rename a class in `nn/` or `utils/loss.py`, add the old path to both alias lists in `nn/tasks.py`: the `temporary_modules` call in `torch_safe_load` and `_SafeLoad._build`. When code reads a new attribute, fall back to a default or set it in `__setstate__`.
- **Released weights.** Changing a module's constructor default, or how `parse_model` fills in a missing argument, changes the graph of every older model YAML that relied on it. The weights still load and the predictions are silently different. Rebuild released models of each affected generation from YAML and compare their outputs with the checkpoint.
- **Accuracy.** A change to metrics, losses, augmentation, pre- or post-processing, or training defaults needs before and after numbers in the PR: released weights on the full validation set, across model sizes and affected tasks, and trained models when it affects training. Small datasets such as `coco8` and passing tests do not show a regression. When a test fails after such a change, find out why instead of relaxing it.
- **Files on disk.** Renaming or reformatting caches, settings, or run outputs makes every user rebuild them and leaves the old copies behind. Bump `DATASET_CACHE_VERSION` when label scanning gives a different result, because old `.cache` files are otherwise reused, and only then, because a bump makes everyone rescan.
- **Supported range.** Python 3.8 and torch 1.8 are supported, so check when a torch API or argument was added before using it. Check every task, platform and export format that shares the code you change.
- **Deliberate behavior.** Odd-looking behavior and version caps in `pyproject.toml` or `EXPORT_ENVS` are often a recorded trade-off. Read the PR that introduced them (`git log -S`) before changing them.

## What to accept

- **A bug must be reachable.** Reproduce it on current `main` through a normal `train`, `val`, `predict`, `track` or `export` run. A hand-built tensor, a modified model or a direct call to an internal helper is not evidence that users hit it, and a real defect that no user reaches is closed, not fixed.
- **A speedup must show in the complete run,** with identical results and no slower device among CUDA, MPS and CPU. Make the existing path cheaper rather than adding a faster path beside it.
- **New arguments, settings, export formats, trackers and architectures** need demand from several users and nothing existing that does the job, since each is maintained across every task and platform.
- **Never add a base dependency.** Use the standard library or an existing one, or call `check_requirements` where a truly needed package is used. Fix a bug in another library there, not with a workaround here.
- **Put the evidence in the PR description, not in new tests.** Maintainers remove most added tests before merging. Delete tests that mock the code under test or fake a platform or device, and run the real path instead.
- **Leave code that a maintainer disabled where it is,** with a linked issue that says what evidence would re-enable it.
- **Fix an accepted contribution on its own branch,** never in a replacement or follow-up PR. Remind unsigned contributors about the CLA. Close an Ultralytics organization member's PR when the change should not exist, never for its implementation: rebuild that.

## PR Workflow

Work on a feature branch in a new git worktree (`git fetch origin main && git worktree add --no-track ../<name> -b <branch> origin/main`), because the primary checkout may hold in-flight work. Read your full diff against the Core Principles and fix what you find, then open a PR. Never push to `main` and never force-push. After opening a PR:

1. **Wait for the `actions` check and the review**, then pull. The check pushes an auto-format commit when needed. `UltralyticsAssistant` posts the opening review, except on PRs opened by bots or by that account. Every push runs the check, so a green check does not mean that a review you requested has arrived: look for the review itself.
2. **Handle every finding**, from `UltralyticsAssistant` and from people, suggestions included. Check each one against the code and the Core Principles first, since reviewers can be wrong:
   - **Accept:** fix it at its owner, everywhere it applies, push all fixes together, and reply with the commit.
   - **Reject:** reply with the evidence. Reject a finding whose fix would add code for a case that does not happen.
   - **Do not let fixes grow the PR.** Look first for the fix that deletes or changes code. When a round of fixes adds more code than it removes, ask whether the code that attracts the findings should exist at all.

   Reply in the finding's own thread and resolve it, or in the PR discussion if it has no thread. When you reject a person's finding, leave it for them to resolve. Silence is not an answer: the next review reads those replies.

3. **Request a new review** (`gh pr edit <number> --add-reviewer UltralyticsAssistant`) once your fixes are pushed, your replies are posted and the `actions` check for that push has finished, because a push does not start one. Then repeat from step 1. Skip it on that account's own PRs, when its last review left nothing blocking open on the live head, or when no commit or reply followed that review. Make **at most 3 requests per PR**, counting everyone's. Never flip code back and forth between findings: keep the version that fits the Core Principles and say why in the thread. Handle the last requested review like the others, then stop requesting. If a serious finding is still open, the approach is usually wrong: reconsider the change from principle 1, then rebuild it smaller or close it, and say why on the PR.
4. **Read the full diff once more** against the Core Principles, or have a fresh agent do it when the automated review failed or did not run. Call the PR ready, or merge it, only when it was reworked as the Core Principles require, that read is clean on the live head, checks pass, every finding is answered, and no serious finding or person's objection is open.
5. **Share the branch.** Bots and people push to it too: `git pull --rebase` before pushing, and never reset or revert commits you did not author.
6. **Clean up after the merge:** remove the PR's worktree and branch, and fast-forward local `main` if nobody is working in it.

## Rules the code does not show

- **Changing `__version__` publishes a release.** `publish.yml` tags, releases and uploads to PyPI on a push to `main` by the maintainer account it names. A bump that someone else merges waits and goes out with that account's next push, unless `main` is by then more than two patch versions ahead of PyPI, which needs a manual run. Use `MAJOR.MINOR.PATCH` without a suffix.
- **Keep the exact text `"opencv-python>=` and `name = "ultralytics"` in `pyproject.toml`.** `publish.yml`, CI and the Dockerfiles replace those strings to get the headless OpenCV build. If they no longer match, nothing fails and the wrong OpenCV is installed.
- **Keep export formats out of model heads.** Do not add `self.format` branches to `nn/modules/head.py`; a few remain and are not a pattern to copy. Put the behavior in `utils/export/` and bind it at export time.
- **Override hooks of the engine classes** in `engine/` for a task or model instead of copying a training, validation or prediction loop.
- **Use the arguments `quantize` and `nms`, never `half`, `int8` or `end2end`,** in code and docs. `end2end` is still a live model YAML key, model attribute and export metadata field. `nms=None` means external NMS, `True` embeds NMS in the export, and `False` uses the NMS-free head where there is one.
- **List tasks and modes in the order of `TASKS` and `MODES`** in `cfg/__init__.py`, in code, tables, navigation and prose. Ultralytics Platform uses the same order.
- **A new argument** also needs its `CFG_*_KEYS` set in `cfg/__init__.py`, or its type is never checked, and its row in `docs/macros/`.
- **A new export format** also needs an `EXPORT_ENVS` entry, a backend in `AutoBackend._BACKEND_MAP`, and its row in `docs/macros/export-table.md`.
- Do not add or edit license headers. The Ultralytics GitHub App adds them.

## Testing

```bash
# Same install as the CI Tests job; [dev] does not include ruff
uv pip install -e ".[dev,export-base,export-openvino]" ruff

# From an empty directory, with <repo> as the path of your worktree
YOLO_AUTOINSTALL=false pytest -n auto --dist=loadfile <repo>/tests --export-env base

# Markdown outside docs/; add --tab-width 4 for files in docs/
uvx --from ultralytics-actions@latest ultralytics-actions-prettier --print-width 120 --write <files>
```

- **Give pytest only paths in `tests/`.** `--doctest-modules` is always on, so a path in `ultralytics/` runs the package's docstring examples, which reset your Ultralytics settings, including the API key, and start training and downloads.
- **Run from an empty directory.** Even a single test ends by deleting `bus.jpg`, `yolo26n.onnx` and `yolo26n.torchscript` from the current directory and exported models from the weights directory.
- **Set `YOLO_AUTOINSTALL=false`,** as CI does. Otherwise an export can install or upgrade packages in your environment.
- **A passing export test does not mean correct output.** Most export at `imgsz=32` and check only that inference runs. Compare the exported model's results with PyTorch at a normal image size.
- **Export tests** use `isolated_model` or `isolated_model_path()`, because parallel workers otherwise overwrite each other's files. `--export-env` only selects tests. For a format outside `base`, build its environment with `.github/scripts/create-export-env.py --env <id>` (`--list` shows the ids).
- **New test assets** go in `tests/__init__.py` and `tests/cache_test_assets.py`, so CI caches them instead of downloading them in each run.
- **Green PR checks do not cover everything.** Slow tests, torch versions between the oldest and newest, AMD, Raspberry Pi, Jetson and Conda run only nightly or on request, and PRs from forks also skip the GPU tests. An organization member can start the full set by commenting `@ultralytics/run-all` on the PR. Changes only to `docs/` or Markdown skip `ci.yml`.
