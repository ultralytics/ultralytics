---
comments: true
description: Install the official Ultralytics Agent Skills in ChatGPT, Claude Code, Codex, Antigravity CLI, and other coding agents to guide YOLO training, tuning, inference, export, and Platform CLI tasks.
keywords: Ultralytics, YOLO, agent skills, ChatGPT, Claude Code, Codex, Cursor, Antigravity CLI, SKILL.md, training, inference, export, Platform CLI, ul cloud, Ask AI, AutoTrain
---

# Ultralytics Agent Skills

[Ultralytics Agent Skills](https://github.com/ultralytics/skills) give compatible [AI coding agents](https://www.ultralytics.com/glossary/agentic-coding) instructions and reference material for working with the `ultralytics` Python package, the `yolo` CLI, and [Ultralytics Platform](https://platform.ultralytics.com), including automation with `ul cloud`. They follow the open [Agent Skills](https://agentskills.io/) format and load when a relevant task is requested.

## How the Skills Work

The `yolo` router skill maps a request to the lifecycle stage it involves, and each stage skill covers both routes: the fastest path in Ultralytics Platform, then the local Python and CLI workflow. Version-sensitive facts such as weight names, training arguments, and export formats live in catalogs grounded against a pinned `ultralytics` release, and every skill tells the agent to trust the installed package (`yolo checks`, `yolo cfg`, and error messages) when they differ. The `platform-cli` skill instead defers to the installed `ul` CLI help and the live [Platform API](../platform/api/index.md). Platform's own [Ask AI](../platform/train/autotrain.md) uses the same `platform-cli` skill.

## Available Skills

The repository contains one router, six lifecycle skills, and one Platform CLI skill:

| Skill            | Use for                                                                                                                               |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `yolo`           | Core Python and CLI usage, Platform workflows, and routing to the other skills                                                        |
| `yolo-models`    | Selecting model families, sizes, tasks, and weights                                                                                   |
| `yolo-datasets`  | Preparing, converting, validating, and troubleshooting [datasets](../datasets/index.md)                                               |
| `yolo-training`  | [Training](../modes/train.md), validation, resumes, multi-GPU use, and troubleshooting                                                |
| `yolo-tuning`    | [Hyperparameter tuning](../guides/hyperparameter-tuning.md) and experiment improvement                                                |
| `yolo-inference` | [Prediction](../modes/predict.md), results, [tracking](../modes/track.md), and Solutions                                              |
| `yolo-export`    | [Export](../modes/export.md), quantization, deployment formats, and [benchmarking](../modes/benchmark.md)                             |
| `platform-cli`   | Automating [Ultralytics Platform](../platform/index.md) with `ul cloud`: resources, uploads, cloud training, exports, and deployments |

## Skills and the MCP Server

Claude and ChatGPT list Ultralytics twice. The two entries do different jobs and work on their own or together:

| Listing              | What it does                                                                                                            | Account                             | Claude                                                                                                                           | ChatGPT                                                                                |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| **Ultralytics YOLO** | The skills on this page: guidance for YOLO code, the `yolo` CLI, and Platform workflows                                 | API key only for running `ul cloud` | [Plugin](https://claude.ai/customize/plugins/id/3966d8c7-1a2b-4b66-84ea-b278977cbfe6%40anthropic-plugin-directory?via=directory) | [Plugin](https://chatgpt.com/plugins/plugins_6ac51f0691748191b2d31e8c84d99c62)         |
| **Ultralytics**      | The [MCP server](../platform/mcp.md): tools that manage datasets, train, export, and deploy in your Ultralytics account | Sign in to your Ultralytics account | [Connector](https://claude.ai/directory/ultralytics)                                                                             | [Plugin](https://chatgpt.com/plugins/plugin_asdk_app_6b161c4bb8888191b55172570e3b5203) |

For help writing a training script or choosing a model, install **Ultralytics YOLO**. To compare real runs in your account, [connect the **Ultralytics** MCP server](../platform/mcp.md#connect) and grant **View**. If your agent runs `ul cloud` in a terminal, [sign in to the CLI](#connect-the-platform-cli) separately.

## Installation

=== "ChatGPT"

    On web, desktop, or mobile, open [Ultralytics YOLO](https://chatgpt.com/plugins/plugins_6ac51f0691748191b2d31e8c84d99c62) in the plugin directory, or search for it under **Plugins**.

=== "Claude"

    On web, desktop, or mobile, open [Ultralytics YOLO](https://claude.ai/customize/plugins/id/3966d8c7-1a2b-4b66-84ea-b278977cbfe6%40anthropic-plugin-directory?via=directory) in the plugin directory and select **Add**.

=== "Claude Code"

    ```bash
    claude plugin install ultralytics-yolo@anthropic-plugin-directory
    ```

    To update, run `claude plugin update ultralytics-yolo@anthropic-plugin-directory` and restart Claude Code.

=== "Codex"

    ```bash
    codex plugin marketplace add ultralytics/skills
    codex plugin add yolo@ultralytics
    ```

    Restart Codex after installation. To update, run `codex plugin marketplace upgrade ultralytics`, reinstall the plugin, and restart.

=== "Antigravity CLI"

    ```bash
    agy plugin install https://github.com/ultralytics/skills/tree/main/plugins/yolo
    ```

    To update, run the same command again; it replaces the installed copy.

=== "Other agents"

    Install all eight skills with the [skills CLI](https://www.skills.sh/):

    ```bash
    npx skills add ultralytics/skills
    ```

    Use `--skill yolo-training` to install one skill or `-g` for a global installation.

Each version of the plugin is published as a [GitHub release](https://github.com/ultralytics/skills/releases) with release notes.

### Connect the Platform CLI

Use Python 3.11+ in the terminal that launches the agent. Create a [Platform API key](../platform/account/api-keys.md) and keep it out of chat. Choose how you want the CLI to read it.

=== "Save a key"

    Install the full package to use `ul login`. It shares the key saved by [`yolo login`](../platform/account/api-keys.md#yolo-cli). Run `ul logout` to remove the saved key.

    ```bash
    pip install -U ultralytics
    ul login YOUR_API_KEY
    ul cloud account summary
    ```

=== "Current session"

    The standalone [Python SDK](../platform/api/index.md#python-sdk) supports `ul cloud` with an environment variable. It takes precedence over a saved key. For PowerShell and Command Prompt, see [environment variables](../platform/account/api-keys.md#environment-variable).

    ```bash
    pip install -U ultralytics-platform
    export ULTRALYTICS_API_KEY="YOUR_API_KEY"
    ul cloud account summary
    ```

!!! tip "`ul` is not recognized"

    This is common on Windows. Replace the word `ul` with `python -m ultralytics_platform.cli` and keep the rest of the command. If that prints `No module named 'ultralytics_platform'`, your `python` is older than 3.11 or doesn't have the package. On Windows, run `py -0p` to list your Python versions, then use one that is 3.11 or newer in place of `3.12` in every step:

    ```powershell
    py -3.12 -m pip install -U ultralytics
    py -3.12 -m ultralytics_platform.cli login YOUR_API_KEY
    py -3.12 -m ultralytics_platform.cli cloud account summary
    ```

Check the username in the response before running commands. For a team project, give the agent the project URL so it can select the right [workspace](../platform/account/teams.md).

## Example Prompts

Once installed, ask the agent naturally. The `yolo` router selects the relevant guidance:

| Goal              | Example prompt                                                                          |
| ----------------- | --------------------------------------------------------------------------------------- |
| Try YOLO          | "Run YOLO on a sample image and show me what it detects."                               |
| Train             | "Turn my images into a custom YOLO model, labeled and trained in Ultralytics Platform." |
| Improve           | "My model's mAP plateaued. Diagnose the run and propose the next experiment."           |
| Deploy            | "Export my trained YOLO model to TensorRT with INT8 quantization and benchmark it."     |
| Analyze video     | "Count the cars crossing a line in traffic.mp4 and save the annotated video."           |
| Automate Platform | "Check my PPE dataset splits and estimate training cost without starting a run."        |

See the [`ultralytics/skills` repository](https://github.com/ultralytics/skills) for current installation commands, source files, updates, and issue reporting.

## FAQ

### What are Ultralytics Agent Skills?

They are reusable [agent skills](https://www.ultralytics.com/glossary/agent-skills): instructions and reference material that help AI coding agents work with Ultralytics Platform, the `ultralytics` Python package, the `yolo` CLI, and the `ul` Platform CLI.

### Which agents can use these skills?

The plugin is listed in the ChatGPT and Claude plugin directories, and the repository provides plugins for Claude Code, Codex, and Antigravity CLI. Cursor and other agents that read the open [Agent Skills](https://agentskills.io/) format can install the skill folders directly or through the skills CLI.

### Which skill should I install?

Install the complete plugin for automatic routing across the computer vision lifecycle and Platform CLI operations. To install one skill with the skills CLI, pass its name with `--skill`, such as `--skill yolo-training` or `--skill platform-cli`.

### Why can my assistant explain a command but not see my datasets?

The skills provide instructions. For account access, check which route the assistant is using. With [MCP](../platform/mcp.md#troubleshooting), ask which account is connected. With the CLI, run `ul cloud account summary` in the agent's terminal. If you copied a skill manually, keep its whole directory together so the agent can read companion files such as `platform-cli/workflows.md`.

### Do the skills run code or send data?

The plugin itself contains only instructions, so nothing runs when it loads. Commands your agent runs from the skills can download packages, weights, and datasets, and `ul cloud` commands upload the files you pass them to Ultralytics Platform with your API key. The `ultralytics` package also sends anonymous usage analytics, which `yolo settings sync=False` turns off.

### Do the skills replace the Ultralytics documentation?

No. The skills guide an agent toward the relevant workflow, but the installed package and current Ultralytics documentation remain authoritative when behavior or supported options differ.

### How do I report incorrect guidance?

Open a [bug report](https://github.com/ultralytics/skills/issues/new/choose) in the `ultralytics/skills` repository with the prompt you used, the guidance the agent gave, and what should have happened.
