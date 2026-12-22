---
plans: [free, pro, enterprise]
comments: true
description: AutoTrain on Ultralytics Platform uses Ask AI or your own coding agent to train YOLO models, compare experiments, and export or deploy the best one.
keywords: Ultralytics Platform, AutoTrain, Ask AI, Platform CLI, ul cloud, agent skills, Claude Code, Codex, Antigravity CLI
---

# AutoTrain with Ask AI

**[AutoTrain](https://www.ultralytics.com/blog/introducing-ultralytics-autotrain-simplify-vision-ai-model-training) uses Ask AI to help you train, compare, and improve models through a conversation.** Start with a baseline, review its results, and ask for the next experiment. Ask AI can also find datasets, annotate images, export models, and deploy them.

Sign in to [Ultralytics Platform](https://platform.ultralytics.com), open your dataset or project, and click **Ask AI**.

Ask AI acts with your signed-in account, so Platform actions need no API key. Include the project or dataset link when working with a team workspace.

![Ultralytics Platform PPE detection dataset with Ask AI reviewing classes, annotations, and training readiness](https://cdn.ul.run/i/94b13a80c2fb15e32ca6044d0ebe1d37.avif)

## Prompts to Try

Include your target metric, model, epoch limit, and number of experiments in the request. For comparable results, keep the dataset, splits, and random seed fixed while changing one setting at a time. Cloud runs use your [training credits](cloud-training.md#billing).

Open the relevant dataset or project and ask:

| Goal                  | Example prompt                                                                                                                     |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Start a project       | Create a private project called "Wildlife Lab". Find and clone a wildlife detection dataset, then prepare a baseline training run. |
| Compare resolutions   | Train three models on this dataset at image sizes 640, 800, and 960. Keep all other settings and dataset splits fixed.             |
| Explore a dataset     | Find container ships, shipping containers, and cranes in xView. Is it a good starting point for port logistics?                    |
| Create a baseline     | Train YOLO26n on this dataset and name the run "xview-baseline".                                                                   |
| Compare models        | Compare the completed models by validation mAP<sub>50-95</sub>. Explain the differences and propose the next experiment.           |
| Deploy a model        | Deploy the completed model with the best validation mAP in this project. Give me its endpoint URL and status.                      |
| Auto-annotate         | Use my best compatible model to annotate unlabeled images in this dataset. Preserve existing annotations.                          |
| Review classification | Which model has the best classification accuracy? Which breeds remain confusing, and what should we try next?                      |
| Export a model        | Export this model to ONNX and give me the download link when it's ready.                                                           |

![Ultralytics Platform logistics project with Ask AI comparing completed detection models and explaining validation differences](https://cdn.ul.run/i/33d99ff9fa815aa7ac82af74cdef637f.avif)

## Connect an Assistant with MCP

To use the prompts above in Claude, ChatGPT, or another MCP client, [connect the Ultralytics MCP server](../mcp.md#connect). Sign in with Ultralytics Platform and grant **View** to compare runs. Starting cloud training also requires **Train and deploy**.

## Use Your Own Coding Agent

Ask AI uses the [Platform CLI](https://github.com/ultralytics/sdk), `ul cloud`, and its companion [platform-cli skill](https://github.com/ultralytics/skills). You can use the same commands from Claude Code, Codex, Antigravity CLI, or another compatible [coding agent](https://www.ultralytics.com/glossary/agentic-coding).

### Sign in to the Platform CLI

Install the CLI in your agent’s Python 3.11+ environment. In that terminal, replace `YOUR_API_KEY` with a [Platform API key](../account/api-keys.md) and verify the account. Keep the key out of chat.

```bash
pip install -U ultralytics
ul login YOUR_API_KEY
ul cloud account summary
```

For the standalone SDK or a session-only key, see [Connect the Platform CLI](../../integrations/agent-skills.md#connect-the-platform-cli).

### Add the Skill

Follow the [Agent Skills installation guide](../../integrations/agent-skills.md#installation) for Claude Code, Codex, or Antigravity CLI. To install only the Platform skill with the skills CLI, run:

```bash
npx skills add ultralytics/skills --skill platform-cli
```

Ask your agent to list the models in a project you specify by URL and compare their validation metrics before starting another run.

### Run Commands Directly

Use the project and model slugs from their URLs. The commands below target your personal workspace. Add `owner=TEAM` for a team workspace you belong to.

```bash
ul cloud datasets list
ul cloud models list project=license-plate
ul cloud models training project=license-plate model=baseline
ul cloud training start --help
```

Use `ul cloud --help` to discover commands and `ul cloud <resource> <operation> --help` for their arguments. See the [Platform API reference](../api/index.md) for more details.
