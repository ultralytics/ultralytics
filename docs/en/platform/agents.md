---
plans: [free, pro, enterprise]
comments: true
title: Agents - Visual Workflows
description: Build Ultralytics Platform workflows with YOLO26. Filter images by annotation, route detections through True and False branches, and collect images for review.
keywords: Ultralytics Platform, Agents, workflows, YOLO26, VLM, confidence filtering, datasets, Slack, webhook
---

# Agents

[Agents](https://platform.ultralytics.com/agents) connects images, models, conditions, and actions in a [visual workflow](https://www.ultralytics.com/blog/introducing-ultralytics-agents-build-visual-ai-workflows-faster). Use YOLO to decide which images need a closer look, ask a [language model](https://www.ultralytics.com/glossary/large-language-model-llm) to explain them, or collect selected images in a dataset for review.

Agents is available in personal and team workspaces.

## Run Your First Workflow

1. Open **Agents** in the [Ultralytics Platform](https://platform.ultralytics.com/agents) sidebar. On your first visit, **Person detection** opens with a [COCO8](../datasets/detect/coco8.md) photo already selected. If you have a draft open, save it before choosing **⋯ > New workflow**.
2. Keep **Shared trial · 60 seconds** selected and click **Run**. [YOLO26n](https://platform.ultralytics.com/ultralytics/yolo26/yolo26n) runs on the sample without an upload or an external provider key.
3. Select **Output** to compare the photo with the predictions. On the sample, look for a person and an umbrella. Expand **Raw output** to inspect the detection data.
4. Select **Input image** to try your own photo or choose an image from a dataset. Run again. If YOLO finds no people, select **Detect people** to inspect the predictions. The **Person detected** Gate sends that image to **False**, which has no connected block in this template.

The same workflow can check a construction photo for people. Select the Gate to inspect or change the condition.

![Ultralytics Platform Agents Person detection workflow with True and False Gate branches](https://cdn.ul.run/i/b5bbad1b567d3103d20f7ef1174d1522.avif)<!-- screenshot -->

You can run a draft before saving it. Click **Save** to name the workflow, or choose **⋯ > Python** to view the generated code.

## Start with a Template

Click **Add block > Templates**, choose a workflow, then click **Load Template**. Save any edits you want to keep before replacing the canvas.

| Template                         | What it does                                                                   |
| -------------------------------- | ------------------------------------------------------------------------------ |
| **Person detection**             | Shows YOLO26n predictions when the image contains a person.                    |
| **YOLO → LLM Monitor**           | Asks a language model to describe the scene when YOLO detects a person.        |
| **Collect Uncertain Detections** | Sends images with detections in a confidence range to a review dataset.        |
| **Find Missing Annotations**     | Checks unannotated training images for people and collects matches for review. |
| **Capture and Alert**            | Saves a matching image to a dataset and sends a Slack message.                 |

![Ultralytics Platform Agents template picker with five workflows including Find Missing Annotations](https://cdn.ul.run/i/a167b2942a01f3c19a81ecdd57a6ed1e.avif)<!-- screenshot -->

For **YOLO → LLM Monitor**, open **Describe the scene** to change the model or prompt. The workspace owner must [add the provider key](account/api-keys.md#provider-keys-for-agents-and-annotation) for the selected model. The monitor analyzes the input each time you click **Run**.

## Test Part of a Workflow

Select a block and click **Run to here**, or right-click it and choose **Run to here**. Platform runs that block and its inputs, skipping other branches and later steps. For example, run to **Person detected** to check how many images match before configuring a destination dataset or Slack.

!!! warning "Actions on the selected path still run"

    **Run to here** can copy images, call a paid provider, or send messages if those blocks are on the selected path. To check a condition without triggering its actions, select the Gate itself.

## Choose Where to Run

The execution selector next to **Run** chooses the hardware for the workflow.

| Choice                            | Use it for                                          | Limits and pricing                                                                                                                                         |
| --------------------------------- | --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Shared trial · 60 seconds**     | Trying a small workflow                             | Up to 60 seconds, 20 total input images of up to 4 megapixels each, and 20 model/provider calls; one local YOLO model, using an official YOLO26 nano model |
| **Existing dedicated deployment** | Larger datasets, longer runs, or other local models | Uses that deployment's existing hardware and pricing, including an eligible free dedicated deployment; no overall workflow duration or image-count cap     |
| **New deployment…**               | Creating dedicated hardware from the builder        | Opens the existing deployment creation and pricing dialog; choose resources and wait until the deployment is ready                                         |

Shared trials allow three runs per minute; runs on a dedicated deployment have no rate limit. Platform runs support up to 20 blocks. Model/provider calls include YOLO, VLM, and LLM blocks, deployment predictions, and Slack and Webhook actions; branching can increase the number of calls per input image.

Dedicated runs continue in checkpointed requests on the selected deployment. Closing or reloading the browser does not stop a run. Existing deployment limits and provider limits still apply, and language-model usage is billed by the provider associated with your key. See [deployment pricing](deploy/endpoints.md) for hardware options.

A **Deployment** block selects the endpoint used for a prediction step. The execution selector chooses where the workflow itself runs. You can choose the same dedicated deployment for both.

## Configure Blocks

| Block                                      | Purpose                                                                                                          |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| **Image**                                  | Upload an image or a video sampled into up to 10 frames by default, or select one image from an uploaded dataset |
| **Dataset** without an incoming connection | Filter a split by annotation status or class before applying an image limit                                      |
| **YOLO**                                   | Run an official model or a trained model from the workspace                                                      |
| **Deployment**                             | Predict through an existing ready Platform deployment                                                            |
| **LLM**                                    | Send the image and upstream context to the selected language model, using your provider key                      |
| **VLM**                                    | Find the objects you name with Ultralytics VLM, without training a model or adding a provider key                |
| **Gate**                                   | Control downstream execution with a condition or cadence                                                         |
| **Dataset** with an incoming connection    | Copy images and optionally their existing annotations into another dataset                                       |
| **Slack**                                  | Send a message to the workspace's connected Slack channel                                                        |
| **Webhook**                                | `POST` a JSON body to an HTTPS endpoint                                                                          |
| **Export**                                 | Export a model using Platform's existing export workflow                                                         |
| **Output**                                 | Display the upstream result                                                                                      |

Select a block to edit its settings. A Gate routes each input through **True** when the condition matches and **False** otherwise. Click **+** beside an unconnected output to add a block. To send a Slack alert and collect the same image, drag a second connection from the same output to the other action. An unconnected output ends that path.

### Find Objects by Name

Use the **VLM** block to detect objects that no YOLO model in your workspace is trained on. Choose [Ultralytics VLM1](data/annotation.md#ultralytics-vlm1) 2B or 4B and enter the **Classes to find**, separated by commas, such as `forklift, safety vest`. The block returns labeled boxes that you can view in an **Output** or count in a **Gate**. A block takes 1 to 200 class names of up to 100 characters each.

VLM detections have no confidence scores, so a Gate that reads a VLM block measures the detection count.

### Filter Detections with a Condition

Use the same **Gate** block for detection counts and [confidence](https://www.ultralytics.com/glossary/confidence) filters. Choose the upstream result, any class or a specific class, and a comparison. For example:

- **Person count ≥ 1**: continue when at least one person is detected.
- **Confidence between 0.25 and 0.5**: continue when at least one matching detection falls within that inclusive range.
- **A specific class in a confidence range**: collect uncertain detections for that class only.

Confidence filters examine individual detections. An image with scores of `0.3` and `0.9` passes a `0.25–0.5` range because one detection matches. Images with no detections do not pass a confidence condition. Set the prediction model's confidence cutoff low enough to retain the detections you want to evaluate.

To collect these matches for [human-in-the-loop review](https://www.ultralytics.com/glossary/human-in-the-loop-hitl), load **Collect Uncertain Detections**, choose a source split, select a ready deployment, and set a review dataset.

### Collect Images for Review

To find images that might need a person annotation, load **Find Missing Annotations**.

1. Select **Unannotated images**, choose a hosted dataset and split, and leave **Include images** set to **Unannotated**. The template checks up to 10 training images by default.
2. Select **Person detected** and click **Run to here**. Check the **True** and **False** counts. Open **Detect people** to inspect the last prediction.
3. Select **Review dataset** and choose a different dataset you can edit. [Create a dataset](data/datasets.md) first if needed. Leave **Copy** set to **Images only**.
4. Click **Run**, then open the destination in the [annotation editor](data/annotation.md) to review and label the matches. YOLO predictions help select images but do not become annotations.

![Ultralytics Platform Agents Dataset block filtering Construction PPE images by annotation](https://cdn.ul.run/i/ce27fbacb3c5450a3070db78b408611d.avif)<!-- screenshot -->

**Include images** filters the source split before **Maximum images** applies. Set the limit to `0` to process all matches within the execution limits. Choose all images, annotated or unannotated images, or a specific class. Depth datasets use **Paired** and **Unpaired**. A class filter checks existing annotations, while a Gate checks model predictions.

For example, to find missed detections, select validation images annotated as `person` and set a Gate for a person count of `0`. Connect **True** to a review dataset and choose **Selected class only** to keep the person annotations for comparison.

| Copy                      | What the destination receives                                                                        |
| ------------------------- | ---------------------------------------------------------------------------------------------------- |
| **Images only** (default) | Unlabeled images in the `train` split.                                                               |
| **All annotations**       | Images with their existing annotations and original split.                                           |
| **Selected class only**   | Images with annotations for the class selected on the source Dataset block and their original split. |

Collection requires hosted datasets. Local uploads and connected cloud or on-premise datasets are ineligible. To copy annotations, use compatible workspace datasets you can edit. Official examples support **Images only**. Existing images are skipped, and storage quotas apply.

### Send Conditional Slack Alerts

[Connect Slack](integrations/slack.md) in **Settings > Integrations**, then connect a condition to a **Slack** block. Enter the message and use `{output}` to include the upstream result. **Capture and Alert** also connects that same condition to a dataset, so a matching image is collected and a message is sent to the connected channel.

Workflow Slack messages are configured in the block. They are separate from the training, export, and deployment notification choices in Settings.

### Send Webhooks

A **Webhook** block sends one `POST` per result with `Content-Type: application/json` to a public HTTPS URL, so any service that accepts a JSON request can receive the outcome of a condition. Enter the destination URL and a JSON body of up to 10,000 characters with `{output}` inside a string, where it is replaced with the upstream result; the block is terminal and accepts no outgoing connection. Redirects are not followed, the connection times out after 5 seconds, and a non-2xx response fails the block.

## Follow Progress and Stop a Run

Follow the highlighted path and the item counts on each connection. A green check marks a completed block. Select a Gate to compare **True** and **False** counts, or open **Run history** to inspect an earlier run. **Partial run** identifies a run started with **Run to here**.

After a run, the time below each block includes all images it processed. **Slowest** marks the block with the most execution time. For YOLO, VLM, and Deployment predictions, the inspector shows the last image, its inference time, and up to 30 predictions. Class counts include all detections. An **Output** connected directly or through a Gate shows the last prediction that reached it.

Reloading the page restores run progress and the selected execution deployment. Local uploads must be selected again for a new run. Click **Stop** to cancel an active run. Cancellation waits for the executing block to reach a cancellation point. Stopping or deleting its execution deployment also cancels the workflow.

## Manage Agents with the API

The [Agents API](api/index.md#agents-api) lists, saves, and deletes agents from code, and the Python SDK exposes it as
`client.agents` in `ultralytics-platform>=0.1.74`. A save returns the same block errors the canvas shows. Runs still
start from the canvas: open a saved agent at `https://platform.ultralytics.com/agents?workflow={id}` and click **Run**.

## Troubleshooting

- **The run exceeds the shared trial limits:** select a dedicated deployment, including an eligible free deployment, or reduce the image resolution, input count, and model/provider calls.
- **The execution deployment shows Preparing… or Unavailable:** **Run** stays disabled until the selected deployment is ready. A new deployment shows **Preparing…** until it is ready, so wait for it. A deployment that is stopped, failed, deleted, or renamed shows **Unavailable**: start a stopped one from [Deployments](deploy/index.md), or pick **Shared trial · 60 seconds** or another ready deployment in the execution selector next to **Run**.
- **The run fails with "This deployment is too old for VLM blocks":** the deployment selected next to **Run** predates the VLM block. Select a newer deployment there or [create one](deploy/endpoints.md#create-endpoint).
- **A provider key is missing:** [connect the selected provider](account/api-keys.md#provider-keys-for-agents-and-annotation) in **Settings > API Keys**. In a team workspace, ask the workspace owner to add or replace the key.
- **No images reach the destination:** check the source split and **Include images**, then compare the Gate counts with the branch connected to the destination.
- **Collected images have no labels:** check **Copy** on the destination. **Images only** drops labels. To keep existing labels, choose **All annotations** or **Selected class only**.
