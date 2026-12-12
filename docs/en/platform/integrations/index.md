---
plans: [free, pro, enterprise]
title: "Connect Storage and Tools to Ultralytics Platform"
comments: true
description: Connect AI assistants and Slack to Ultralytics Platform, import W&B models and Roboflow, Label Studio, and other datasets, and use cloud storage or Enterprise On Premise compute.
keywords: Ultralytics Platform, integrations, MCP, AI assistants, Weights & Biases, W&B, model import, Slack, alerts, data import, Roboflow, Labelbox, LabelMe, CVAT, Label Studio, cloud storage, GCS, Amazon S3, Azure Blob Storage, On Premise, dataset migration, YOLO, computer vision
---

# Integrations

[Browse integrations](#available-integrations) in [Ultralytics Platform](https://platform.ultralytics.com) to import data, connect cloud storage, or send job updates to [Slack](slack.md). To give an assistant workspace access, [connect with MCP](../mcp.md). Check [plans and permissions](#plans-and-permissions) before setup.

![Ultralytics Platform Settings Integrations Tab](https://cdn.ul.run/i/1384c1cf51578679a5b5fe042bdf9979.avif)<!-- screenshot -->

## Accessing Integrations

For [AI assistants](../mcp.md#connect), start the connection in the app you want to use. Review or revoke its access in **Settings > Integrations > AI assistants**.

For other services, start in Platform.

1. Go to **Settings > Integrations**
2. Pick a service from the list on the left or type its name in the search box
3. Follow the connection prompts

W&B, Roboflow, Label Studio, and CVAT imports start with a preview so you can select what will be transferred and check your
[storage](../account/billing.md). Labelbox and LabelMe need no connection at all — upload the
exported dataset and Platform reads it directly. Cloud storage connections verify list and read access on every
selected bucket, and check whether each one can also be written to, before anything is saved.

## Available Integrations

| Integration                                         | Category       | What it does                                                                                  |
| --------------------------------------------------- | -------------- | --------------------------------------------------------------------------------------------- |
| [**On Premise**](on-premise.md)                     | Infrastructure | Indexes and trains on datasets that never leave your own computer                             |
| [**Amazon S3**](amazon-s3.md)                       | Infrastructure | Indexes datasets in place from your S3 buckets                                                |
| [**Google Cloud Storage**](google-cloud-storage.md) | Infrastructure | Indexes datasets in place from your GCS buckets                                               |
| [**Azure Blob Storage**](azure-blob-storage.md)     | Infrastructure | Indexes datasets in place from your blob containers                                           |
| [**AI assistants**](../mcp.md)                      | Access         | Review permissions or disconnect an app that uses your account through MCP                    |
| [**Slack**](slack.md)                               | Notifications  | Posts selected training, auto-annotation, export, and deployment results to one Slack channel |
| [**Weights & Biases**](weights-biases.md)           | Imports        | Imports YOLO checkpoints and available training results from selected W&B projects            |
| [**Roboflow**](roboflow.md)                         | Imports        | Imports the datasets you select from a Roboflow workspace using an API key                    |
| [**Labelbox**](labelbox.md)                         | Imports        | Reads Labelbox NDJSON exports as datasets                                                     |
| [**LabelMe**](labelme.md)                           | Imports        | Reads zipped LabelMe JSON annotations as detection or segmentation datasets                   |
| [**CVAT**](cvat.md)                                 | Imports        | Imports the projects and tasks you select from CVAT Online using an access token              |
| [**Label Studio**](label-studio.md)                 | Imports        | Imports the projects you select from hosted Label Studio using an access token                |

## Plans and Permissions

AI assistants, imports, and Slack alerts are available on all plans. Google Cloud Storage, Amazon S3, and Azure Blob Storage
connections require a [Pro or Enterprise plan](../account/billing.md#plans), and On Premise requires an active
Enterprise plan.

Connecting, changing, or disconnecting cloud storage and Slack requires the workspace admin or owner
[role](../account/teams.md#roles-and-permissions). Importing models or datasets and connecting an On Premise host require the
editor role.

## AI Features

Each cloud storage connection has an **AI features** switch, on by default. While it's on, Ultralytics GPUs and AI model providers may use that connection's images for smart annotation, auto-annotation, similar-image search, clustering, cloud training, and image generation, which also needs a bucket with write access. Turn it off to keep images off Ultralytics GPUs and AI model providers; manual annotation, sharing, and local training keep working. On Premise images never leave your host, so these features are unavailable there. See [Amazon S3](amazon-s3.md#ai-features), [Google Cloud Storage](google-cloud-storage.md#ai-features), or [Azure Blob Storage](azure-blob-storage.md#ai-features) for details.

## FAQ

### Which integrations need a connection and which work from an upload?

On Premise, Amazon S3, Google Cloud Storage, Azure Blob Storage, and Slack are live connections managed from **Settings > Integrations**. W&B and Roboflow imports use an API key and Label Studio and CVAT imports an access token, which is saved in [**Settings > API Keys**](../account/api-keys.md#provider-keys-for-agents-and-annotation) when the workspace owner connects with it. Labelbox and LabelMe need no connection at all: export from the tool and upload the file as a new dataset, as you can with an export from [self-hosted Label Studio](label-studio.md#import-from-self-hosted-label-studio) or [self-hosted CVAT](cvat.md#import-from-self-hosted-cvat).

### Do cloud storage datasets count against my Platform storage?

No. Cloud storage and On Premise datasets are indexed in place, so the images are streamed on demand and do not consume your [storage quota](../account/billing.md). Only labels, classes, and annotations are stored in Platform.

### Which plan do I need?

All plans support AI assistants, imports, and Slack alerts. [Paid actions](../mcp.md#permissions) such as training use workspace credits. Cloud storage requires Pro or Enterprise. On Premise requires Enterprise. See [Plans and Permissions](#plans-and-permissions) for the required workspace roles.

### Can I disconnect an integration without losing my datasets?

Yes. Disconnecting cloud storage or On Premise deletes the stored credentials but keeps the datasets, classes, labels, and annotations in your workspace. Their images become available again when you reconnect the same storage account or host.
