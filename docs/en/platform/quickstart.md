---
plans: [free, pro, enterprise]
comments: true
description: Ultralytics Platform quickstart. Sign up with up to $25 in free credits and an optional promo or referral code, then upload a dataset, train a YOLO model on cloud GPUs, test it in the browser, and deploy an endpoint.
keywords: Ultralytics Platform, Quickstart, sign up, free credits, promo code, referral code, YOLO models, dataset upload, model training, cloud deployment, machine learning
---

# Ultralytics Platform Quickstart

[Ultralytics Platform](https://platform.ultralytics.com) provides a guided workflow to upload datasets, train new YOLO models from pretrained weights, test completed models in the browser, and configure dedicated inference endpoints.

<p align="center">
  <br>
  <iframe loading="lazy" width="720" height="405" src="https://www.youtube.com/embed/VGa3HMUWQSM"
    title="YouTube video player" frameborder="0"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <br>
  <strong>Watch:</strong> Get Started with Ultralytics Platform - QuickStart
</p>

The following interactive diagram outlines the four primary stages of the Ultralytics Platform workflow. Click any stage to jump to its instructions.

```mermaid
flowchart TD
    A([Sign up]) --> B[Prepare data]
    B --> C[Train]
    C --> D([Deploy])

    click A "#get-started"
    click B "#upload-your-first-dataset"
    click C "#train-your-first-model"
    click D "#deploy-to-production"
```

## Get Started

You can sign up and log in with a Google or GitHub account, or with your email address. An email sign-up asks for a code
sent to that address. A Google or GitHub sign-up needs an email address the provider has already verified. If it
reports yours as unverified, Platform creates no account and asks you to verify the email with that provider, for
example in your GitHub email settings, then try again.

![Ultralytics Platform Signup](https://cdn.ul.run/i/platform-signup.avif)

### Region Selection

During onboarding, you select your data region. The Platform measures latency to each region from your browser, shows
it live next to each option, and preselects the closest one. This choice determines where your datasets, models, and
managed training data are stored. Dedicated endpoint regions are selected separately when you deploy a model.

![Ultralytics Platform onboarding screen with the Data region menu open on Americas, Europe, Middle East & Africa, and Asia Pacific, each with its measured latency and the closest marked Recommended](https://cdn.ul.run/i/platform-onboarding-data-region-menu.avif)

{% include "macros/platform-data-regions.md" %}

!!! warning "Choose Your Region Carefully"

    Your data region is set during onboarding and cannot be changed yourself afterward, so choose the region closest to you or your users for best performance. If you need to move regions later, contact support to request a change.

### Free Credits

Every new account receives free credits for cloud GPU training:

| Email Type             | Sign-up Credits | How to Qualify                         |
| ---------------------- | --------------- | -------------------------------------- |
| **Work/Company Email** | **$25.00**      | Use your company domain (@company.com) |
| **Personal Email**     | **$5.00**       | Gmail, Yahoo, Outlook, etc.            |

!!! tip "Maximize Your Credits"

    Sign up with a work email to receive $25 in credits. If you signed up with a personal email, you can change your account email to a work email later to unlock the additional $20 in credits.

### Complete Your Profile

Onboarding is a single screen. Use the language menu above the form, or in the header once you are signed in, to show Platform in English, Chinese, Spanish, Korean, Japanese, Russian, German, French, Portuguese, Italian, Turkish, Vietnamese, or Arabic:

- **Display name** and **username** - Both arrive filled in from your account. The username is your profile URL and is permanent
- **Data region** - US, EU, or AP, with the closest one preselected and a live latency reading for each
- **Company** and **primary use case** - Optional
- **Promo or referral code** - Optional. Select **Have a promo or referral code?** to enter one; a valid promo code shows the credits it adds at signup, a valid referral code shows the $10 in bonus credits that unlocks after $20 in top-ups, and a Platform link that carries a code opens the field already filled in. Skipped a promo code? [Redeem it](account/billing.md#redeem-a-promo-code) later in Billing, unless you entered a referral code here, since each account redeems one code; referral codes work only here

Select **Get started** to finish signup and claim your welcome credits.

![Ultralytics Platform onboarding screen filled in with display name, username, data region, company, and primary use case above the Get started button](https://cdn.ul.run/i/platform-onboarding-form.avif)

??? tip "Update Later"

    You can update your profile anytime from [Settings](account/settings.md), including your display name, bio, and social links. Your username cannot be changed after signup. The data region has no self-service change; contact support to request a move.

## Home Dashboard

After signing in, you will be directed to the Home page of Ultralytics Platform, which shows your workspace stats, datasets, projects, storage, and recent activity on cards you can [rearrange or hide](#customize-the-home-page). A strip across the top of Platform announces what's new, currently [Ultralytics VLM](data/annotation.md#ultralytics-vlm1), and stays hidden in that browser once you close it.

![Ultralytics Platform Home Dashboard Welcome Card](https://cdn.ul.run/i/platform-home-dashboard-welcome-card.avif)

### Sidebar Navigation

The sidebar provides access to all Platform sections:

| Section     | Item        | Description                                                                           |
| ----------- | ----------- | ------------------------------------------------------------------------------------- |
| **Top**     | Search      | Quick search across all your resources (Cmd+K)                                        |
|             | Home        | Dashboard with quick actions and recent activity                                      |
|             | Explore     | Discover public datasets, images, projects, and models                                |
|             | Agents      | Build visual [Agents](agents.md) workflows with YOLO, language models, and conditions |
| **Content** | Annotate    | Your datasets, with a `+` shortcut to create one                                      |
|             | Train       | Your projects containing trained models                                               |
|             | Deployments | Your deployments, each opening its deployment page, with a `+` shortcut to create one |
| **Footer**  | Help        | Guides, community links, and the in-app feedback form                                 |
|             | Settings    | Account, billing, teams, and preferences                                              |
|             | Account     | Profile menu with workspace switcher, activity, and **Log out**                       |

Each content section lists your five most recent items with a link to the rest. Hovering an item reveals a delete action
that moves it to [Trash](account/trash.md), except deployments, which are deleted permanently after confirmation; Trash
itself is reached from search (`Cmd+K`) or by opening `platform.ultralytics.com/trash`.

!!! note "Browsing Signed Out"

    Without an account the same sidebar shows public **Datasets** and **Models** from `@ultralytics` instead of your
    own content, and the footer shows a sign-up card in place of the account menu.

### Welcome Card

The welcome card shows your profile, plan badge (which links to plan comparison), and workspace statistics at a glance.
Each stat links to the matching workspace view:

| Stat            | Description                      |
| --------------- | -------------------------------- |
| **Datasets**    | Number of datasets               |
| **Images**      | Total images across all datasets |
| **Annotations** | Total annotation count           |
| **Projects**    | Number of projects               |
| **Models**      | Total trained models             |
| **Exports**     | Number of model exports          |
| **Deployments** | Active deployment count          |

### Quick Actions

Alongside the welcome card, the Home page shows these cards:

- **Datasets**: Create a new dataset or drop images, videos, or dataset files to upload. Shows your recent datasets.
- **Projects**: Create a new project or drop `.pt` model files to upload. Shows your recent projects.
- **Storage**: Overview of your storage usage (datasets, models, exports) with plan limits.
- **Get Started**: A quickstart video.
- **Latest from the Blog**: Recent articles from the Ultralytics blog.
- **Detection Leaderboard**: A chart of accuracy against latency for models that annotate detection datasets.
- **Recent Activity**: Your latest datasets, projects, and deployments with their status and last update time. A dataset still processing an upload shows **Running**, and one whose processing failed shows **Failed**.

### Customize the Home Page

On a desktop-size window, move the pointer near a card's top-left or bottom-right corner to show its controls:

- **Move**: Drag the grip at the top left.
- **Resize**: Drag the bottom-right corner. Touch devices can't resize cards.
- **Hide**: Click the **X** at the top left, then **Undo** in the message if you change your mind.

At any window size, click **Customize** at the top of the page to show or hide cards under **Card Visibility**, or select **Reset Layout** to bring back every card in its original place and size. Your layout is saved in that browser.

### Global Search

Press `Cmd+K` (Mac) or `Ctrl+K` (Windows/Linux) to open the search bar. Search across pages, projects, datasets, and deployments instantly.

### AI Chat Assistant

Click **Ask AI** to work with an AI agent that automates tasks across Ultralytics Platform. It works directly with your datasets and models to annotate images, run training experiments, compare results, and export or deploy models. Try the [AutoTrain prompts](train/autotrain.md#prompts-to-try) on your own project. To show it a screenshot or a training log, attach up to 3 files (3 MB in total): click `+` and choose **Add Photos & Files**, drag them into the chat, or paste an image with `Cmd/Ctrl+V`.

To work from another app, [connect an assistant with MCP](mcp.md#connect) and ask it to list your datasets. For help writing YOLO code locally, [install Agent Skills](../integrations/agent-skills.md#installation).

### Onboarding Tours

The Platform includes guided tours that introduce key features as you explore different sections:

| Tour                         | Trigger                                                                                                                                                                                              | What It Covers                                                                                                                                                                                                        |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Nav Tour**                 | First visit to Home after onboarding                                                                                                                                                                 | Explore, Agents, Annotate, Train, Deploy, Your Account                                                                                                                                                                |
| **Project Tour**             | Owner's first visit to a project page                                                                                                                                                                | Models, Training Charts, Train a Model                                                                                                                                                                                |
| **Dataset Tour**             | Owner's first visit to a dataset page                                                                                                                                                                | Images, Dataset Splits, Classes, Train a Model, Upload Images                                                                                                                                                         |
| **Ultralytics VLM1.1 Intro** | On desktop, the first unlabeled image you open with edit rights in a detect, segment, or OBB dataset of up to 200 classes where [smart annotation](data/annotation.md#annotation-modes) is available | A **Try Ultralytics VLM1.1** callout: **Predict now** switches to Smart mode and labels the image with [Ultralytics VLM1.1](data/annotation.md#ultralytics-vlm1), 2B unless Ultralytics VLM1.1 4B is already selected |

!!! tip "Enterprise Users"

    Enterprise plan users see an enhanced Nav Tour with enterprise-specific guidance on the Train step.

#### Restart Tours

To replay any tour:

- **Redo Tour button** — Click your profile avatar (bottom-left of the sidebar) to open the account menu, then select **Redo Tour**. This resets all tours so they replay on your next visit to each section.
- **URL parameter** — Append `?tour=` with the tour ID to restart one directly: `?tour=nav` on the Home page,
  `?tour=project` on a project page, or `?tour=dataset` on a dataset page.

## Upload Your First Dataset

Open `Annotate` in the sidebar and click the `+` to create a new dataset. You can also drag and drop files directly onto the Datasets card on the Home dashboard.

![Ultralytics Platform Datasets Upload Dialog File Formats](https://cdn.ul.run/i/platform-datasets-upload-dialog-task-selector.avif)

The **New Dataset** dialog offers four sources. This quickstart uses **Upload**; the others are covered in
[Datasets](data/datasets.md) and [Integrations](integrations/index.md):

| Source         | Availability  | Description                                                                        |
| -------------- | ------------- | ---------------------------------------------------------------------------------- |
| **Upload**     | All plans     | Drop images, videos, archives, or NDJSON from your machine                         |
| **URL**        | All plans     | Import from a direct HTTP or HTTPS link to a ZIP, TAR, TAR.GZ, TGZ, or NDJSON file |
| **Cloud**      | Pro and above | Connect an [S3, GCS, or Azure bucket](integrations/index.md)                       |
| **On Premise** | Enterprise    | Index data that stays on your own [connected host](integrations/on-premise.md)     |

Uploads support multiple formats (full details in [Datasets](data/datasets.md)):

| Format              | Max Size (Free / Pro / Enterprise) | Description                                                                |
| ------------------- | ---------------------------------- | -------------------------------------------------------------------------- |
| **Images**          | 50 MB                              | JPG, PNG, WebP, TIFF, and other common formats                             |
| **Dataset Archive** | 10 / 20 / 50 GB                    | ZIP or TAR archive (including `.tar.gz` and `.tgz`) with images and labels |
| **Video**           | 1 GB                               | MP4, WebM, MOV, MKV, M4V - frames extracted at 1 FPS (max 100 frames)      |
| **NDJSON**          | 10 / 20 / 50 GB                    | Ultralytics dataset export format for portable metadata                    |

```mermaid
flowchart TD
    A([Drop files]) --> B[Package as ZIP]
    B --> C[Upload to storage]
    C --> D[Resize and thumbnail]
    D --> E[Parse labels]
    E --> F[Compute statistics]
    F --> G([Dataset ready])
```

After upload, the platform automatically processes your data:

1. Images larger than 4096px are resized (preserving aspect ratio; most TIFF originals are stored as uploaded)
2. 256px thumbnails are generated for fast browsing
3. YOLO, COCO, LabelMe, and Ultralytics or Labelbox NDJSON labels are parsed and validated
4. Statistics are computed (class distribution, heatmaps, dimensions)

!!! tip "YOLO Dataset Structure"

    For best results, upload a ZIP or TAR archive (including `.tar.gz` and `.tgz`) with the standard YOLO structure:

    ```text
    my-dataset.zip
    ├── data.yaml          # Class names and splits
    ├── train/
    │   ├── images/
    │   │   ├── img001.jpg
    │   │   └── img002.jpg
    │   └── labels/
    │       ├── img001.txt
    │       └── img002.txt
    └── val/
        ├── images/
        └── labels/
    ```

    Label syntax differs across [detect](../datasets/detect/index.md#ultralytics-yolo-format), [segment](../datasets/segment/index.md#ultralytics-yolo-format), [semantic](../datasets/semantic/index.md#png-mask-format), [depth](../datasets/depth/index.md#depth-map-format), [classify](../datasets/classify/index.md#dataset-structure-for-yolo-classification-tasks), [pose](../datasets/pose/index.md#ultralytics-yolo-format), and [OBB](../datasets/obb/index.md#yolo-obb-format) datasets.

## Create Your First Project

Projects help you organize related models and experiments. Open `Train` in the sidebar and click the `+` to create a project. You can also drop `.pt` weights onto the Projects card on the Home dashboard to create a project and import them in one step.

![Ultralytics Platform Projects Create](https://cdn.ul.run/i/platform-projects-create.avif)

Enter a name and optional description. Projects organize model runs and imported or cloned model weights, with charts for comparing completed training results.

Read more about [projects](train/projects.md).

## Train Your First Model

Sign in and click `New Model` in a project you can edit to open the **Train New Model** dialog. If you start from a dataset you can edit, the dataset is locked in and you choose the destination project. For another workspace's public dataset, check the **Official** tab in your project's dataset picker. You can select listed datasets such as COCO8 directly. For other Platform-hosted public datasets, [clone the dataset](data/datasets.md#clone-dataset) into a workspace where you can train and open the copy.

![Ultralytics Platform Quickstart Training Dialog Cloud Tab](https://cdn.ul.run/i/platform-quickstart-training-dialog-cloud-tab.avif)

### Training Configuration

1. **Base Model**: Select official Ultralytics weights (such as [YOLO26](https://platform.ultralytics.com/ultralytics/yolo26)) or one of your own trained models. The dialog warns if the selected model cannot train the dataset task.
2. **Dataset**: Choose a ready dataset with at least one train image, at least one validation or test image, and at least one train image labeled for its task; classification and depth datasets have [extra requirements](train/cloud-training.md#step-2-select-dataset)
3. **Parameters**: Set **Epochs** (default 100), **Batch Size** (blank means auto), **Image Size** (default 640), and an optional run **Name**. Expand **Advanced Settings** to edit more training arguments in a YAML editor.
4. **Select GPU**: On the **Cloud Training** tab, choose compute based on your budget and model size. The default is **RTX PRO 6000** (96 GB Blackwell), which handles every YOLO26 variant. See the full [GPU table](index.md#what-gpu-options-are-available-for-cloud-training) or the [Cloud Training GPU step](train/cloud-training.md#step-5-select-gpu-cloud-tab) for the complete list and tier gating.
5. **Start Training**: Review the estimated cost and duration next to your credit balance, then click `Start Training`.

!!! tip "Save Dataset Version"

    Tick **Save Dataset Version** before starting to snapshot a Platform-hosted dataset and link it to the run, so the
    exact training data can be reproduced later. See [Datasets](data/datasets.md).

!!! warning "Credit Balance Required"

    Cloud training requires a positive credit balance sufficient to cover the estimated job cost. Top up directly from the training dialog, or check your balance in [`Settings > Billing`](account/billing.md). New accounts receive free credits ($5 for personal email, $25 for work email).

### Monitor Training

Once training starts, open the model's `Train` tab to monitor progress in real time:

| Subtab         | Content                                                 |
| -------------- | ------------------------------------------------------- |
| **Metrics**    | Training/validation loss curves, mAP, precision, recall |
| **Validation** | Recorded validation results, when available             |
| **Console**    | Live training log output                                |
| **System**     | GPU utilization, memory usage, hardware metrics         |

![Ultralytics Platform Train tab with metric cards and precision, recall, and mAP curves for each epoch](https://cdn.ul.run/i/platform-training-progress-with-charts.avif)

Metrics stream in real time via Server-Sent Events (SSE). The **Validation** subtab appears when validation results are available, including the [confusion matrix](https://www.ultralytics.com/glossary/confusion-matrix), PR curves, and F1 curves produced by the run.

!!! tip "Cancel Training"

    You can cancel a running training job at any time. You're only charged for the compute time used up to that point.

Read more about [cloud training](train/cloud-training.md).

## Test Your Model

After training completes, test your model directly in the browser:

1. Navigate to your model's `Predict` tab
2. Upload an image, drag and drop, capture one from your webcam, or click an example image (auto-inference on drop)
3. View task-appropriate prediction overlays, per-stage timings (preprocess, inference, postprocess, network), and the raw JSON response

![Ultralytics Platform Model Predict Tab With Detections Overlay](https://cdn.ul.run/i/platform-model-predict-tab-with-detections-overlay.avif)

Click the settings button at the top of the panel, which shows values such as `0.25 · 0.50 · 640`, to adjust inference parameters:

| Parameter      | Default | Description                       |
| -------------- | ------- | --------------------------------- |
| **Confidence** | 0.25    | Filter low-confidence predictions |
| **IoU**        | 0.5     | Control overlap for NMS           |
| **Image Size** | 640     | Resize input for inference        |

The **Code** view of the `Predict` tab shows example code in Python, JavaScript, and cURL, pre-filled with the parameters you selected above. Deploy the model first, then replace the placeholder URL and key with the values from your endpoint:

=== "Python"

    ```python
    import requests

    url = "https://your-deployment-url.run.app/predict"
    api_key = "YOUR_API_KEY"
    args = {"conf": 0.25, "iou": 0.5, "imgsz": 640}

    with open("image.jpg", "rb") as f:
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            data=args,
            files={"file": f},
        )

    print(response.json())
    ```

=== "cURL"

    ```bash
    curl -X POST "https://your-deployment-url.run.app/predict" \
      -H "Authorization: Bearer YOUR_API_KEY" \
      -F "file=@image.jpg" \
      -F "conf=0.25" \
      -F "iou=0.5" \
      -F "imgsz=640"
    ```

!!! tip "Auto-Inference"

    The Predict tab runs inference automatically when you drop an image — no need to click a button — and re-runs it whenever you change confidence, IoU, or image size. Example images are preloaded for instant testing.

Read more about [inference](deploy/inference.md).

## Deploy to Production

Deploy your model to a dedicated endpoint for production use:

1. Navigate to your model's `Deploy` tab
2. The Platform measures latency to all 42 regions and plots them on a world map, colored on a green-to-red gradient (lower latency is greener, higher latency is redder)
3. In the **Region Latency** table below the map — sorted by latency from your location — find the region you want. Use `Rescan` to re-measure at any time.
4. Click `Deploy` on that row to create your endpoint

![Ultralytics Platform Deploy Tab Region Map With Latency](https://cdn.ul.run/i/platform-deploy-tab-region-map-with-latency.avif)

```mermaid
stateDiagram-v2
    [*] --> Provisioning: deploy
    Provisioning --> Ready
    Ready --> Stopped: stop
    Stopped --> Provisioning: start
    Ready --> [*]: delete
    Stopped --> [*]: delete
```

Once provisioning completes, your endpoint provides:

- **Unique URL**: HTTPS endpoint for API calls
- **Scale-to-zero behavior**: Idle default-size endpoints scale to zero; custom sizes stay warm and use hourly uptime
  billing (deployments currently run a single active instance)
- **Monitoring**: Request metrics and logs

!!! info "Deployment Lifecycle"

    Endpoints can be **started**, **stopped**, and **deleted**. Stopped endpoints retain their configuration and can be
    restarted with one click.

After deployment, you can manage all your endpoints from the **Deployments** tab on your profile, reached from the `Deployments` section in the sidebar. The tab shows a global map with your active deployments, 24-hour metrics (active deployments, total requests, error rate, and P95 latency), and a list of every endpoint.

Read more about [endpoints](deploy/endpoints.md).

## Remote Training (Optional)

If you prefer to train on your own hardware, you can use your API key to train anywhere and stream metrics to Ultralytics Platform.

The fastest route is the **Local Training** tab in the training dialog: it builds the full command for your selected model, dataset, and parameters, and fills in an API key (creating one if you don't have one yet). Copy it and run it in your terminal. On Windows, see [Set Up API Key](train/cloud-training.md#set-up-api-key) first.

To assemble the command yourself:

1. Generate an API key in [`Settings > API Keys`](account/api-keys.md)
2. Save the key with `yolo login`, which works on Linux, macOS, and Windows, and train with a `username/project` value for `project`:

```bash
yolo login YOUR_API_KEY

yolo train model=yolo26n.pt data=coco.yaml epochs=100 project=username/my-project name=exp1
```

!!! note "Requirements"

    Local training with metric streaming requires **Python>=3.11** and **ultralytics>=8.4.233**. API keys start with `ul_` followed by 40 hex characters (43 characters total) and are full-access tokens scoped to your workspace.

Read more about [API keys](account/api-keys.md), [dataset URIs](data/datasets.md#dataset-uri), and [remote training](train/cloud-training.md#remote-training).

## Feedback & Help

The **Help** page in the sidebar footer collects documentation links, video walkthroughs, and community resources, and includes an in-app feedback form. You can rate your experience from 1 to 5 stars, choose a feedback type (**Bug**, **Feature**, or **General**), and attach a screenshot.

If you need more help:

- **AI Chat**: Click the floating chat widget on any page for instant help
- **Documentation**: Browse these docs for detailed guides on [datasets](data/datasets.md), [annotation](data/annotation.md), [training](train/cloud-training.md), [deployment](deploy/endpoints.md), and [billing](account/billing.md)
- **Discord**: Join our [Discord community](https://discord.com/invite/ultralytics) for discussions
- **GitHub**: Report issues on [GitHub](https://github.com/ultralytics/ultralytics/issues)
- **REST API and Python SDK**: See the [API reference](api/index.md), install the [`ultralytics-platform`](https://pypi.org/project/ultralytics-platform/) client, or try the [interactive API docs](https://platform.ultralytics.com/api/docs) for programmatic access to all Platform features

## FAQ

### Do I need a credit card to get started?

No. Every new account receives free training credits at signup, $25 with a work email or $5 with a personal email, and you can upload datasets, annotate, and test models without adding a payment method. See [Billing](account/billing.md) for plans and how to add credits later.

### Can I change my data region or username later?

Your username is permanent, and the data region is set during onboarding and cannot be changed yourself. Contact support if you need to move regions. Display name, bio, and social links can be updated anytime in [Settings](account/settings.md).

### What dataset formats can I upload?

Upload a ZIP, TAR, or TAR.GZ archive in YOLO format, COCO JSON, [LabelMe](integrations/labelme.md) JSON, or [Ultralytics](../datasets/detect/index.md#ultralytics-ndjson-format) or [Labelbox](integrations/labelbox.md) NDJSON, or a plain folder of images to annotate in Platform. Platform detects the task and splits from the archive layout. See [Datasets](data/datasets.md#supported-formats) for the full list.

### Can I train on my own hardware instead of cloud GPUs?

Yes. Use the **Local Training** tab in the training dialog to copy a ready-made command, or set `ULTRALYTICS_API_KEY` and pass `project=username/my-project` to `yolo train`. Metrics stream to Platform in real time and the final weights upload when training finishes. See [Remote Training](train/cloud-training.md#remote-training).

### How do I use a trained model outside Platform?

Download the PyTorch weights (`{model}.pt`, the best checkpoint) from the model page, [export](train/models.md#export-model) to formats such as ONNX, TensorRT, or CoreML, or call the model through a [dedicated endpoint](deploy/endpoints.md). You can also load it directly with `YOLO("ul://username/project/model")` in the `ultralytics` package.
