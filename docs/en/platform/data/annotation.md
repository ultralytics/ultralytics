---
plans: [free, pro, enterprise]
title: YOLO Image Annotation Tool with AI Auto-Annotation
comments: true
description: Label images for YOLO in the Ultralytics Platform annotation tool by hand, or auto-annotate boxes, polygons, and rotated boxes with Ultralytics VLM1.1, SAM 3.1, YOLO, GPT-6.2 Sol, Gemini Helium, and Claude Opus 5.6.
keywords: Ultralytics Platform, annotation, labeling, image annotation tool, YOLO annotation tool, auto-annotation, AI labeling, Ultralytics VLM1.1, Ultralytics VLM1.1 4B, Ultralytics VLM1.1 2B, Ultralytics VLM, SAM 3.1, YOLO, Gemini Helium, GPT-6.2 Sol, GPT-6.3 Astra, Claude Opus 5.6, Claude Fable 5.2, Claude Sonnet 5.6, Gemini 4 Carbon, Gemini 4 Neon, Gemini 4 Hydrogen, Gemini 3.8 Flash, vision language models, Moondream, Gemma 4, Qwen, Nemotron, WeVisOne-VL, Xiaomi-Lens-0, Hy4, Muse Ember, YOLOE, visual prompts, Grounding DINO, bounding box, polygon, polygon auto-annotation, segmentation auto-annotation, OBB auto-annotation, keypoints, skeleton templates, pose estimation, keypoint visibility, add keypoints, segmentation, delete all annotations, re-annotate dataset
---

# Image Annotation Editor

[Ultralytics Platform](https://platform.ultralytics.com) includes an annotation editor for [labeling images](https://www.ultralytics.com/glossary/data-labeling) with bounding boxes, polygons, classifications, keypoints, and oriented boxes. The editor supports manual drawing, [SAM-powered smart annotation](https://www.ultralytics.com/annotate), and predictions from compatible YOLO models or, on datasets with 1–200 classes, [class-prompted models](https://platform.ultralytics.com/models): Ultralytics VLM1.1 on detect, segment, and OBB datasets, and other hosted models or provider models on detection datasets.

![Ultralytics Platform Annotate Editor Toolbar With Canvas](https://cdn.ul.run/i/platform-annotate-editor-toolbar-with-canvas.avif)

```mermaid
flowchart TD
    A([Open an image]) --> B{Annotation mode?}
    B -->|draw| C[Draw shapes]
    B -->|smart| D[SAM or model labels]
    C --> E([Labels save automatically])
    D --> E
```

!!! tip "New: Ultralytics VLM1.1 auto-annotation"

    [Ultralytics VLM1.1](#ultralytics-vlm1) labels a detection, segmentation, or OBB dataset from its class names alone. Ultralytics VLM1.1 4B and Ultralytics VLM1.1 2B are the most accurate models Platform hosts, answer in under half a second per image, and are free for a limited time.

## Supported Task Types

The annotation editor provides annotation tools for 6 YOLO task types:

| Task                                             | Tool           | Annotation Format                                         |
| ------------------------------------------------ | -------------- | --------------------------------------------------------- |
| **[Detect](../../datasets/detect/index.md)**     | Rectangle      | Bounding boxes (x, y, width, height)                      |
| **[Segment](../../datasets/segment/index.md)**   | Polygon        | Pixel-precise masks (polygon vertices)                    |
| **[Semantic](../../datasets/semantic/index.md)** | Polygon        | Per-class region masks (polygon vertices)                 |
| **[Classify](../../datasets/classify/index.md)** | Class Selector | Image-level labels                                        |
| **[Pose](../../datasets/pose/index.md)**         | Keypoint       | Skeleton templates (Person, Hand, Dog, Face, Box, custom) |
| **[OBB](../../datasets/obb/index.md)**           | Oriented Box   | Rotated bounding boxes (4 corners)                        |

!!! tip "Multi-Task Annotations"

    All 6 annotation types are stored together on each image. You can switch the dataset's active task type without losing existing annotations — they are preserved and reappear when you switch back.

[Depth ground truth](../../datasets/depth/index.md#depth-map-format) is a paired map you upload, not something you draw, so the editor opens read-only on a depth dataset.

### Task Details

??? info "Object Detection"

    **What it does:** Identifies objects and their locations with axis-aligned [bounding boxes](https://www.ultralytics.com/glossary/bounding-box).

    **Label format:** [`class_id center_x center_y width height`](../../datasets/detect/index.md#ultralytics-yolo-format) (all normalized 0-1)

    **Example:** `0 0.5 0.5 0.2 0.3` — Class 0 centered at (50%, 50%) with 20% width and 30% height

    **Use cases:** Inventory counting, traffic monitoring, wildlife detection, security systems

??? info "Instance Segmentation"

    **What it does:** Creates pixel-precise masks for [each object instance](https://www.ultralytics.com/glossary/instance-segmentation).

    **Label format:** [`class_id x1 y1 x2 y2 x3 y3 ...`](../../datasets/segment/index.md#ultralytics-yolo-format) (polygon vertices, normalized 0-1)

    **Example:** `0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9` — Quadrilateral mask

    **Use cases:** Medical imaging, autonomous vehicles, photo editing, agricultural analysis

??? info "Semantic Segmentation"

    **What it does:** Assigns a class label to every pixel belonging to a region, without separating individual instances.

    **Label format:** [`class_id x1 y1 x2 y2 x3 y3 ...`](../../datasets/semantic/index.md#yolo-polygon-label-format) (polygon vertices, normalized 0-1) or [PNG masks](../../datasets/semantic/index.md#png-mask-format)

    **Example:** `0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9` — Class 0 region polygon

    **Use cases:** Road and lane parsing, satellite land-cover mapping, medical tissue segmentation, scene understanding

??? info "Image Classification"

    **What it does:** Assigns a single label to the entire image.

    **Label format:** [Folder-based](../../datasets/classify/index.md#dataset-structure-for-yolo-classification-tasks) — images organized by class name (`train/cats/`, `train/dogs/`)

    **Use cases:** Content moderation, quality control, medical diagnosis, scene recognition

??? info "Pose Estimation"

    **What it does:** Detects body [keypoints](https://www.ultralytics.com/glossary/keypoints) for skeleton tracking.

    **Label format:** [`class_id cx cy w h kx1 ky1 v1 kx2 ky2 v2 ...`](../../datasets/pose/index.md#ultralytics-yolo-format)

    - Visibility flags: `0`=not labeled, `1`=labeled but occluded, `2`=labeled and visible

    **Example:** `0 0.5 0.5 0.2 0.3 0.6 0.7 2 0.4 0.8 1` — Person with 2 keypoints

    **Use cases:** Sports analysis, physical therapy, animation, gesture recognition

??? info "Oriented Bounding Box (OBB)"

    **What it does:** Detects rotated objects with angle-aware bounding boxes.

    **Label format:** [`class_id x1 y1 x2 y2 x3 y3 x4 y4`](../../datasets/obb/index.md#yolo-obb-format) (four corner points, normalized)

    **Example:** `0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9` — Rotated rectangle

    **Use cases:** Aerial imagery, document analysis, manufacturing inspection, ship detection

## Getting Started

To annotate images:

1. Navigate to your dataset
2. Click an image once to open the fullscreen annotation editor
3. Choose `Draw` (press `V`) to label by hand or `Smart` (press `S`) for model-assisted labels; the editor opens in the [default mode](#annotation-modes) for your dataset
4. Select a class and add or adjust annotations directly on the image
5. Continue to another image or close the editor; changes save automatically after each edit

For datasets you can edit, or annotate through an [add-on](../account/teams.md#roles-and-permissions) such as **Annotator**, annotation controls are active as soon as the fullscreen viewer opens on desktop. There is no separate edit mode or `Edit` button. On mobile, and without either permission, the fullscreen viewer is read-only. An add-on that allows annotating covers drawing and the free Smart annotation models; models that use a provider key, [Annotate similar](#annotate-similar-objects-with-visual-prompts), and [Batch Annotation](#batch-annotation) need the Editor role.

```mermaid
flowchart TD
    A([Open a dataset]) --> B[Click an image]
    B --> C[Annotate in fullscreen]
    C --> D[Changes save automatically]
    D --> E{Next image?}
    E -->|yes| C
    E -->|no| F([Close the editor])
```

## Annotation Modes

Images in detect, segment, and OBB datasets with up to 200 classes open in `Smart` mode. Pose and semantic datasets, datasets with more than 200 classes, and datasets without Smart annotation open in `Draw`. For detect, segment, semantic, pose, and OBB datasets, the toolbar also provides `Smart` mode when Smart annotation is available:

| Mode      | Description                                                                                                                                                                                                                                                     | Shortcut |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| **Draw**  | Manual mode with task-specific drawing tools                                                                                                                                                                                                                    | `V`      |
| **Smart** | Model-assisted annotation with SAM on detect, segment, semantic, and OBB datasets, with YOLO models on those and pose datasets, or with class-prompted models on datasets with 1–200 classes (Ultralytics VLM1.1 on detect, segment, and OBB; others on detect) | `S`      |

On a detect, segment, or OBB dataset with up to 200 classes `Smart` opens with [Ultralytics VLM1.1 2B](#ultralytics-vlm1) selected: click **Predict** to label the image from its class names, or pick a SAM model in the picker for click-based annotation. On datasets of those tasks with more than 200 classes, and on semantic datasets, it opens with SAM 3.1. A model you pick on a dataset stays selected the next time you open it.

Pose annotation uses `Draw` with a skeleton template; its `Smart` mode offers YOLO pose models only, with no SAM picker or auto-apply toggle. Classification uses the class sidebar directly and shows no drawing toolbar or `Smart` button at all.

Smart annotation needs [AI features](../integrations/index.md#ai-features) on for cloud storage datasets, and is unavailable for On Premise datasets and datasets with more than three image channels.

The editor remembers your mode, model, and auto-apply choice for each dataset in your browser.

## Draw Mode Tools

### Bounding Box (Detect)

Draw rectangular boxes around objects:

1. Select a class in the class sidebar
2. Press `V` for `Draw` mode, then click and drag to draw a rectangle
3. Release to complete the box

![Ultralytics Platform Annotate Detect Bounding Box Drawing](https://cdn.ul.run/i/platform-annotate-detect-bounding-box-drawing.avif)

!!! tip "Resize and Move"

    - Drag 8 corner/edge handles to resize
    - Drag the center to move
    - Press `Delete` or `Backspace` to remove selected annotation

### Polygon (Segment)

Draw precise [polygon masks](https://www.ultralytics.com/blog/a-guide-to-polygon-annotation-with-ultralytics-platform):

1. Select a class in the class sidebar
2. Press `V` for `Draw` mode, then click to add vertices, or hold `Shift` and move the mouse to freehand-draw dense points
3. Double-click, click the first vertex, or press `Enter` or `Escape` to close the polygon

While drawing, press `Z` to remove the last vertex, or `Delete` to discard the polygon. Moving to another image or closing the editor also closes and saves a polygon with at least 3 vertices; one with fewer is discarded.

![Ultralytics Platform Annotate Segment Polygon Vertices](https://cdn.ul.run/i/platform-annotate-segment-polygon-vertices.avif)

!!! tip "Edit Vertices"

    - Drag individual vertices to adjust
    - Drag the entire polygon to move
    - Click or drag an edge of the selected polygon to insert a vertex
    - Right-click a vertex and choose **Remove Point** (polygons keep at least 3 vertices), or right-click an edge and choose **Add Point**

### Classification (Classify)

Assign image-level class labels:

1. Click an image to open the fullscreen editor
2. Select a class in the class sidebar, or press a number key from `1-9`

![Ultralytics Platform Annotate Classify Side Panel](https://cdn.ul.run/i/platform-annotate-classify-side-panel.avif)

### Keypoint (Pose)

Annotate poses using skeleton templates. Select a template from the toolbar, click once to place all keypoints, then drag individual keypoints to adjust positions.

1. Select a class in the class sidebar
2. In the default `Draw` mode, choose a skeleton template from the template picker in the toolbar
3. Click on the image to place all keypoints at once
4. Drag individual keypoints to adjust their positions

To move several keypoints of one pose together, such as a whole arm, select the pose, then `Shift+Click` each keypoint you want; `Shift+Click` a selected keypoint again to drop it. Dragging any selected keypoint moves them all by the same offset, while dragging an unselected keypoint moves only that keypoint and clears the keypoint selection. Keypoints can be selected in one pose at a time, and the selection clears when the pose selection changes.

![Ultralytics Platform Annotate Pose Template Dropdown](https://cdn.ul.run/i/platform-annotate-pose-template-dropdown.avif)

#### Built-in Skeleton Templates

The editor includes 5 built-in templates:

| Template   | Keypoints | Description                                                                                                            |
| ---------- | --------- | ---------------------------------------------------------------------------------------------------------------------- |
| **Person** | 17        | [COCO human body pose](../../datasets/pose/coco.md) — nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles |
| **Hand**   | 21        | [Ultralytics Hand Keypoints](../../datasets/pose/hand-keypoints.md) — wrist, thumb, index, middle, ring, pinky joints  |
| **Dog**    | 18        | Quadruped pose — nose, head, neck, shoulders, tailbase, tail, and 4 legs (elbows, knees, paws)                         |
| **Face**   | 68        | iBUG 300W facial landmarks — jaw, eyebrows, nose, eyes, mouth                                                          |
| **Box**    | 4         | Corner keypoints — top-left, top-right, bottom-right, bottom-left                                                      |

![Ultralytics Platform Annotate Pose Keypoints Skeleton](https://cdn.ul.run/i/platform-annotate-pose-keypoints-skeleton.avif)

#### Custom Skeleton Templates

Create custom templates for any pose structure:

1. Open the template picker in the toolbar and choose **New Template...**
2. Optionally, click **Start from...** to load keypoints and connections from an existing template as a starting point
3. Place keypoints on the canvas by clicking
4. Name each keypoint and customize colors
5. Connect keypoints by selecting two points (connections are drawn automatically as you place sequential keypoints)
6. Save the template for reuse across your dataset

![Ultralytics Platform Annotate Pose Custom Template](https://cdn.ul.run/i/platform-annotate-pose-custom-template.avif)

Custom templates are saved to the dataset's workspace and available in all of its pose datasets. Edit or delete them from the template picker.

!!! tip "Template Workflow"

    The template system replaces manual sequential keypoint placement. Instead of clicking 17 times for a COCO skeleton, select the Person template and click once — all keypoints are placed in the correct skeleton layout. Then drag to adjust positions for the specific pose.

!!! info "Keypoint Visibility"

    Each keypoint has a visibility flag: `0` = not labeled, `1` = labeled but occluded, `2` = labeled and visible. Keypoints you place are labeled visible (`2`). Right-click a keypoint and choose **Hide Point** to mark it not labeled (`0`), or right-click the pose and choose **Reset Visibility** to show its hidden keypoints again. Imported labels keep their visibility flags.

#### Add Keypoints to a Labeled Dataset

A pose dataset holds one keypoint count, set by the `kpt_shape` of the uploaded files or by the first template you choose or pose you save in the editor, and every pose in it has that many keypoints. Choosing a template with a different count fails with **This dataset has 4 keypoints; choose a 4-keypoint skeleton**. To grow a skeleton, for example from 4 to 6 keypoints, import a copy of the dataset whose poses already have the new keypoints, marked not labeled (`0`):

1. [Export the dataset](datasets.md#export-dataset) as NDJSON.
2. Run the script below. It builds the YOLO folders, appends the new keypoints to every pose at its box center with visibility `0`, updates `kpt_shape` and `flip_idx`, and zips the result. Custom OKS sigmas and image metadata don't carry over. Datasets uploaded with `kpt_shape: [N, 2]` have no visibility values, so the script stops on them.
3. [Upload](datasets.md#upload-dataset) the ZIP as a new pose dataset.
4. Choose **New Template...**, click **Start from...** to load the old template, place the new keypoints after the existing ones, name them, and save. Saving assigns the template to the dataset.
5. On each image, right-click a pose and choose **Reset Visibility** to show its hidden keypoints, drag the new ones from the box center into place, and choose **Hide Point** on any new keypoint the image doesn't show. **Reset Visibility** also shows keypoints that were already hidden, often in the image's top-left corner, so choose **Hide Point** on each of those again.

```python
import asyncio
import shutil
from pathlib import Path

from ultralytics.data.converter import convert_ndjson_to_yolo
from ultralytics.utils import YAML

NEW = 2  # keypoints to add to every pose

yaml_path = asyncio.run(convert_ndjson_to_yolo("my-dataset.ndjson", output_path="datasets"))
data = YAML.load(yaml_path)
count, dims = data["kpt_shape"]
assert dims == 3, "keypoints need a visibility value"

# Append each new keypoint at its box center with visibility 0 (not labeled)
for label in Path(yaml_path).parent.glob("labels/*/*.txt"):
    rows = [row.split() for row in label.read_text().splitlines() if row.strip()]
    label.write_text("".join(" ".join(row + [row[1], row[2], "0"] * NEW) + "\n" for row in rows))

data["kpt_shape"] = [count + NEW, 3]
if "flip_idx" in data:
    data["flip_idx"] += list(range(count, count + NEW))  # swap the new entries if they are a left/right pair
for key in ("kpt_oks_sigmas", "kpt_skeleton", "complete"):
    data.pop(key, None)  # per-keypoint lists for the old count; "complete" makes a rerun reconvert, not pad twice
YAML.save(yaml_path, data)
shutil.make_archive("my-dataset-padded", "zip", Path(yaml_path).parent)
```

!!! warning "Label New Keypoints Where Visible"

    Training leaves keypoints with visibility `0` out of the keypoint position loss, but it also teaches the model's keypoint confidence that they are not visible. A new keypoint left hidden on images where it can be seen therefore teaches the model to miss it.

### Oriented Bounding Box (OBB)

Draw rotated boxes for angled objects:

1. Select a class in the class sidebar
2. Press `V` for `Draw` mode, then click and drag to draw an initial box
3. Use the rotation handle to adjust angle
4. Drag corner handles to resize

![Ultralytics Platform Annotate Obb Rotated Box](https://cdn.ul.run/i/platform-annotate-obb-rotated-box.avif)

## Smart Annotation

Smart annotation adds [model-assisted annotation](https://www.ultralytics.com/blog/how-ultralytics-platform-uses-ai-to-automate-annotation) to the editor. In Smart mode, you can use [Segment Anything Model (SAM)](../../models/sam.md) for click-based annotation or use pretrained Ultralytics YOLO models and your own fine-tuned YOLO models to add predictions as annotations. On datasets with 1–200 classes, the picker also offers [class-prompted models](#class-prompted-smart-annotation) that find the dataset's classes: [Ultralytics VLM1.1](#ultralytics-vlm1) in two sizes on detect, segment, and OBB datasets, and on detection datasets other hosted models, including text-prompted [SAM 3](https://platform.ultralytics.com/models/sam3) and [SAM 3.1](https://platform.ultralytics.com/models/sam3.1), and models that use a provider key. SAM smart annotation is available for **detect**, **segment**, **semantic**, and **OBB** tasks; YOLO smart annotation also covers **pose**.

Model predictions never replace your labels: a prediction that overlaps an existing annotation of the same class by more than the prediction [IoU](https://www.ultralytics.com/glossary/intersection-over-union-iou) setting (default `0.5`, also applied while class-prompted models hide the setting) is skipped. [Batch Annotation](#batch-annotation) applies the same rule to images that already have labels.

### Ultralytics VLM1.1 {#ultralytics-vlm1}

Ultralytics VLM1.1 is Ultralytics' own family of vision-language models for auto-annotation, and Ultralytics VLM1.1 2B is the default model on detect, segment, and OBB datasets with up to 200 classes. Give it your dataset's class names and it labels every object it finds, with no training, no prompt writing, and no provider key. It comes in two sizes:

| Model                                                                       | API ID   | Parameters | mAP<sub>50</sub> | mAP<sub>50-95</sub> | Median time per image | Choose it for                       |
| --------------------------------------------------------------------------- | -------- | ---------- | ---------------- | ------------------- | --------------------- | ----------------------------------- |
| [**Ultralytics VLM1.1 4B**](https://platform.ultralytics.com/models/vlm-4b) | `vlm-4b` | 4B         | 49.5             | 32.4                | 0.39 s                | The highest accuracy                |
| [**Ultralytics VLM1.1 2B**](https://platform.ultralytics.com/models/vlm-2b) | `vlm-2b` | 2B         | 47.5             | 31.2                | 0.24 s                | The highest throughput; the default |

These are December 2026 results from the [VLM Leaderboard](https://www.ultralytics.com/benchmarks/vlm), measured on 360 images from 36 real-world detection datasets:

- **Accuracy:** Ultralytics VLM1.1 4B and Ultralytics VLM1.1 2B are the most accurate models Platform hosts. Ultralytics VLM1.1 4B scores about 15 mAP<sub>50</sub> points above the next hosted model.
- **Speed:** both answer in under half a second per image at the median. Every paid provider model that scores higher than Ultralytics VLM1.1 4B takes 1.3 to 24 seconds.
- **Cost:** both are free for a limited time. [Batch Annotation](#batch-annotation) runs, [`POST /v1/predict`](../api/index.md#run-an-annotation-model) requests, and API-key calls to [`POST /v1/images/{imageId}/predict`](../api/index.md#auto-annotate-image), which other hosted models bill to your credits, cost nothing with either model.

Ultralytics VLM1.1 finds each object's box, and [SAM 3.1](../../models/sam-3.md#sam-31) outlines the object inside it, so the label matches the dataset's task:

| Dataset task | Label Ultralytics VLM1.1 adds                     |
| ------------ | ------------------------------------------------- |
| **Detect**   | A bounding box                                    |
| **Segment**  | A polygon traced from the object's mask           |
| **OBB**      | The smallest rotated box around the object's mask |

On segment and OBB datasets, an object whose box holds no usable mask is skipped rather than saved as a box. The accuracy figures above are detection results.

Use Ultralytics VLM1.1 on any detect, segment, or OBB dataset with 1–200 classes:

1. **One image:** open it in the editor, which starts in `Smart` with Ultralytics VLM1.1 2B, and click **Predict** or press `P`. For the highest accuracy, open the model picker and select **Ultralytics VLM1.1 4B** under **Ultralytics** (the first project). See [Class-Prompted Smart Annotation](#class-prompted-smart-annotation).
2. **A whole dataset:** open [Batch Annotation](#batch-annotation), which opens with Ultralytics VLM1.1 2B by default, check the sample previews, and click **Start**.
3. **Your own code:** send an image and class names to [`POST /v1/predict`](../api/index.md#run-an-annotation-model) with `model` set to `vlm-4b` or `vlm-2b`, and `task` set to `segment` or `obb` for polygons or rotated boxes. The IDs stay the same across VLM releases.
4. **A workflow:** add a [**VLM** block](../agents.md#find-objects-by-name) in Agents to find objects by name, then count them in a Gate.

!!! tip "Name classes the way you would describe them"

    Ultralytics VLM1.1 finds objects from your class names alone, so `forklift` and `safety helmet` work well and coded names such as `cls_3` do not. [Rename coded classes](#editing-classes) before you predict.

Each model's page on Platform replays its boxes on benchmark images, shows its accuracy on every benchmark dataset, and compares it [side by side with the other size](https://platform.ultralytics.com/models/vlm-4b?vs=vlm-2b).

### SAM Smart Annotation

With a SAM model selected:

1. Select `Smart` or press `S`
2. Click on the object you want to annotate — SAM generates an initial mask in real time
3. Refine the mask with additional clicks: click **outside** the current mask to add coverage, or click **inside** the current mask to subtract regions
4. Press `Enter` or `Escape` to save the annotation, or enable **auto-apply** for one-click workflows

![Ultralytics Platform Annotate Sam Positive Negative Points Mask](https://cdn.ul.run/i/platform-annotate-sam-positive-negative-points-mask.avif)

```mermaid
flowchart TD
    A([Press S]) --> B[Click the object]
    B --> C[SAM generates a mask]
    C --> D{Auto-apply on?}
    D -->|no| F{Mask accurate?}
    D -->|yes| E([Mask applied])
    F -->|yes| G([Press Enter])
    F -->|no, refine| B
```

!!! tip "SAM Tips"

    - Start with a click on the object center
    - Click again outside the mask to expand coverage
    - Click inside the mask to subtract unwanted regions
    - Enable **auto-apply** (`A`) for one-click annotation
    - Hold `Shift` while auto-apply is on to place multiple points before the mask is applied
    - Works best for distinct objects with clear edges
    - Use a few refinement clicks for elongated or overlapping objects

SAM smart annotation can generate:

- **Polygons** for segmentation tasks
- **Bounding boxes** for detection tasks
- **Oriented boxes** for OBB tasks

!!! warning "SAM Task Support"

    SAM smart annotation is only available for **detect**, **segment**, **semantic**, and **OBB** tasks. Pose datasets use [YOLO smart annotation](#yolo-smart-annotation) instead, and classification requires manual annotation.

#### Auto-Apply Mode

Auto-apply mode speeds up Smart annotation by automatically saving the SAM mask after each click — no need to press `Enter`. Toggle it with the auto-apply button in the toolbar or press `A`.

| Mode                         | Behavior                                             |
| ---------------------------- | ---------------------------------------------------- |
| **Auto-apply ON**            | Mask applies automatically after each click          |
| **Auto-apply ON + `Shift`**  | Place multiple points first, mask applies on release |
| **Auto-apply OFF** (default) | Place points freely, press `Enter` to apply          |

![Ultralytics Platform Annotate Sam Auto Apply Toggle](https://cdn.ul.run/i/platform-annotate-sam-auto-apply-toggle.avif)

!!! tip "When to Use Auto-Apply"

    Auto-apply is ideal for datasets with well-separated objects where a single click produces an accurate mask. For complex or overlapping objects, turn auto-apply off and use multiple positive/negative points to refine the mask before saving.

#### SAM Model Selection

When Smart mode is active, a model picker appears in the toolbar. Six SAM models are available — choose based on the speed vs. accuracy trade-off that suits your dataset:

| Model             | Parameters | Speed    | Notes                      |
| ----------------- | ---------- | -------- | -------------------------- |
| **SAM 2.1 Tiny**  | 0.04B      | Fastest  |                            |
| **SAM 2.1 Small** | 0.05B      | Fast     |                            |
| **SAM 2.1 Base**  | 0.08B      | Moderate |                            |
| **SAM 2.1 Large** | 0.22B      | Slower   | Most accurate of SAM 2.1   |
| **SAM 3**         | 0.86B      | Slowest  |                            |
| **SAM 3.1**       | 0.87B      | Slowest  | Default, latest generation |

![Ultralytics Platform annotation editor in Smart mode with the model picker open on the Meta project, listing SAM 2.1 Tiny, Small, Base and Large, SAM 3 and SAM 3.1 with their sizes](https://cdn.ul.run/i/platform-annotate-smart-mode-model-picker.avif)

Switching models while Smart mode is active re-initializes the predictor for the current image automatically.

### YOLO Smart Annotation

With a YOLO model selected, Smart annotation can add predictions from [pretrained Ultralytics models](https://platform.ultralytics.com/ultralytics/yolo26) or your own fine-tuned models.

1. Select `Smart` or press `S`
2. Select a YOLO model from the model picker in the toolbar (`Models` or `My Models`)
3. Click `Predict`
4. Review the added annotations and make any needed corrections

![Ultralytics Platform Annotate Smart Annotation Yolo Model](https://cdn.ul.run/i/platform-annotate-smart-annotation-yolo-model.avif)

!!! tip "YOLO Model Notes"

    - The model picker lists models that match the current dataset task, so a pose dataset offers pose models. Detect and segment datasets also show each other's models, disabled.
    - If the model's classes differ from the dataset's, a **Map classes** dialog maps each model class to a dataset class or skips it, and on a dataset without classes it creates them.
    - Each prediction adds up to 1,000 objects (300 for RT-DETR models), and Batch Annotation with a YOLO model uses the same limit.

### Class-Prompted Smart Annotation

On a dataset with 1–200 classes, select a class-prompted model and click **Predict** (or press `P`): it finds the dataset's classes across the whole image with model-specific thresholds and adds editable labels that you review and save like YOLO predictions. Every class-prompted model annotates detection datasets; on segment and OBB datasets, only [Ultralytics VLM1.1](#ultralytics-vlm1) can be picked. These models return no confidence scores, so the prediction settings (confidence and IoU) are hidden while one is selected.

These models need no provider key. Nemotron 3.5 Super VL runs through OpenRouter, which receives the image and prompt. The others run on Ultralytics Platform.

| Model                                                                            | Picker project     | Parameters |
| -------------------------------------------------------------------------------- | ------------------ | ---------- |
| [**Ultralytics VLM1.1 2B**](https://platform.ultralytics.com/models/vlm-2b)      | Ultralytics        | 2B         |
| [**Ultralytics VLM1.1 4B**](https://platform.ultralytics.com/models/vlm-4b)      | Ultralytics        | 4B         |
| [**Nemotron 3.5 Super VL**](https://platform.ultralytics.com/models/nemotron)    | Open-source models | 120B       |
| [**Moondream 3.1**](https://platform.ultralytics.com/models/moondream)           | Open-source models | 9B         |
| [**WeVisOne-VL 4B**](https://platform.ultralytics.com/models/wevisone)           | Open-source models | 4B         |
| [**Xiaomi-Lens-0**](https://platform.ultralytics.com/models/lens)                | Open-source models | 4B         |
| [**Florence-2 Large**](https://platform.ultralytics.com/models/florence2)        | Open-source models | 0.78B      |
| [**OWLv2 Large**](https://platform.ultralytics.com/models/owlv2)                 | Open-source models | 0.44B      |
| [**YOLOE-26x**](../../models/yoloe.md)                                           | Open-source models | 0.09B      |
| [**Grounding DINO Base**](https://platform.ultralytics.com/models/groundingdino) | Open-source models | 0.23B      |
| [**SAM 3 Text**](../../models/sam-3.md)                                          | Meta               | 0.86B      |
| [**SAM 3.1 Text**](../../models/sam-3.md#sam-31)                                 | Meta               | 0.87B      |

[Ultralytics VLM1.1](#ultralytics-vlm1) fills the **Ultralytics** project, listed first in the picker, and is free for a limited time. The other hosted non-Meta models follow under **Open-source models**.

[Gemma 4 26B](https://platform.ultralytics.com/models/gemma) now runs through Google. Select it under **Google** and use a **Google Gemini** API key. Google receives the image and prompt. [Google's free tier](https://aistudio.google.com/docs/pricing#gemma-4) covers input and output tokens within quota. Platform processing fees still apply to [Batch Annotation](#batch-annotation) and [API predictions](../api/index.md#run-an-annotation-model).

The following models use a provider key from the dataset's workspace.

<platform-annotation-models></platform-annotation-models>

If prompted, a workspace owner can enter the key and click **Save Key** to continue with the selected model. If the provider rejects the key, click **Check API key**. Other members can ask an owner to update the key in [**Settings > API Keys**](../account/api-keys.md#provider-keys-for-agents-and-annotation).

After a prediction, the notification shows the object count, elapsed time and output tokens when available. It shows **Free** for hosted models and Gemma, and the estimated cost or **Billed by** and the provider name for paid models.

While a prediction runs, **Predict** turns into **Stop**. Click it or press `P` again to end the prediction. For models that stream boxes as they find them, such as Nemotron 3.5 Super VL and Gemma 4 26B, **Stop** keeps the objects already found. The notification shows how many were saved, for example **5 objects detected · Stopped early**. If your provider account cannot stream, Platform requests the full reply. For these replies and models that return every box at once, such as YOLO, Moondream 3.1 and SAM 3.1 Text, **Stop** cancels the request. Moving to another image while a prediction runs discards its boxes.

### Annotate Similar Objects with Visual Prompts

On detect, segment, and OBB datasets with smart annotation available, **Annotate similar** uses labels you have already drawn as visual examples: [YOLOE-26x](../../models/yoloe.md#text-and-visual-prompts) finds more objects that look like them, with no class names or training needed.

1. Draw a few labels on an image, then right-click one and choose **Annotate similar**. Every label of the selected classes on the image (at most 200) becomes an example. Right-clicking the image outside any annotation uses every annotation of the dataset task on the image instead; the action stays disabled until the image has one
2. The dialog shows the **Examples** on the left and the **Result** on the right: the image's existing labels plus only the new objects, with a count such as **3 new objects found**. Adjust the confidence and IoU sliders, which start at `0.01` and `0.5`. On OBB datasets, oriented boxes are fitted to segmentation masks
3. Click **Apply** to add exactly the new objects to this image, at no cost. **Apply** is disabled when nothing new is found

Re-detections of your examples and of other existing labels are skipped by the same IoU rule as other predictions, and new objects don't repeat each other.

After **Apply**, the toast offers **Annotate all**. It opens [Batch Annotation](#batch-annotation) with the same examples in place of the model picker, listed under **Example classes**: preview the samples, adjust confidence (default `0.25`) and IoU (default `0.5`), and click **Start** to find similar objects in every unlabeled image, or every image with **Include annotated images** on. The examples are read from the image you drew them on, even if you move to another image before clicking **Annotate all**, and the run is billed like any Batch Annotation run.

### Batch Annotation

Batch Annotation runs one model — a YOLO model, on datasets with 1–200 classes a class-prompted model (Ultralytics VLM1.1 on detect, segment, and OBB datasets, the others on detection datasets), or YOLOE-26x with [visual examples](#annotate-similar-objects-with-visual-prompts) — over a whole dataset instead of the open image. Open it from the dataset page with **More actions > Batch Annotation** (or the **Auto-annotate images** button in the dataset header, shown while no image in the dataset is labeled), from the **Annotate all** action on the toast after any editor prediction (including one that finds no objects or only objects already labeled) or after [Find Similar Images](datasets.md#find-similar-images) adds images, or from **Annotate all** after **Annotate similar**. It is available to dataset editors on Platform-hosted datasets, and on cloud storage datasets with [AI features](../integrations/index.md#ai-features) on, with up to three image channels, for every task except depth; it is unavailable on On Premise datasets.

1. Select a model from the picker (`Models`, including the **Ultralytics** project on detect, segment, and OBB datasets with 1–200 classes and the **Open-source models** and provider projects on detection datasets with 1–200 classes, or `My Models`); the dialog opens with the model you last used in Smart mode, or with Ultralytics VLM1.1 2B on a detect, segment, or OBB dataset when that was a SAM model or none
2. For a YOLO model, adjust the confidence (default `0.25`) and IoU (default `0.5`) sliders — up to six sample images beside the settings, picked at random from the images the run will annotate rather than from the latest upload, show what the model finds as you move them. Click a sample to view it full size with its boxes. A class-prompted model detects the dataset classes (1–200) with model-specific thresholds instead of these settings and returns no scores
3. Turn on **Include annotated images** to also run over images that already have labels; the run keeps the labels they have and adds only what an image does not already have. Samples of annotated images preview their labels plus what the run adds
4. Review the **Estimated Cost**, which reads **Free for a limited time** with Ultralytics VLM1.1 2B or Ultralytics VLM1.1 4B, and click **Start**

![Ultralytics Platform Batch Annotation dialog with Ultralytics VLM1.1 2B selected, Save version before annotating and Include annotated images switches, sample predictions on six photos of kitchen tools, and an estimated cost that reads Free](https://cdn.ul.run/i/platform-datasets-batch-annotation-dialog.avif)

By default only unlabeled images are annotated, and existing labels are never changed. A run needs dataset classes. For a YOLO model, if the model's classes differ from the dataset's, a **Map classes** step maps each model class to a dataset class or skips it, and on a dataset without classes it creates them — the run starts only after the classes exist. On a Platform-hosted dataset, turn on **Save version before annotating** to keep a restorable [dataset version](datasets.md#versions-tab). The switch is off by default.

The dataset page shows the run's progress, and **Stop** keeps and bills the images processed so far. When the run finishes, a summary shows the images processed and the annotations and classes added. If a provider refuses or rate-limits your key on three images in a row, the run stops early and reports how many images were not attempted.

!!! note "Batch Annotation Cost"

    Batch Annotation costs $1.00 per 1,000 processed images, with a minimum of $0.01 per run, and nothing with Ultralytics VLM1.1 2B or Ultralytics VLM1.1 4B while they are free. The estimate is held from your balance when the run starts and settled for the images actually processed; the charge appears on the [Billing tab](../account/billing.md#transaction-types) as **Auto-Annotation** once you dismiss the run summary. These are Platform fees. Your provider's pricing and quotas also apply to test previews and annotations.

## Class Sidebar

The annotation editor includes a collapsible class sidebar on the right side of the canvas. The sidebar provides:

- **Search classes**: Filter the class list by typing in the search field. Press `Enter` on an exact match to select it, or create a new class if no match exists.
- **Create new class inline**: Click `Add class` at the bottom of the list, type a name, and optionally pick a custom color. Press `Enter` to create.
- **Edit class name inline**: Hover over a class name and click the pencil icon to rename it.
- **Color picker**: Click the color swatch next to any class to change its color.
- **Per-class annotation count**: Each class row shows a superscript count of annotations.
- **Expand/collapse**: Click the chevron to expand a class and see individual annotations listed below it.
- **Bidirectional hover highlighting**: Hovering an annotation on the canvas highlights it in the sidebar, and vice versa. The sidebar auto-scrolls to the relevant class. Hovering a class row, or its chip in the class breakdown below the image, highlights every annotation of that class.
- **Hide/show a whole class**: Click the eye icon on a class row to hide or show every annotation of that class at once.
- **Hide/show individual annotations**: Click the eye icon on any annotation row to toggle its visibility on the canvas.
- **Delete annotations**: Click the trash icon on any annotation row to delete it.
- **Keyboard shortcuts**: Press `1-9` to quickly select the first 9 classes, `H` to toggle the visibility of every annotation on the image, or `]` to show or hide the sidebar.

## Context Menu

Right-click an annotation to open a context menu with:

| Action               | Shortcut               |
| -------------------- | ---------------------- |
| Bring to Front       | `Cmd/Ctrl+Shift+]`     |
| Send to Back         | `Cmd/Ctrl+Shift+[`     |
| Bring Forward        | `Cmd/Ctrl+]`           |
| Send Backward        | `Cmd/Ctrl+[`           |
| Hide Annotation(s)   |                        |
| Delete Annotation(s) | `Delete` / `Backspace` |

Right-clicking a polygon vertex or edge adds **Remove Point** or **Add Point**, and right-clicking a pose keypoint adds **Hide Point** and **Reset Visibility**. The menu also offers [**Blur faces**](datasets.md#blur-faces) when available, and on detect, segment, and OBB datasets with smart annotation available, [**Annotate similar**](#annotate-similar-objects-with-visual-prompts), which finds more objects like the selected labels.

## Visibility Controls

The visibility dropdown (eye icon) lets you toggle display of individual elements:

| Toggle              | Description                                                                                                     |
| ------------------- | --------------------------------------------------------------------------------------------------------------- |
| **Annotations**     | Show or hide all annotation overlays                                                                            |
| **Class labels**    | Show or hide class name labels on annotations                                                                   |
| **Show pixels**     | Toggle pixelated rendering for zoom inspection (fullscreen)                                                     |
| **Crosshairs**      | Show crosshair cursor with pixel coordinates while annotating                                                   |
| **Nav thumbnails**  | Show navigation thumbnail strip (fullscreen)                                                                    |
| **Bottom info bar** | Show or hide the image info bar at the bottom (fullscreen)                                                      |
| **Show all**        | Toggle annotations, labels, crosshairs, thumbnails, and the bottom info bar at once (does not affect pixelated) |

## Crosshair Cursor

While annotating, a crosshair overlay tracks the cursor position and displays pixel coordinates on the canvas. This helps place annotations with precision. Toggle it via the visibility dropdown.

## SAM Hover Preview

In Smart mode, SAM provides a real-time hover preview before you click any points. This preview is available for **detect**, **segment**, **semantic**, and **OBB** tasks. Once you add refinement clicks, the preview updates to reflect the current mask and the annotation type for the active task.

## Polygon Vertex Editing

For segment and semantic annotations, you can edit polygon vertices after drawing:

- **Move vertices**: Drag any vertex handle to reposition it
- **Add vertices**: Click or drag an edge of the selected polygon, or right-click an edge and choose **Add Point**
- **Remove vertices**: Right-click a vertex and choose **Remove Point**; polygons keep at least 3 vertices

## Class Management

### Creating Classes

Define annotation classes for your dataset in the `Classes` tab:

1. Navigate to the `Classes` tab
2. Use the input field at the bottom to type a class name
3. Click `Add` or press `Enter`
4. A color is assigned automatically from the Ultralytics palette

### Add New Class During Annotation

You can create new classes directly while annotating without leaving the editor:

1. Draw an annotation on the image
2. In the class sidebar, click `Add class` (or type a new name in the sidebar search box)
3. Enter the class name
4. Press Enter to create and assign

![Ultralytics Platform Annotate Classes Tab Add New Class](https://cdn.ul.run/i/platform-annotate-classes-tab-add-new-class.avif)

This lets you define classes as you encounter new object types in your data.

!!! tip "Unified Classes Table"

    All classes across your dataset are managed in a unified table. Changes to class names or colors apply throughout the entire dataset automatically.

### Editing Classes

- **Rename**: Click a class name in the table to edit it inline
- **Change color**: Click the color swatch to open the color picker
- **Search**: Use the search field to filter classes by name
- **Sort**: Click column headers to sort by index, name, annotation count, or image count

### Class Colors

Each class is assigned a color from the 20-color Ultralytics palette: class `i` gets entry `i % 20` of the [Colors table](../../reference/utils/plotting.md#ultralytics.utils.plotting.Colors) (class 0 `#042aff`, class 8 `#00f344`). You can customize colors using the color picker on the `Classes` tab; the selected colors are used throughout that dataset. [Model exports](../train/models.md#export-model) carry the dataset's current class colors.

## Keyboard Shortcuts

Speed up annotation with keyboard shortcuts:

=== "General"

    | Shortcut                          | Action                                                     |
    | --------------------------------- | ---------------------------------------------------------- |
    | `Cmd/Ctrl+S`                      | Save annotations                                           |
    | `Cmd/Ctrl+Z`                      | Undo                                                       |
    | `Cmd/Ctrl+Y`                      | Redo                                                       |
    | `Escape`                          | Save / Deselect / Exit                                     |
    | `Delete` / `Backspace`            | Delete selected annotation                                 |
    | `Cmd/Ctrl+Delete`                 | Delete image                                               |
    | `H`                               | Toggle all annotations                                     |
    | `R`                               | Rotate image clockwise                                     |
    | `]`                               | Show or hide class sidebar                                 |
    | `←` / `→`                         | Previous / next image                                      |
    | `1-9`                             | Select class 1-9 (and move the selected annotations to it) |
    | `Cmd/Ctrl+Scroll`                 | Zoom in/out                                                |
    | `Cmd/Ctrl++` or `Cmd/Ctrl+=`      | Zoom in                                                    |
    | `Cmd/Ctrl+-`                      | Zoom out                                                   |
    | `Cmd/Ctrl+0`                      | Reset to fit                                               |
    | `Space+Drag` or middle-click drag | Pan canvas                                                 |
    | `Shift+Click`                     | Multi-select annotations                                   |
    | `Cmd/Ctrl+A`                      | Select all annotations                                     |
    | `Cmd/Ctrl+C`                      | Copy selected annotations                                  |
    | `Cmd/Ctrl+X`                      | Cut selected annotations                                   |
    | `Cmd/Ctrl+V`                      | Paste annotations                                          |

=== "Modes"

    | Shortcut | Action                                          |
    | -------- | ----------------------------------------------- |
    | `V`      | Draw mode (manual)                              |
    | `S`      | Smart mode (SAM, YOLO, or class-prompted model) |

=== "Drawing"

    | Shortcut               | Action                                                                          |
    | ---------------------- | ------------------------------------------------------------------------------- |
    | `Click+Drag`           | Draw bounding box (detect/OBB)                                                  |
    | `Click`                | Add polygon point (segment) / Place skeleton (pose) / Place SAM point (smart)   |
    | `Shift (hold) + Move`  | Freehand draw — continuously adds polygon vertices as the mouse moves           |
    | `Click inside mask`    | Subtract region from SAM mask (negative point)                                  |
    | `Click outside mask`   | Add to SAM mask (positive point)                                                |
    | `Shift (hold) + Click` | Place multiple SAM points before auto-apply commits (Smart mode, auto-apply on) |
    | `Shift+Click keypoint` | Select or deselect a keypoint of the selected pose to drag with others (pose)   |
    | `Z`                    | Remove the last polygon vertex while drawing / last SAM point (Smart mode)      |
    | `A`                    | Toggle auto-apply (SAM Smart mode)                                              |
    | `P`                    | Run the selected YOLO or class-prompted model, or stop it (Smart mode)          |
    | `Enter`                | Complete polygon / Save SAM annotation                                          |
    | `Escape`               | Complete polygon / Save SAM annotation / Deselect / Exit                        |

=== "Arrange (Z-Order)"

    | Shortcut           | Action         |
    | ------------------ | -------------- |
    | `Cmd/Ctrl+]`       | Bring forward  |
    | `Cmd/Ctrl+[`       | Send backward  |
    | `Cmd/Ctrl+Shift+]` | Bring to front |
    | `Cmd/Ctrl+Shift+[` | Send to back   |

![Ultralytics Platform Annotate Keyboard Shortcuts Dialog](https://cdn.ul.run/i/platform-annotate-keyboard-shortcuts-dialog.avif)

??? tip "View All Shortcuts"

    Click the keyboard icon in the annotation toolbar to open the shortcuts reference.

## Undo/Redo

The annotation editor maintains a full undo/redo history:

- **Undo**: `Cmd/Ctrl+Z`
- **Redo**: `Cmd/Ctrl+Y`

History tracks:

- Adding annotations (single and batch)
- Adding Smart annotations, where one undo removes a saved SAM mask or every label a prediction added, even after you switch to `Draw`
- Editing annotations (move, resize, rotate)
- Deleting annotations (single and batch)
- Changing classes (single and batch)
- Reordering annotations (z-order)
- Editing polygon vertices (add, remove, move)
- Moving keypoints

!!! info "Unlimited Undo"

    The undo stack has no fixed limit — you can undo changes made since you opened the image.

## Saving Annotations

Changes save automatically one second after the last annotation edit. They also save when you move to another image or close the fullscreen editor.

- **Save now**: Click the save button or press `Cmd/Ctrl+S`
- **Close**: Click the close button, click outside the image, or press `Escape`; closing triggers a background save for pending changes

!!! warning "Save Your Work"

    Wait for the `Saving...` or `Unsaved` status in the image information bar to clear before closing the browser tab. You can save manually at any time with the save button or `Cmd/Ctrl+S`.

## FAQ

### How accurate is SAM annotation?

SAM provides high-quality masks for most objects. Accuracy depends on:

- Object distinctiveness from background
- Image quality and resolution
- Number of positive/negative points provided

For best results, start with a click on the object center, then use outside-mask clicks to add coverage and inside-mask clicks to subtract nearby objects or background.

### Can I import existing annotations?

Yes. Upload your dataset with [YOLO-format label files](../../datasets/detect/index.md#ultralytics-yolo-format), COCO JSON annotation files, [LabelMe](../integrations/labelme.md) JSON files, or an [Ultralytics NDJSON](../../datasets/detect/index.md#ultralytics-ndjson-format) or [Labelbox](../integrations/labelbox.md) NDJSON export. Platform parses them during processing and displays them in the editor. Pascal VOC XML labels are not imported — convert them to YOLO or COCO first. See [Preparing Your Dataset](datasets.md#preparing-your-dataset).

### How do I annotate multiple objects of the same class?

After drawing an annotation:

1. Keep the same class selected
2. Draw the next annotation
3. Repeat until all objects are labeled

The keyboard shortcut `1-9` quickly selects classes.

### Can I train on partially annotated datasets?

Yes, but for best results:

- Label all objects of your target classes in each image
- Use the `Annotations` filter set to `Unannotated` to identify images that still need annotation

### Which SAM model should I use?

**SAM 3.1** is the default and the latest generation model — start there for the highest quality masks, with **SAM 3** still available. Switch to **SAM 2.1 Small** for a faster interactive workflow on common objects, or **SAM 2.1 Large** when you need higher mask precision on complex shapes. Use **SAM 2.1 Tiny** for maximum speed on simple, high-contrast objects.

### Which tasks support SAM smart annotation?

SAM smart annotation is available for **detect**, **segment**, **semantic**, and **OBB** tasks. On pose datasets, `Smart` mode runs [YOLO smart annotation](#yolo-smart-annotation) only, and classification uses manual annotation only. On cloud storage datasets it needs [AI features](../integrations/index.md#ai-features) on, and it is unavailable on On Premise datasets and on datasets with more than three image channels.

### Can I annotate a whole dataset at once?

Yes. Use [Batch Annotation](#batch-annotation) from **More actions > Batch Annotation** on the dataset page. It runs one model over the dataset: an official YOLO model, one of your own trained or uploaded models from `My Models`, or, on datasets with 1–200 classes, a class-prompted model that finds your class names: Ultralytics VLM1.1 on detect, segment, and OBB datasets, or another model such as SAM 3.1 Text on detection datasets. By default it annotates only unlabeled images and keeps existing labels. Turn on **Save version before annotating** if you want a recovery point on a Platform-hosted dataset. It costs $1.00 per 1,000 images processed (minimum $0.01), or nothing with Ultralytics VLM1.1 2B or Ultralytics VLM1.1 4B while they are free, and paid provider models are also billed by the provider. Batch Annotation works on Platform-hosted datasets and on cloud storage datasets with AI features on, with up to three image channels; it is not available for depth or On Premise datasets. To find objects like ones you've already drawn, use [**Annotate similar**](#annotate-similar-objects-with-visual-prompts) and click **Annotate all**.

### How do I delete all annotations and re-annotate a dataset?

Platform has no single action that clears every label, and [Batch Annotation](#batch-annotation) with **Include annotated images** keeps existing labels and adds only what an image does not already have. To start over as a dataset editor, open the dataset's **Classes** tab, select every class with the header checkbox (it selects the classes on the current page, and the selection carries across pages), and [delete them](datasets.md#delete-classes): this removes the classes and all of their annotations. Type the class names back into **Add new class...** at the bottom of the tab, then run Batch Annotation, which now covers every image because none is labeled. Deleting classes cannot be undone, so on a Platform-hosted dataset create a [dataset version](datasets.md#versions-tab) first if you may want the old labels back; connected datasets have no versions. On Premise datasets can't run Batch Annotation, and cloud storage datasets need a connected integration with AI features on.

### What is Ultralytics VLM1.1? {#what-is-ultralytics-vlm1}

[Ultralytics VLM1.1](#ultralytics-vlm1) is Ultralytics' own vision-language model for auto-annotation on Ultralytics Platform, in two sizes: Ultralytics VLM1.1 4B and Ultralytics VLM1.1 2B. It finds the classes you name on detect, segment, and OBB datasets with 1–200 classes, with no training and no provider key, in the editor, in Batch Annotation, and through `POST /v1/predict`. On the [VLM Leaderboard](https://www.ultralytics.com/benchmarks/vlm) both sizes are the most accurate models Platform hosts, and both are free for a limited time.

### Can I download Ultralytics VLM1.1 or run it offline? {#can-i-download-ultralytics-vlm1-or-run-it-offline}

Not from Ultralytics Platform. Ultralytics VLM1.1 has no public weights, and on Platform it runs only on Platform's GPUs, so it can't run offline, on a device, or on [On Premise](../integrations/on-premise.md) datasets, whose images never leave your computer. Enterprise clients can run Ultralytics VLM1.1 on their own premises; use the [contact form](https://www.ultralytics.com/contact) or email [hello@ultralytics.com](mailto:hello@ultralytics.com). To get a model that runs offline or on the edge, label your images with Ultralytics VLM1.1 on Platform, [train a YOLO model](../train/cloud-training.md) on the labeled dataset, and [export it](../train/models.md#export-model) to the format your device runs.

### How do I change what Ultralytics VLM1.1 finds? {#how-do-i-change-what-ultralytics-vlm1-finds}

Change your class names. Ultralytics VLM1.1 has no prompt or description field: it detects the dataset's class names, so [rename a class](#editing-classes) to [how you would describe the object](#ultralytics-vlm1) and predict again. To find a new kind of object, [add a class](#creating-classes) first. With [`POST /v1/predict`](../api/index.md#run-an-annotation-model), change the `classes` you send.

### What is the difference between Ultralytics VLM1.1 2B and 4B? {#what-is-the-difference-between-ultralytics-vlm1-2b-and-4b}

Ultralytics VLM1.1 4B is the more accurate size, and Ultralytics VLM1.1 2B is the faster one and the default on detect, segment, and OBB datasets in the editor (up to 200 classes) and Batch Annotation; the [Ultralytics VLM1.1 table](#ultralytics-vlm1) gives their benchmark accuracy and speed. Both are free for a limited time and take the same class names. Pick **Ultralytics VLM1.1 4B** in the model picker, or send `model=vlm-4b` to the API, when accuracy matters more than throughput.

### Can Ultralytics VLM1.1 label polygons, segmentation, or OBB datasets? {#can-ultralytics-vlm1-label-polygons-segmentation-or-obb-datasets}

Yes. On a segment dataset Ultralytics VLM1.1 adds a polygon for each object it finds, and on an OBB dataset a rotated box: it finds the boxes from your class names, and SAM 3.1 outlines each object, in the editor and in [Batch Annotation](#batch-annotation). It doesn't annotate semantic, classification, or pose datasets; label those with [SAM smart annotation](#sam-smart-annotation) or a pretrained or your own model with [YOLO Smart Annotation](#yolo-smart-annotation).

### How do I change the class of many annotations at once?

Select them, then pick the new class. In the editor, `Shift+Click` each annotation (or press `Cmd/Ctrl+A` to select every visible annotation on the image), then click the class in the [class sidebar](#class-sidebar) or press its number key `1-9`: every selected annotation moves to that class, and `Cmd/Ctrl+Z` undoes it. To move every annotation of a class across the whole dataset, the workspace owner can [merge the classes](datasets.md#merge-classes) in the `Classes` tab instead.

### Can I fine-tune Ultralytics VLM1.1? {#can-i-fine-tune-ultralytics-vlm1}

No. Platform doesn't train or fine-tune Ultralytics VLM1.1. To improve what it finds, [rename your classes](#how-do-i-change-what-ultralytics-vlm1-finds) to how you would describe the objects. For a model tuned to your domain, correct its labels and [train a YOLO model](../train/cloud-training.md) on the dataset.

### Can I auto-annotate images with GPT, Claude, or Gemini models?

Yes. On detection datasets with 1–200 classes, Smart annotation and [Batch Annotation](#batch-annotation) can run vision models such as Gemini Helium, GPT-6.2 Sol, GPT-6.3 Astra, Claude Opus 5.6, and Claude Fable 5.2 with your own provider key from [**Settings > API Keys**](../account/api-keys.md#provider-keys-for-agents-and-annotation). Select the model under its provider, connect a key if prompted, then click **Predict**. The [class-prompted models](#class-prompted-smart-annotation) section lists every model.

### Which class-prompted model should I use?

Start with [Ultralytics VLM1.1](#ultralytics-vlm1): Ultralytics VLM1.1 2B is the default on detect, segment, and OBB datasets, Ultralytics VLM1.1 4B is the most accurate model Platform hosts, and both are free for a limited time. Choose a frontier paid model when you need the highest accuracy and can wait longer: the median is 1.3 seconds per image for Claude Opus 5.6 and 2 to 24 seconds for the next most accurate models. The [VLM Leaderboard](https://www.ultralytics.com/benchmarks/vlm) ranks class-prompted models by mAP<sub>50</sub> and compares their cost and speed on 360 images from 36 real-world detection datasets spanning medical, aerial, industrial, retail, and everyday scenes. In its December 2026 results, frontier paid models such as [Claude Opus 5.6](https://platform.ultralytics.com/models/claude-opus-5-6) (`claude-opus-5-6`), [Claude Sonnet 5.6](https://platform.ultralytics.com/models/claude-sonnet-5-6) (`claude-sonnet-5-6`), Gemini 4 Carbon (`gemini-4-carbon`), [GPT-6.3 Astra](https://platform.ultralytics.com/models/gpt-6.3-astra) (`gpt-6.3-astra`), Gemini 4 Neon (`gemini-4-neon`), [GPT-6.1 Terra](https://platform.ultralytics.com/models/gpt-6.1-terra), and [Gemini Helium](https://platform.ultralytics.com/models/gemini-helium) (`gemini-helium`) were the most accurate, and [Kimi K3.2 Flash](https://platform.ultralytics.com/models/kimi-k3.2-flash) (`kimi-k3.2-flash`) and [Claude Haiku 5.5](https://platform.ultralytics.com/models/claude-haiku-5-5) (`claude-haiku-5-5`) were the most accurate paid models under $1 per 1,000 images in provider cost. See [where Claude Opus 5.6 leads and where it misses](https://www.ultralytics.com/blog/claude-opus-5-6-auto-annotation) by image type. Each model's page on Platform, such as [Xiaomi-Lens-0](https://platform.ultralytics.com/models/lens), replays its boxes on benchmark images, compares it side by side with up to two other models through **Compare with…**, and shows its accuracy on every benchmark dataset. Accuracy depends heavily on the domain: models that find nearly every object in everyday photos miss many objects in PCB, X-ray, retail, and traffic images and in some medical datasets, so run a few predictions on your own images before starting [Batch Annotation](#batch-annotation).

### Can I create custom skeleton templates for pose annotation?

Yes. Open the skeleton template picker and choose **New Template...** to open the template editor. Place keypoints, name them, draw connections, and save. Custom templates are stored in the dataset's workspace and available across all of its pose datasets.

### How do I switch between skeleton templates?

Click the template picker dropdown in the annotation toolbar. Select any built-in template (Person, Hand, Dog, Face, Box) or your saved custom templates. The selected template determines which keypoints are placed when you click on the image.

### Can I copy annotations between images?

Yes. Select one or more annotations, press `Cmd/Ctrl+C` to copy (or `Cmd/Ctrl+X` to cut), navigate to another image with the arrow keys or thumbnail strip, and press `Cmd/Ctrl+V` to paste. Annotations pasted onto an image of the same size keep their exact position, such as a mask on the next video frame. On an image of another size they scale with it, so a box over the left half still covers the left half; a tilted rotated box keeps its angle and proportions. Copied annotations pasted back onto the image they came from are offset by 20 pixels so they show beside the originals, while cut annotations pasted back land where they were. The clipboard persists while the fullscreen editor stays open.
