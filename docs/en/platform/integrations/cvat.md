---
plans: [free, pro, enterprise]
comments: true
description: Import CVAT Online projects and tasks into Ultralytics Platform with an access token as YOLO detect, segment, classify, pose, or OBB datasets, or upload a self-hosted CVAT export.
keywords: Ultralytics Platform, CVAT, CVAT import, CVAT Online, CVAT to YOLO, CVAT access token, CVAT for images 1.1, CVAT export, Ultralytics YOLO format, dataset import, annotation, integrations, YOLO, computer vision
title: CVAT Dataset Import - Ultralytics Platform
---

# CVAT Integration

The CVAT integration imports the projects and standalone tasks you select from [CVAT](https://www.cvat.ai/) Online (`app.cvat.ai`) into [Ultralytics Platform](https://platform.ultralytics.com), one dataset per project or task with its boxes, polygons, masks, skeletons, or tags, so you can edit the labels, train YOLO models, and deploy them without exporting a file. Self-hosted CVAT projects come in through an [export upload](#import-from-self-hosted-cvat) instead.

## Import from CVAT

1. Go to **Settings > [Integrations](index.md)** and select **CVAT** from the integration list.
2. Paste a CVAT [personal access token](https://docs.cvat.ai/docs/api_sdk/access_tokens/) into **CVAT API Key** and click **Connect**. Only a workspace owner can enter a token. If the workspace has a [saved CVAT token](../account/api-keys.md#provider-keys-for-agents-and-annotation), the preview opens with it automatically.
3. Review the **Import from CVAT** preview:
    - A table of the supported projects and standalone tasks (name, task, images), with nothing selected by default; select the new ones you want to import, or click a name to open it in CVAT
    - Already-imported projects and tasks shown as dimmed, unselectable rows with an **Already imported** tooltip
    - A count of projects and tasks whose labels aren't [supported](#supported-label-types)
    - Your storage usage
4. Click **Import N** to import the N selected projects and tasks.

The preview stays open after an import. Started and already-imported rows remain visible but cannot be selected, while rows that could not be started stay selected for a retry. Click **Connect** again to refresh the preview.

![Ultralytics Platform CVAT Dataset Import](https://cdn.ul.run/i/platform-cvat-dataset-import.avif)

A task that belongs to a project imports with that project, so only projects and tasks outside any project are listed. Each one becomes a dataset named after it, which takes the workspace's [default dataset visibility](../account/settings.md#default-visibility) and appears in your [Datasets](../data/datasets.md) list immediately with a `processing` status. Platform asks CVAT for a fresh **CVAT for images 1.1** export, downloads the images, and marks the dataset ready once its images and annotations finish importing.

Any workspace editor can run the import with the token the owner saved; without one, the panel says the workspace owner can add the CVAT key. If some projects or tasks can't be started, the rest still import and the notification after you confirm names the first failure and its reason.

## Supported Label Types

Platform reads the label types of each project or standalone task and maps them to a [YOLO task](../data/index.md#supported-tasks):

| CVAT label types                                           | Platform task                                                                                                         |
| ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `rectangle` (or `any`)                                     | [Detect](../../datasets/detect/index.md), or [OBB](../../datasets/obb/index.md) when any box in the export is rotated |
| Any `polygon`, `ellipse`, or `mask`, with or without boxes | [Segment](../../datasets/segment/index.md)                                                                            |
| Only `tag` (or `tag` with `any`)                           | [Classify](../../datasets/classify/index.md)                                                                          |
| Only `skeleton`                                            | [Pose](../../datasets/pose/index.md)                                                                                  |

Tags beside shapes, skeletons beside other label types, and projects with only `points`, `polyline`, or `cuboid` labels, or no labels, are left out of the preview and counted as unsupported.

- **Task from the annotations**: the preview forecasts each row's task from its label types, and the import sets it from the annotations drawn: Segment when any polygon, ellipse, or mask is drawn (`any` labels included; its boxes then become polygons), else OBB when any box is rotated, so a project with polygon, ellipse, or mask labels that holds only boxes so far imports as Detect or OBB.
- **Ellipses and masks**: ellipses become 32-point polygons, and masks become polygons. A mask whose bounding box covers more than 8192 × 8192 pixels is skipped.
- **Grouped shapes**: shapes that share a CVAT group become one object, named after its largest shape.
- **Skeletons**: keypoints follow the skeleton's point order. A missing point, or one marked outside in CVAT, becomes `0, 0, 0`, a point beyond the image edge is clipped to it, and an occluded point gets visibility 1. Skeleton labels with different point counts fail the import.
- **Tags**: each image's one tag is its class, and an untagged image imports unlabeled. An image with several tags fails the import.
- **Skipped shapes**: polylines, points, and cuboids are not imported, and their labels don't become classes.
- **Classes**: every other label in the project or task becomes a class, even one with no annotations yet.
- **Splits**: a project's **Train**, **Validation**, and **Test** subsets become the `train`, `val`, and `test` splits, and any other subset becomes `train`. A standalone task's export has no subsets, so it, like a project without a **Validation** subset, gets about 20% of its train images (the labeled ones for Classify) moved to `val` automatically, as for [any upload without a validation split](../data/datasets.md#how-does-platform-split-my-images-into-train-val-and-test).

## Images

Platform requests the export with **Save images** turned on. When your CVAT plan can't export images, it exports the annotations only and downloads each frame from CVAT instead, so the import works on every CVAT plan. Video tasks import as one image per frame. Frames CVAT can't serve, because they are missing or too large, are skipped and counted in the import summary, while the rest of the project imports.

CVAT builds each export in the background. Platform waits up to 15 minutes for it, after which the import fails with `CVAT's export of this project timed out` (or `task`). Import it again later, or on its own.

## Storage

The preview lists each row's image count, but CVAT can't report sizes before the images are downloaded, so it blocks the import only when your storage is full. Each project or task in one import gets an equal share of the free storage, capped by your plan's per-import size limit. Import a large project on its own to give it all the free space. Imported images count against your [storage](../account/billing.md).

## Re-running the Import

Run the import again any time to pick up projects and tasks you've added in CVAT. Each one imports once per workspace: already-imported rows are skipped, so re-running never creates duplicates. An import is a one-time copy, and later changes in CVAT don't sync to the dataset.

A project or task whose import failed is listed with the new ones, and importing it again retries it in the same dataset.

!!! warning "Trashed imports still count as imported"

    A dataset you moved to [Trash](../account/trash.md) still counts as imported. To import a project or task again from scratch, for example to pick up annotations changed in CVAT, delete its dataset permanently first.

## Troubleshooting

| Message                                                                             | What to do                                                                                                                                                               |
| ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `CVAT rejected the saved key. Add it again in Settings → API Keys and import again` | The token was revoked or expired. The workspace owner creates a new token in CVAT and connects with it; then import again.                                               |
| `CVAT refused the export. Check that you can export this project or task`           | Your CVAT account isn't allowed to export the project or task. A project in a CVAT organization can also fail this way, because Platform doesn't select an organization. |
| `CVAT couldn't export this project` (or `task`)                                     | CVAT's export job failed. Check that the project exports in CVAT itself, then import again.                                                                              |

## Import from Self-Hosted CVAT

The connected import reads CVAT Online only. For a self-hosted CVAT, or an export you already have, use **Import an exported dataset** on the same page:

1. **Export from CVAT.** Open your task and choose **Actions > Export task dataset** (from a project it is **Actions > Export dataset**, and from a job **Menu > Export job dataset**).
2. **Pick the format.** Choose **CVAT for images 1.1**, which carries every supported label type, or the **[Ultralytics YOLO](https://docs.cvat.ai/docs/dataset_management/formats/format-yolo-ultralytics/)** format matching your task.
3. **Turn on Save images**, name the `.zip`, and click **OK**. Without it the archive holds only labels, so add your images before uploading: an `images/` folder beside `annotations.xml` for CVAT for images, or one that mirrors `labels/` for Ultralytics YOLO.
4. **Download the archive.** The export runs in the background — collect it from CVAT's [Requests](https://docs.cvat.ai/docs/workspace/requests-page/) page when it finishes.
5. **Upload to Platform.** [Create a new dataset](../data/datasets.md) from the ZIP.
6. **Train.** [Edit the annotations](../data/annotation.md), [train](../train/index.md), and [deploy](../deploy/index.md) without leaving the workspace.

An uploaded CVAT for images 1.1 export is converted the same way as the [connected import](#supported-label-types), but its task comes from the annotations drawn rather than the label types. A tag export with no subsets keeps every image in `train`, so training stops with `Dataset has no labeled validation images`. Put the tasks in a project with a **Validation** subset before exporting, or use the connected import, which splits them automatically.

### Export with the CLI

[CVAT's CLI](https://docs.cvat.ai/docs/api_sdk/cli/) exports the same archive from a terminal:

```bash
pip install cvat-cli
cvat-cli --server-host https://cvat.example.com project export-dataset --format "CVAT for images 1.1" --with-images yes 104 dataset.zip
```

Replace the server address with your CVAT host and `104` with your project ID. `--with-images yes` is the CLI equivalent of the **Save images** switch.

### Choosing an Export Format

CVAT offers [many export formats](https://docs.cvat.ai/docs/dataset_management/formats/). These matter here:

| CVAT Format             | Works  | Notes                                                                                                                                                                                                 |
| ----------------------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **CVAT for images 1.1** | Best   | One format for boxes, rotated boxes, polygons, ellipses, masks, skeletons, and tags, with label names                                                                                                 |
| **Ultralytics YOLO**    | Yes    | Ships `data.yaml`, so label names come across; pick the variant matching your task                                                                                                                    |
| **COCO 1.0**            | Yes    | A mix of polygons and boxes imports as segment, with each box converted to a 4-corner polygon, or as detect when [fewer than 1 in 20 labels are polygons](../data/datasets.md#preparing-your-dataset) |
| **COCO Keypoints 1.0**  | Yes    | Imports as a pose dataset, with the keypoint count taken from the most common shape                                                                                                                   |
| **YOLO 1.1**            | Partly | Boxes import, but its `obj.names` file is not read — classes arrive as `class0`, `class1`, …                                                                                                          |
| **CVAT for video 1.1**  | No     | Its shapes are stored as tracks, which aren't read; the images import without annotations                                                                                                             |

COCO exports store masks as crowd regions (`"iscrowd": 1`), which Platform skips, so export masks with CVAT for images or Ultralytics YOLO Segmentation instead. Pascal VOC XML labels aren't read either: the images import without annotations.

## FAQ

### How do I import a CVAT project into Ultralytics Platform?

Open **Settings > Integrations > CVAT**. The workspace owner connects a CVAT Online access token once; then any editor selects the projects or tasks in the preview and clicks **Import N**. Each one becomes a dataset with its annotations, ready to edit and train. For self-hosted CVAT, export **CVAT for images 1.1** with **Save images** on and upload the ZIP instead.

### Do I need a paid CVAT plan?

No. When your CVAT plan can't export images, Platform exports the annotations only and downloads the images from CVAT itself. The **Save images** limit only matters when you export a file yourself for upload.

### Which CVAT annotations import?

Boxes import as a detect dataset, or OBB once any box is rotated. Polygons, ellipses, and masks import as segment, tags as classify, and skeletons as pose. Polylines, points, and cuboids are skipped, and a project mixing tags with shapes can't be imported.

### Do changes in CVAT sync to Platform?

No. An import is a one-time copy. To pick up changes, permanently delete the dataset and import the project again, or keep editing the labels in Platform's [annotation editor](../data/annotation.md).

### Can I import from self-hosted CVAT?

Not with the connection, which reads CVAT Online only. Export **CVAT for images 1.1** from your server with **Save images** on, or with `cvat-cli`, and upload the ZIP as a new dataset; Platform converts it the same way. A tag export needs a **Validation** subset, as [Import from Self-Hosted CVAT](#import-from-self-hosted-cvat) explains.
