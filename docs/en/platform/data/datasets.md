---
plans: [free, pro, enterprise]
title: Dataset Management
comments: true
description: Upload, browse, split, version, and export computer vision datasets in Ultralytics Platform, with YOLO, COCO, NDJSON, and video import, automatic statistics, and downloads of filtered images.
keywords: Ultralytics Platform, datasets, dataset management, dataset versioning, train val test split, split redistribution, merge datasets, download dataset images, YOLO, data upload, training data, computer vision, machine learning
---

# Datasets

[Ultralytics Platform](https://platform.ultralytics.com) datasets hold the images, labels, and splits that make up your [training data](https://www.ultralytics.com/glossary/training-data). After upload, the platform processes images, labels, and statistics automatically.

A dataset is marked ready to train once processing has completed and it has at least one image in the `train` split, at least one image in either the `val` or `test` split, and at least one labeled image. The dataset header shows a `Ready` badge when all three conditions are met, and a `Not Ready` badge otherwise — click the badge to see exactly which condition is missing. The badge counts images per split and labeled images, whatever task their labels are for (for depth, images with a paired depth map), so when you open the training dialog Platform also runs the checks **Start Training** does: a dataset other than depth needs class names (and a pose dataset a keypoint shape); a detect, segment, semantic, pose, or OBB dataset needs at least one label in its `train` split that its task can train on (a box or rotated box for detect, a polygon rather than a box for segment and semantic); the `train` and `val` or `test` splits each need an image that processed without errors; a classification dataset needs labeled images in both; and a depth dataset needs depth-paired images (1 in `train`, 2 in `val`). If a check fails, the dialog shows the reason and keeps **Start Training** disabled, even when the badge reads `Ready`.

## Collect Images with Agents

Use [Agents](../agents.md#collect-images-for-review) to filter a split by annotation status or class, then route images to another dataset based on model predictions. For example, collect unannotated images where YOLO detects a person.

The destination **Dataset** block defaults to **Images only**, which copies unlabeled images into `train`. With compatible datasets you can edit, choose **All annotations** or **Selected class only** to keep existing labels and the original split. Existing copies are skipped. Review the results in the [annotation editor](annotation.md).

## Upload Dataset

Ultralytics Platform accepts images, videos, archives, and NDJSON files.

!!! tip "Already have data elsewhere?"

    If you already have datasets in [Roboflow](../integrations/roboflow.md), hosted [Label Studio](../integrations/label-studio.md), or [CVAT](../integrations/cvat.md) Online, use [Integrations](../integrations/index.md) to import them directly — no manual export or re-upload needed. Data in [Google Cloud Storage](../integrations/google-cloud-storage.md), [Amazon S3](../integrations/amazon-s3.md), or [Azure Blob Storage](../integrations/azure-blob-storage.md) can be used in place through **Cloud storage**. Enterprise workspaces can use [On Premise](../integrations/on-premise.md) to index and train on local data without sending pixels to Platform.

### Supported Formats

=== "Images"

    | Format | Extensions      | Notes                    | Max Size |
    | ------ | --------------- | ------------------------ | -------- |
    | JPEG   | `.jpg`, `.jpeg` | Most common, recommended | 50 MB    |
    | PNG    | `.png`          | Supports transparency    | 50 MB    |
    | WebP   | `.webp`         | Modern, good compression | 50 MB    |
    | BMP    | `.bmp`          | Uncompressed             | 50 MB    |
    | TIFF   | `.tiff`, `.tif` | High quality             | 50 MB    |
    | HEIC   | `.heic`         | iPhone photos            | 50 MB    |
    | AVIF   | `.avif`         | Next-gen format          | 50 MB    |
    | JP2    | `.jp2`          | JPEG 2000                | 50 MB    |
    | DNG    | `.dng`          | Raw camera               | 50 MB    |
    | MPO    | `.mpo`          | Multi-picture object     | 50 MB    |

=== "Videos"

    During processing, Platform samples video frames at 1 FPS — up to 100 frames per video — and stores each frame as a WebP image named `<video>_frame_001.webp`. For longer videos, the sampling interval widens so the result stays within 100 frames. The container and codec must be decodable by Platform — see [Video Codec Support](#video-codec-support).

    | Format | Extensions | Extraction            | Max Size |
    | ------ | ---------- | --------------------- | -------- |
    | MP4    | `.mp4`     | 1 FPS, max 100 frames | 1 GB     |
    | WebM   | `.webm`    | 1 FPS, max 100 frames | 1 GB     |
    | MOV    | `.mov`     | 1 FPS, max 100 frames | 1 GB     |
    | MKV    | `.mkv`     | 1 FPS, max 100 frames | 1 GB     |
    | M4V    | `.m4v`     | 1 FPS, max 100 frames | 1 GB     |

    !!! info "Video Frame Extraction"

        A 60-second video produces up to 60 WebP frames. For videos longer than 100 seconds, frames are sampled at a wider interval so the result stays within 100 frames.

    AVI is not accepted and is excluded from the upload picker. Re-wrap AVI footage as MP4 before uploading.

=== "Archives"

    Archives are extracted and processed automatically. Archives can also be nested inside a folder structure, and a single archive can mix images, videos, and labels, or carry the `depth/` tree of a [depth dataset](../../datasets/depth/index.md#depth-map-format).

    | Format | Extensions              | Notes             | Free  | Pro   | Enterprise |
    | ------ | ----------------------- | ----------------- | ----- | ----- | ---------- |
    | ZIP    | `.zip`                  | Most common       | 10 GB | 20 GB | 50 GB      |
    | TAR    | `.tar` `.tar.gz` `.tgz` | Compressed or raw | 10 GB | 20 GB | 50 GB      |
    | NDJSON | `.ndjson`               | Dataset export    | 10 GB | 20 GB | 50 GB      |

    Password-protected (encrypted) archives are rejected — re-create the archive without a password.

### Video Codec Support

The file extension alone isn't enough: a video can still fail if its codec cannot be decoded during processing.

!!! tip "Use H.264 MP4"

    H.264 video in an MP4 container has the broadest decoder support and is the safest choice. If a video won't process, re-encode it with [FFmpeg](https://ffmpeg.org/):

    ```bash
    ffmpeg -i input.mov \
      -c:v libx264 -pix_fmt yuv420p \
      -c:a aac -movflags +faststart \
      output.mp4
    ```

### Preparing Your Dataset

The Platform supports [Ultralytics YOLO](../../datasets/detect/index.md#ultralytics-yolo-format), [COCO](https://cocodataset.org/#format-data), [LabelMe](../integrations/labelme.md) JSON, [semantic PNG masks](../../datasets/semantic/index.md#png-mask-format), [depth datasets](../../datasets/depth/index.md#depth-map-format), [Ultralytics NDJSON](../../datasets/detect/index.md#ultralytics-ndjson-format) and [Labelbox](../integrations/labelbox.md) NDJSON, and raw (unannotated) uploads:

=== "YOLO Format"

    Use the standard YOLO directory structure with a `data.yaml` file:

    ```text
    my-dataset/
    ├── images/
    │   ├── train/
    │   │   ├── img001.jpg
    │   │   └── img002.jpg
    │   └── val/
    │       ├── img003.jpg
    │       └── img004.jpg
    ├── labels/
    │   ├── train/
    │   │   ├── img001.txt
    │   │   └── img002.txt
    │   └── val/
    │       ├── img003.txt
    │       └── img004.txt
    └── data.yaml
    ```

    The YAML file defines your dataset configuration:

    ```yaml
    # data.yaml
    train: images/train
    val: images/val

    names:
        0: person
        1: car
        2: dog
    ```

=== "COCO Format"

    Use JSON annotation files with the standard [COCO structure](https://cocodataset.org/#format-data):

    ```text
    my-coco-dataset/
    ├── train/
    │   ├── _annotations.coco.json
    │   ├── img001.jpg
    │   └── img002.jpg
    └── val/
        ├── _annotations.coco.json
        ├── img003.jpg
        └── img004.jpg
    ```

    The JSON file contains `images`, `annotations`, and `categories` arrays:

    ```json
    {
        "images": [{ "id": 1, "file_name": "img001.jpg", "width": 640, "height": 480 }],
        "annotations": [{ "id": 1, "image_id": 1, "category_id": 0, "bbox": [100, 50, 200, 300] }],
        "categories": [{ "id": 0, "name": "person" }]
    }
    ```

    COCO annotations are automatically converted during upload. Detection (`bbox`), segmentation (`segmentation` polygons or RLE masks), and pose (`keypoints`) tasks are supported, and an object stored as several polygons or separate mask regions is joined into one polygon. Classes are matched across annotation files by category name, so split files that number their categories differently keep each label on the class its own file names, and category IDs are remapped to a dense 0-indexed sequence. For converting between formats, see [format conversion tools](../../datasets/detect/index.md#port-or-convert-label-formats).

=== "Semantic Masks"

    Semantic archives keep images and grayscale PNG masks in parallel `images/` and `masks/` folders, where each mask
    pixel is a class ID and `255` marks ignored pixels. Platform converts every mask into polygon labels at import, so
    the dataset behaves like any other semantic dataset in the editor, exports, and training.

    ```text
    my-semantic-dataset/
    ├── data.yaml
    ├── images/{train,val}/scene.png
    └── masks/{train,val}/scene.png
    ```

    ```yaml
    train: images/train
    val: images/val
    masks_dir: masks # optional when the folder is named masks/
    names: { 0: road, 1: car }
    label_mapping: { 7: 0, 26: 1 } # optional: source pixel IDs to class IDs
    ```

    Masks pair with images by relative path and stem and must match the image size. Pixel values not listed in
    `label_mapping` are kept as class IDs, and `255` or values mapped to `ignore_label` receive no polygon. Images
    without a matching mask are skipped and counted as `invalid semantic mask` in the import summary. Masks take
    precedence in a semantic dataset; when a new dataset's archive also carries YOLO `.txt` or COCO labels for another
    task, those labels set the task and the masks are ignored. Connected cloud storage does not accept this layout. See
    the [PNG mask format](../../datasets/semantic/index.md#png-mask-format).

=== "Depth"

    Depth archives keep RGB images and paired targets in parallel `images/` and `depth/` folders. Targets may be
    floating-point NPY arrays in meters or plain uint16 grayscale PNGs. PNG values are divided by `depth_scale`, which
    defaults to `1000` (millimeters); no PNG metadata is required.

    ```text
    my-depth-dataset/
    ├── data.yaml
    ├── images/{train,val}/scene.jpg
    └── depth/{train,val}/scene.png  # or scene.npy
    ```

    ```yaml
    train: images/train
    val: images/val
    nc: 1
    names: { 0: depth }
    depth_scale: 1000 # PNG value 1000 = 1 meter
    ```

    Files pair by stem. Depth maps may use a smaller resolution than their RGB images when the aspect ratio matches.
    See the [depth dataset format](../../datasets/depth/index.md#depth-map-format).

=== "Classification Layouts"

    Classification uploads are auto-detected from common folder layouts:

    ```text
    split/class/image.jpg
    class/split/image.jpg
    class/image.jpg
    ```

    Example:

    ```text
    my-classify-dataset/
    ├── train/
    │   ├── cats/
    │   └── dogs/
    └── val/
        ├── cats/
        └── dogs/
    ```

    Each image takes its split from a folder above its class folder whose name starts with `train`, `val` or `test` (so `train2017/` counts as `train`), or, in the `class/split/image.jpg` layout, from the split folder inside the class folder. A class folder is never read as a split, so classes such as `valve`, `test_tube` or `train_station` stay in the split their parent folder names. A flat `class/image.jpg` archive puts every image in `train` and creates no `val` split, so before training move some images with [bulk move-to-split](#bulk-move-to-split) or [split redistribution](#split-redistribution).

=== "NDJSON"

    Ultralytics NDJSON exports can be uploaded directly back into Platform. This is useful for moving datasets between workspaces while preserving metadata, classes, splits, and annotations.

!!! tip "Raw Uploads"

    **Raw**: Upload unannotated images (no labels). Useful when you plan to annotate directly on the platform using the [annotation editor](annotation.md).

!!! tip "Flat Directory Structure"

    You can also upload images without explicit split folders. Platform respects the active split target during upload. If no split target is set and the upload leaves `val` empty — or with fewer than two paired maps for depth — non-classify datasets automatically move train images to `val` so the dataset is immediately trainable. Classification datasets are skipped because they use directory-based splits. You can always reassign images later with [bulk move-to-split](#bulk-move-to-split) or [split redistribution](#split-redistribution).

!!! tip "Format Auto-Detection"

    The format is detected automatically: datasets with a `data.yaml` containing `names`, `train`, or `val` keys are treated as YOLO. Datasets with COCO JSON files (containing `images`, `annotations`, and `categories` arrays) are treated as COCO. Without a COCO file, per-image [LabelMe](../integrations/labelme.md) JSON files (containing `shapes` and `imagePath`) are read as LabelMe annotations. `.ndjson` exports are imported as Ultralytics NDJSON, or as [Labelbox](../integrations/labelbox.md) exports when their rows carry a `data_row` key. Datasets with only images and no annotations are treated as raw.

    When an archive contains several YAML files, Platform prefers standard names (`data.yaml`, `data.yml`, `dataset.yaml`, `dataset.yml`) closest to the archive root. Keep one clearly named YAML per archive to avoid ambiguity.

    When a YOLO or COCO archive mixes boxes and polygons, a new dataset becomes a segment dataset if at least 1 in 20 labels is a polygon (for YOLO, of the first 100 label rows). With fewer, it becomes a detect dataset, which doesn't show or train on the polygons.

    In new imports into a segment or semantic dataset, each plain box becomes a 4-corner polygon used for training (the connected [Label Studio](../integrations/label-studio.md) import brings only the polygons); a box with no area inside the image is dropped, and labels imported earlier stay as they are.

!!! warning "Pascal VOC XML Is Not Imported"

    Label files in Pascal VOC XML format are detected but their annotations are **not** imported — the images upload without them, and five or more images kept in a folder such as `images/` or `JPEGImages/` also pick up a class named after that folder. Platform warns you before the upload starts ("Pascal VOC labels detected"). Convert VOC XML to YOLO or COCO first; see [format conversion tools](../../datasets/detect/index.md#port-or-convert-label-formats).

If labels reference class IDs but no class names are supplied, Platform remaps the IDs to a dense 0-indexed sequence and names each class after its source ID (`class0`, `class3`, …), which you can rename later in the [Classes tab](#classes-tab). When you add such files to a dataset that already has classes, each ID keeps its position in the class list, and IDs past the end get new classes named `classN`. If that would add more unused classes than there are images with IDs past the end, no classes are added. The Classes tab still lists the IDs in use as `classN`, and you can rename, merge, or delete them there.

For task-specific format details, see [supported tasks](index.md#supported-tasks) and the [Datasets Overview](../../datasets/index.md).

### Upload Process

To create a dataset:

1. Navigate to `Annotate` in the sidebar
2. Click `New Dataset`
3. Pick a data source tab (see [Data Sources](#data-sources) below)
4. Add a name — the URL slug is derived automatically and can be edited — plus an optional description
5. Select the task type (see [supported tasks](index.md#supported-tasks)), an optional license (see [available licenses](#available-licenses)), and visibility (public or private). A new public dataset starts with **CC BY 4.0** selected; pick another license or **None** to change it
6. Click `Create & Upload` for local files, `Create & Import` for a URL or connected source, or `Create Dataset` to start empty

![Ultralytics Platform Datasets Upload Dialog Task Selector](https://cdn.ul.run/i/platform-datasets-upload-dialog-task-selector.avif)

To add files to an existing dataset, open its dataset page and either drag the files onto the gallery or click the upload icon in the page header. The upload icon opens your browser's native file picker directly because the dataset task is already defined.

#### Data Sources

The `New Dataset` dialog offers four sources:

| Source         | Description                                                                                                                                                                                                            |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Upload**     | Drag files in or browse for them — images, videos, archives, or NDJSON                                                                                                                                                 |
| **URL**        | Paste a direct link to a `.zip`, `.tar`, `.tar.gz`, `.tgz`, or `.ndjson` file; Platform downloads and ingests it server-side                                                                                           |
| **Cloud**      | Use data in place from [Google Cloud Storage](../integrations/google-cloud-storage.md), [Amazon S3](../integrations/amazon-s3.md), or [Azure Blob Storage](../integrations/azure-blob-storage.md) (Pro and Enterprise) |
| **On Premise** | Index and train on data that never leaves your own machines via [On Premise](../integrations/on-premise.md) workers (Enterprise)                                                                                       |

Depth datasets can only be created from **Upload** or **URL**; the **Cloud** and **On Premise** tabs are disabled for the depth task.

!!! note "URL Import Limits"

    A URL import is capped by both your plan's per-upload limit (10 GB Free / 20 GB Pro / 50 GB Enterprise) and your remaining storage quota, whichever is smaller. The link must be publicly reachable over HTTP or HTTPS and end in a supported extension.

#### Before the Upload Starts

Platform validates your files in the browser before uploading anything, so common problems surface immediately rather than after a long transfer. Archives are checked for corruption, emptiness, password protection, and YAML syntax errors, and oversized files are listed by name. A ZIP cut short by an interrupted download or copy has no end-of-archive record, so it stops with **Unable to read ZIP file** before any bytes upload; download or copy it again. URL imports can't be checked in the browser, so an incomplete ZIP at a link fails during processing with **Unable to read this archive**. An archive with no supported images or NDJSON records, such as an export that holds only annotation files, fails during processing with **No images found after extraction**: a new dataset is marked failed, and an existing dataset keeps its images.

When a ZIP archive declares class names and your dataset already has classes, the `Map classes` dialog lists one row per incoming class. Map each one to an existing class or create a new class, or clear its **Include** checkbox to skip it. Matching names (ignoring case, except for one- and two-character names) are preselected, and the annotations of skipped classes are not imported.

After upload, the platform processes your data automatically:

```mermaid
flowchart TD
    A([Upload]) --> B[Validate]
    B --> C[Normalize]
    C --> D[Generate thumbnails]
    D --> E[Parse labels]
    E --> F([Compute statistics])
```

1. **Validation**: Format and size checks
2. **Normalization**: Large images resized (max 4096px, min dimension 28px), grayscale expanded to RGB, transparency flattened onto white, and EXIF orientation applied; TIFF originals are stored as uploaded unless training needs them converted (see Stored Image Encoding below)
3. **Thumbnails**: 256px WebP previews generated
4. **Label Parsing**: [YOLO](../../datasets/detect/index.md#ultralytics-yolo-format), COCO, [LabelMe](../integrations/labelme.md), and [Ultralytics](../../datasets/detect/index.md#ultralytics-ndjson-format) or [Labelbox](../integrations/labelbox.md) NDJSON labels extracted
5. **Statistics**: Class distributions and image dimensions computed

File uploads and URL imports skip conflicts without prompting: an image is not added when its content was already in the dataset before the import, under any filename or split, or when an image in the same split has the same content or filename. If any were skipped, the completion message gives the count without listing filenames. To keep both versions of a filename or replace a conflicting image, set `conflictPolicy` through the [ingest API](../api/index.md#ingest-dataset-data), as in [Merge Datasets](#merge-datasets).

!!! info "Stored Image Encoding"

    TIFF originals are stored byte-for-byte, except floating-point TIFFs, grayscale or multi-band, in datasets of up to 3 channels, which training cannot read: they keep at most their first three bands, are scaled to 8-bit, and are re-encoded. AVIF and WebP originals are stored byte-for-byte when no resize or color change is needed. Everything else is re-encoded — WebP sources stay WebP, and all other sources (JPEG, PNG, BMP, HEIC, JP2, DNG, MPO, converted TIFF, and resized or color-changed AVIF) become JPEG at quality 92. Your original filename and source extension are retained as metadata.

![Ultralytics Platform Datasets Upload Progress Bar](https://cdn.ul.run/i/platform-datasets-upload-progress-bar.avif)

??? tip "Validate Before Upload"

    You can validate your dataset locally before uploading:

    ```python
    from ultralytics.data.utils import check_det_dataset

    check_det_dataset("path/to/data.yaml")
    ```

!!! warning "Image Size Requirements"

    Images must be at least 28px on their shortest side. Images smaller than this are rejected during processing. Images larger than 4096px on their longest side are automatically resized with aspect ratio preserved, except TIFF originals kept byte-for-byte (see Stored Image Encoding above).

## Browse Images

View your dataset images in multiple layouts.

Open the [Clustering](#clustering) panel from the gallery toolbar to explore your dataset as an interactive 2D scatter plot.

| View        | Description                                                                       |
| ----------- | --------------------------------------------------------------------------------- |
| **Grid**    | Thumbnail grid with annotation overlays (default)                                 |
| **Compact** | Smaller thumbnails for quick scanning                                             |
| **Table**   | List with thumbnail, filename, dimensions, size, split, classes, and label counts |

![Ultralytics Platform Datasets Gallery Grid View With Annotations](https://cdn.ul.run/i/platform-datasets-gallery-grid-view-with-annotations.avif)

### Sorting and Filtering

Images can be sorted and filtered for efficient browsing:

=== "Sort Options"

    Each option toggles between ascending (↑) and descending (↓):

    | Sort            | Description                |
    | --------------- | -------------------------- |
    | Created ↑/↓     | Upload order (default ↓)   |
    | Name ↑/↓        | Filename alphabetical      |
    | Height ↑/↓      | Image height in pixels     |
    | Width ↑/↓       | Image width in pixels      |
    | Size ↑/↓        | File size on disk          |
    | Annotations ↑/↓ | Annotation count per image |

    !!! note "Large Datasets"

        For datasets over 100,000 images, the name, width, height, and size sorts are hidden to keep the gallery responsive. Created and annotation-count sorts remain available.

=== "Filters"

    | Filter           | Options                                        |
    | ---------------- | ---------------------------------------------- |
    | **Split filter** | Train, Val, Test, or All                       |
    | **Annotations**  | All images, Annotated, or Unannotated          |
    | **Class filter** | Filter by class name                           |
    | **Search**       | By filename, class, metadata, or what it shows |

!!! tip "Finding Unlabeled Images"

    Use the `Annotations` filter set to `Unannotated` to quickly find images that still need annotation. This is especially useful for large datasets where you want to track labeling progress.

!!! tip "Searching Images"

    The search box sits at the right of the gallery toolbar and filters every view mode — grid, compact, and table. It matches the image filename (the file extension is optional), the name of any class annotated in the image, and custom metadata keys, scalar values, and array entries, so an image named `img_0042` with a `boat` annotation and `{"ship_type": "yacht"}` metadata is found by searching `img_0042`, `boat`, or `yacht`.

    Values nested inside sub-objects are not matched. Pasting a 24-character image ID or 32-character content hash
    looks up that exact image directly, bypassing the text search.

    Results are ordered by relevance: images whose filename, class, or metadata match come first, then up to 1,000 more
    images that look like the search, such as `forklift near a doorway`. Sorting is unavailable while a search is
    active. The search is kept in the URL as `?q=`, so a link to a searched gallery opens on the same results. A search
    that ends in a file extension skips the look-alike matches, and one that ends in an image file extension, such as
    `img_0042.jpg`, matches filenames only.

### Fullscreen Viewer

Click any image to open the fullscreen viewer with:

- **Navigation**: Arrow keys or thumbnail previews to browse
- **Image information**: Review Platform-generated properties, custom metadata, and embedded file metadata such as EXIF. An image added from another dataset (with [Find Similar](#find-similar-images), [Copy or Move](#copy-and-move-images), or [Clone](#clone-dataset)) or from [Generate Similar](#generate-similar-images) also shows where it came from: **Source method**, **Source dataset** (**Unavailable** when that dataset is deleted or not visible to you), **Source model** for generated images, **Source license** at import, and **Imported by** for members of the dataset's workspace. Platform records only the latest import, and plain uploads and images added before it began recording sources in November 2026 show none
- **Custom metadata**: Owners and editors can add or replace a JSON object, including nested values up to 500,000 serialized characters and top-level keys up to 128 characters
- **Annotations**: Toggle annotation overlay visibility
- **Class Breakdown**: Per-class label counts with color indicators
- **Annotate**: When you can edit or annotate the dataset, annotation controls are active immediately when the fullscreen viewer opens on desktop
- **Blur faces**: Right-click the image or an annotation to [preview and apply face blurring](#blur-faces) to the image when available
- **Rotate**: With edit access, press `R` or use the rotate button to turn the image and its annotations 90° clockwise. Platform keeps the image as first stored and renders each turn from it, so repeated turns do not degrade the image and turning back to upright restores the original. Rotation is not available for depth datasets, multispectral datasets, images stored as TIFF, or cloud storage and On Premise datasets
- **Download**: Download the full-size image file, turned as displayed if you rotated it
- **Delete**: Permanently delete the image from the dataset after you confirm
- **Zoom**: `Cmd/Ctrl+Scroll`, `Cmd/Ctrl++`, or `Cmd/Ctrl+=` to zoom in, and `Cmd/Ctrl+-` to zoom out
- **Reset view**: `Cmd/Ctrl + 0` or the reset button to fit the image to the viewer
- **Pan**: Hold `Space` and drag, or drag with the middle mouse button, to pan the canvas at any zoom level
- **Pixel view**: Toggle pixelated rendering for close inspection
- **Depth curtain**: On depth datasets, a draggable divider wipes between the RGB image and its colorized depth map

![Ultralytics Platform Datasets Fullscreen Viewer With Metadata Panel](https://cdn.ul.run/i/platform-datasets-fullscreen-viewer-with-metadata-panel.avif)

### Filter by Split

Filter images by their dataset split:

| Split     | Purpose                             |
| --------- | ----------------------------------- |
| **Train** | Used for model training             |
| **Val**   | Used for validation during training |
| **Test**  | Used for final evaluation           |

## Clustering

The `Clustering` panel projects your dataset into an interactive 2D scatter plot where visually similar images sit close together. Use it to surface clusters, spot duplicates and outliers, and inspect how splits or classes are distributed across your data — without leaving the gallery. Open it from the scatter-chart icon in the gallery toolbar on any dataset page. The panel is desktop-only, and viewers without edit access see the icon once the dataset has been analyzed. To make a similar map of a local dataset in Python, see [t-SNE Visualization of Image Embeddings](../../guides/tsne-embedding-visualization.md).

![Ultralytics Platform Datasets Clustering Empty State](https://cdn.ul.run/i/platform-datasets-clustering-empty-state.avif)

### Running Analysis

Start an analysis:

1. Open a dataset and click the scatter-chart icon in the gallery toolbar
2. Click `Analyze Dataset`
3. Wait for the progress bar to finish — results appear in the same panel

Analysis runs in the background in two stages, `Computing embeddings` and `Clustering`, and can take a few minutes depending on the size of your dataset. You can close the panel or leave the page and come back later.

!!! note "Analysis Requirements"

    A dataset needs at least 20 and at most 200,000 non-errored images to analyze. Cloud storage datasets need [AI features](../integrations/index.md#ai-features) on, and On Premise datasets are not supported.

### Visualization

Once analysis completes, the panel shows a 2D scatter of all analyzed images with a legend and a point counter. Gallery filters (split, class, labeled/unlabeled) dim out-of-filter points so you can focus on the subset you care about — the counter then reads `visible / total points`.

![Ultralytics Platform Datasets Clustering Scatter Plot](https://cdn.ul.run/i/platform-datasets-clustering-scatter-plot.avif)

#### Color By

Change how data points are shaded with the `Color by` dropdown in the panel toolbar. Switch view modes at any time — the plot re-colors instantly so you can see how splits, classes, or image properties are distributed across your clusters:

| Option          | Shading                                                                                                                                                   |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Splits**      | Train / Val / Test                                                                                                                                        |
| **Classes**     | First annotation class on each image                                                                                                                      |
| **Clusters**    | Visual island in the layout, largest first; **Scattered** for points outside any island, **Not computed** for layouts analyzed before this option existed |
| **Width**       | Image width                                                                                                                                               |
| **Height**      | Image height                                                                                                                                              |
| **Size**        | File size                                                                                                                                                 |
| **Annotations** | Number of annotations per image                                                                                                                           |

![Ultralytics Platform Datasets Clustering Color Modes](https://cdn.ul.run/i/platform-datasets-clustering-color-modes.avif)

#### Lasso and Click Selection

Draw a free-form selection around a region to highlight points on the plot, or click a point to select every point drawn in the same color (only that point when coloring by width, height, size, or annotations); click an empty area of the plot to clear the selection. The gallery filters down to the matching images, so you can inspect, relabel, move, or delete them using the usual [image operations](#image-operations).

!!! tip "Clear Selection"

    A chip above the chart shows how many points are selected — click the `×` or an empty area of the plot to clear the selection and return to the full gallery view.

!!! note "Selection Size"

    A lasso or click selection resolves to at most 1,000 images. If your selection matches more, Platform shows a sampled 1,000 and suggests drawing a smaller region.

#### Pan and Zoom

Navigate large scatters directly from your mouse and keyboard, or with the zoom buttons at the bottom-left of the plot:

| Input               | Action                                 |
| ------------------- | -------------------------------------- |
| **Scroll**          | Pan the plot in 2D                     |
| **Cmd/Ctrl+Scroll** | Zoom in or out, anchored at the cursor |
| **Hold Space**      | Switch to drag-to-pan mode             |
| **Reset button**    | Return to the full extent of the plot  |

### Re-analyzing

If your dataset changes after analysis — new images arrive, or the analyzed count no longer matches the dataset — or the analysis predates the **Clusters** color option, a `Re-analyze` button appears at the top of the panel for owners and editors.

Click `Re-analyze` to recompute [embeddings](https://www.ultralytics.com/glossary/embeddings) and the 2D projection from scratch.

### Find Similar Images

The same embeddings power similarity search across public datasets and your own and team datasets. In a dataset you can edit, right-click an image in **Grid** or **Compact** view (or a single selected row in **Table** view) and choose **Find similar images**. The dialog shows the source image beside up to 24 of the nearest images, each labeled with its similarity score, excluding your dataset and any dataset that holds a copy of the selected image. Switches under the source image narrow the search, and each change runs a new search, so a narrower one still returns up to 24 images:

- **Commercial**: Datasets under any license in [Available Licenses](#available-licenses) except those with `NC` in their identifier, `Research-Only`, `Other`, and `None`
- **Research and community**: Datasets under a license with `NC` in its identifier, `Research-Only`, or `Other`, and datasets with no license (`None`)
- **Your images**: Your own and team datasets; turn it off to search public datasets alone

All three start on, and one license group always stays on. The license groups apply to your own and team datasets too, and the info icon beside each lists its licenses. Turn on **Show licenses** above the results to badge each image with its license. Click an image to preview it full size and see its source dataset, license, and similarity score. Select images with their checkboxes (or select all), then click **Add N to dataset**: they are added to the `train` split as unlabeled images, counted against your storage, and ready for [annotation](annotation.md).

![Ultralytics Platform Datasets Find Similar Images Dialog](https://cdn.ul.run/i/platform-datasets-find-similar-images-dialog.avif)

An image without an embedding — in a dataset not yet analyzed, or added since the last analysis — is embedded when you open the dialog, so you do not need to run a [Clustering](#clustering) analysis first. On cloud storage datasets it needs [AI features](../integrations/index.md#ai-features) on and opens for browsing only, because images cannot be added to a connected dataset; it is unavailable on On Premise datasets. A model's [per-image validation diagnostics](../train/models.md#per-image-diagnostics) run the same search, with the same switches, from its worst-performing images.

## Dataset Tabs

Each dataset page can show up to seven tabs, depending on the dataset state and your permissions:

### Images Tab

The default view showing the image gallery with annotation overlays. Supports grid, compact, and table view modes. Drag and drop files here to add more images.

### Classes Tab

This tab appears when the dataset has images and its task has classes.

On phone-sized screens this tab is view-only, but [Ask AI](../train/autotrain.md) can add or rename a class for you. On larger screens, manage annotation classes for your dataset:

- **Class histogram**: Bar chart showing annotation count per class, sorted by frequency, with a linear/log scale toggle
- **Class table**: Sortable, searchable table with index, name, annotation count, and image count
- **Edit class names**: Click any class name to rename it inline
- **Edit class colors**: Click a color swatch to change the class color
- **Add new class**: Use the input at the bottom to add classes
- **Merge classes**: Select two or more rows and click `Merge into one`
- **Delete classes**: Select one or more rows and click `Delete`

![Ultralytics Platform Datasets Classes Tab Histogram And Table](https://cdn.ul.run/i/platform-datasets-classes-tab-histogram-and-table.avif)

!!! note "Log Scale for Imbalanced Datasets"

    If your dataset has class imbalance (e.g., 10,000 "person" annotations but only 50 "bicycle"), use the `Log Scale` toggle on the class histogram to visualize all classes clearly.

#### Merge Classes

Merging consolidates duplicate or overlapping labels — for example folding `car`, `automobile`, and `vehicle` into one class:

1. Select two or more classes using the row checkboxes
2. Click `Merge into one` in the table header, or right-click the selection
3. Choose which of the selected classes is the **target** the others merge into
4. Confirm

Every annotation belonging to the source classes is reassigned to the target class, and the source classes are removed. No annotations are deleted, so the dataset's total annotation count is unchanged.

#### Delete Classes

1. Select one or more classes using the row checkboxes
2. Click `Delete` in the table header, or right-click the selection
3. Confirm

Deleting a class removes the class **and all of its annotations**. For classification datasets the labels are removed but the images remain, becoming unannotated. To clear every label and annotate the whole dataset again, follow [Delete all annotations and re-annotate a dataset](annotation.md#how-do-i-delete-all-annotations-and-re-annotate-a-dataset).

!!! warning "Class Indices Shift"

    Class IDs are positional. Merging or deleting a class shifts every higher class index down to close the gap, so exports and label files written before the change no longer line up with the new indices. Create a [version](#versions-tab) first if you need the old numbering.

!!! note "Statistics Sampling"

    Class counts are computed from at most 100,000 images. On larger datasets a note above the histogram reads "Based on a 100,000-image subset of this dataset."

### Charts Tab

This tab appears when the dataset has images.

Automatic statistics computed from your dataset:

Charts appear in this order, and each one is omitted when the dataset has no data for it — a raw image dataset shows no annotation charts, and `Points per Instance` only appears for segment and pose data:

| Chart                       | Description                                                                      |
| --------------------------- | -------------------------------------------------------------------------------- |
| **Split Distribution**      | Donut chart of train/val/test image counts and labeled percent                   |
| **Top Classes**             | Donut chart of the 10 most frequent annotation classes, with the rest as "Other" |
| **Image Dimensions**        | Histogram of image width and height distribution (overlaid) with mean            |
| **Image File Size**         | Histogram of image file size distribution                                        |
| **Image Dimensions 2D**     | 2D width vs height heatmap with aspect ratio guide lines                         |
| **Annotation Locations**    | 2D heatmap of bounding box center positions                                      |
| **Image Formats**           | Distribution of source image formats (JPG, PNG, etc.)                            |
| **Bounding Box Dimensions** | Histogram of bounding box width and height (overlaid)                            |
| **Objects per Image**       | Histogram of annotation count per image                                          |
| **Points per Instance**     | Polygon vertex or keypoint count per annotation (segment/pose)                   |

![Ultralytics Platform Datasets Charts Tab Statistics Grid](https://cdn.ul.run/i/platform-datasets-charts-tab-statistics-grid.avif)

!!! tip "Statistics Caching"

    The Platform caches computed statistics and invalidates them when images, annotations, classes, or splits change. On datasets larger than 100,000 images the charts are computed from a 100,000-image subset, noted above the grid.

!!! info "Fullscreen Heatmaps"

    Click the expand button on any heatmap to view it in fullscreen mode. This provides a larger, more detailed view — useful for understanding spatial patterns in large datasets.

### Models Tab

View all models trained on this dataset in a searchable table:

| Column  | Description                                                                                                                                 |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Model   | Parent project and model name, with links                                                                                                   |
| Version | Immutable dataset version used for training, shown when any listed model used one                                                           |
| Status  | Training status badge                                                                                                                       |
| Task    | YOLO task type                                                                                                                              |
| Epochs  | Best epoch / total epochs                                                                                                                   |
| Metrics | Two headline metrics for each task in the table, such as mAP<sub>50</sub> and mAP<sub>50-95</sub> for detection or Top-1 and Top-5 Accuracy |
| Created | Creation date                                                                                                                               |

![Ultralytics Platform Datasets Models Tab Trained Models Table](https://cdn.ul.run/i/platform-datasets-models-tab-trained-models-table.avif)

### Comments Tab

Public datasets show a discussion thread. Anyone can read it; posting, replying, editing, and voting require signing in.

### Errors Tab

This tab appears only when one or more files fail processing.

Images that failed processing are listed here with:

- **Error banner**: Total count of failed images and guidance
- **Error table**: Filename, user-friendly error description, fix hints, and preview thumbnail
- Common errors include corrupted files and unsupported formats

![Ultralytics Platform Datasets Errors Tab Processing Failures](https://cdn.ul.run/i/platform-datasets-errors-tab-processing-failures.avif)

??? info "Common Processing Errors"

    | Error                     | Cause                              | Fix                           |
    | ------------------------- | ---------------------------------- | ----------------------------- |
    | Unable to read image file | Corrupted or unsupported format    | Re-export from image editor   |
    | Incomplete or corrupted   | File was truncated during transfer | Re-download the original file |
    | Unsupported image format  | Format Platform cannot decode      | Convert to JPG, PNG, or WebP  |
    | File permission error     | File is locked or read-protected   | Unlock the file and re-upload |

### Versions Tab

Create immutable NDJSON snapshots of your dataset for reproducible training. Each version captures image counts, class counts, annotation counts, and the storage it added at the time of creation.

| Column      | Description                          |
| ----------- | ------------------------------------ |
| Version     | Version number (v1, v2, ...)         |
| Description | User-provided description (editable) |
| Images      | Image count at time of snapshot      |
| Classes     | Class count at time of snapshot      |
| Annotations | Annotation count at time of snapshot |
| Size        | Storage this version added           |
| Created     | When the version was created         |
| Actions     | Compare, download, or restore        |

To create a version:

1. Open the **Versions** tab
2. Optionally enter a description (e.g., "Added 500 training images" or "Fixed mislabeled classes")
3. Click **New Version**
4. The new version appears in the table. If the dataset matches an existing version, for example right after restoring it, that version is reused and takes the new description if you entered one

Each version is numbered sequentially (v1, v2, v3...) and is immutable — versions cannot be edited or removed, only their descriptions can be changed. Use the row actions to download or restore any version at any time.

#### Compare Versions

Click the compare icon on any version after v1 to see what changed since an earlier version. **Compare versions** starts
from the previous version; pick another one in the **From** menu. Chips grouped under **Images**, **Annotations**,
**Classes**, and **Settings** count the images added, removed, modified, and moved to another split and the annotations
added and removed, and name the classes added, removed, or renamed and any dataset settings that changed. Each changed
image is listed with its badge. Select an image to see it **Before** and **After**, each side with the labels that
version stored. When the image's metadata changed, **Metadata changes** lists each added, removed, or modified key with
its value in both versions. When the images, their metadata, and annotations are identical, the dialog reports **No
changes**, or **No image changes** when only class definitions or dataset settings differ.

!!! warning "Restoring a Version"

    Restore replaces the dataset's current images, splits, classes, and annotations with the selected snapshot and cannot be undone unless you first save the current state as another version. The dataset is locked in `processing` status while it rebuilds. Nothing is re-uploaded during a restore, so restores are typically fast even on large datasets.

!!! tip "Save a Version While Training"

    Enable **Save Dataset Version** in the [Cloud Training dialog](../train/cloud-training.md#save-dataset-version-optional) to link a model to the exact dataset used for training. The Platform reuses a matching version when the dataset contents have not changed and creates a new version only when they have.

!!! note "Ready Datasets Only"

    Version creation and restore are available after the dataset reaches `ready` status. Versions are not available for [connected](../integrations/index.md) cloud or [On Premise](../integrations/on-premise.md) datasets.

!!! tip "When to Create Versions"

    Create a version before and after major changes to your dataset — adding images, fixing annotations, or rebalancing splits. This lets you compare model performance across different dataset states.

!!! note "Version Size"

    The size shown is the compressed snapshot storage the version adds: image records (URLs, splits, annotations, and metadata) and dataset settings, not the image pixels. Snapshot data unchanged since an earlier version is shared and counts toward the version that first stored it. Actual image data is stored separately and accessed via signed URLs. Snapshot storage counts against your workspace [storage quota](../account/billing.md), so creating a new version fails if you have no headroom left; reusing a matching version does not.

## Export Dataset

Export your dataset for offline use with an NDJSON download from the dataset header or the Versions tab.

To export:

1. Click the **Download** button (download icon) in the dataset header
2. Download the current NDJSON snapshot directly
3. Use the **Versions** tab when you want an immutable numbered snapshot you can re-download later

![Ultralytics Platform Datasets Export Ndjson Download](https://cdn.ul.run/i/platform-datasets-export-ndjson-download.avif)

The NDJSON format stores one JSON object per line. The first line contains dataset metadata, followed by one line per image:

```json
{"type": "dataset", "task": "detect", "name": "my-dataset", "description": "...", "bytes": 12345678, "url": "https://platform.ultralytics.com/...", "class_names": {"0": "person", "1": "car"}, "version": 1, "created_at": "2026-01-15T10:00:00Z", "updated_at": "2026-02-20T14:30:00Z"}
{"type": "image", "file": "img001.jpg", "url": "https://...", "width": 640, "height": 480, "split": "train", "metadata": {"location": {"site": "factory-1"}, "reviewed": true}, "annotations": {"boxes": [[0, 0.5, 0.5, 0.2, 0.3]]}}
{"type": "image", "file": "img002.jpg", "url": "https://...", "width": 1280, "height": 720, "split": "val"}
```

The optional image-level `metadata` object is preserved when an NDJSON file is imported into Platform. You can inspect or edit it from the image's fullscreen information panel. For programmatic archive uploads, the [Ingest Dataset Data API](../api/index.md#ingest-dataset-data) accepts the equivalent `imageMetadata` path map.

Pose datasets also carry a `kpt_shape` field in the dataset header line, inferred from the annotations when it is not already set.

Datasets with custom class colors also carry a `colors` list of `"#rrggbb"` strings indexed by class id in the dataset header line. Models trained on the dataset draw their predictions with these colors.

Depth exports declare `"task": "depth"` and `"depth_scale": 1000` in the dataset line. Each image line includes a
`depth.url` for its paired plain uint16 PNG. Ultralytics downloads image and depth URLs concurrently and writes a
training YAML with the same scale, so the NDJSON file can be passed directly to `model.train(data=...)`.

The NDJSON file links to the images rather than containing them. To get the images and YOLO-format labels on your computer, pass the file, or the dataset's [`ul://` URI](#dataset-uri), straight to `model.train(data=...)` and Ultralytics downloads the images and builds the YOLO folders for you. To get the folders without training, download the dataset with the [Platform CLI](../../integrations/agent-skills.md#connect-the-platform-cli) and the `ultralytics` package, after saving your [API key](../account/api-keys.md) once with `ul login`:

```bash
ul login YOUR_API_KEY # once
ul cloud download data=ul://username/datasets/my-dataset save_dir=datasets
```

It prints the dataset path to train with. If the download stops, run it again to continue where it left off. For an NDJSON file you already have, import `convert_ndjson_to_yolo` from `ultralytics.data.converter` and run `asyncio.run(convert_ndjson_to_yolo("my-dataset.ndjson", output_path="datasets"))`.

!!! note "Signed URLs"

    Image URLs in the exported NDJSON are signed and valid for 7 days. Platform reuses a cached export for up to 6 days when the dataset has not changed, so a fresh download always has at least a day of validity left. If you need new URLs sooner, change the dataset or create a new version.

!!! warning "On Premise Datasets"

    Export is not available for [On Premise](../integrations/on-premise.md) datasets, whose image bytes never reach Platform.

See the [Ultralytics NDJSON format documentation](../../datasets/detect/index.md#ultralytics-ndjson-format) for full specification.

### Download Filtered Images

The NDJSON export always covers the whole dataset, and the dataset page downloads one image at a time (**Download image** in the fullscreen viewer). To download only the images that match a filter, such as one split, images containing certain classes, or only labeled or unlabeled images, list them with the [List Dataset Images API](../api/index.md#list-dataset-images) and `includeImageUrls=true`, then fetch each signed URL:

```python
from pathlib import Path
from urllib.request import urlretrieve

from ultralytics_platform import Platform

client = Platform()  # reads ULTRALYTICS_API_KEY
out = Path("warehouse-val-forklift")
out.mkdir(exist_ok=True)

cursor = {}
while True:
    page = client.datasets.images(
        "acme-vision",
        "warehouse",
        split="val",  # train, val or test
        class_ids="1",  # comma-separated class IDs; images containing any of them
        has_label="true",  # "false" for unlabeled images
        has_error="false",  # images that failed processing have no imageUrl
        include_image_urls="true",
        include_thumbnails="false",
        include_total="false",
        limit=1000,
        **cursor,
    )
    for image in page["images"]:
        urlretrieve(image["imageUrl"], out / f"{image['name']}.{image['ext']}")
    if not page["hasMore"]:
        break
    cursor = {"cursor": page["nextCursor"]}
```

Leave out any filter you don't need; `search` filters by filename, class name or [custom metadata](#custom-metadata) the same way. Class IDs are positions in the dataset's class list, which each response returns as `classes`. Images that share a filename overwrite each other, so add `image['id']` to the file name if your dataset has any. The URLs are signed and expire, so download them as you list them. This works only for Platform-hosted datasets: for a [connected dataset](#what-is-not-available-for-connected-datasets), `imageUrl` is a Platform path, not a signed URL. `includeLabels` returns only capped preview annotations, so take training labels from the NDJSON export.

## Image Operations

### Quick Actions

Right-click an image in **Grid** or **Compact** view, or a single selected row in **Table** view, to access quick actions. Available actions depend on your edit permissions and the dataset source:

| Action                      | Description                                                                                                          |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| **Move to Split**           | Reassign the image to Train, Val, or Test split                                                                      |
| **Find Similar Images**     | Search public, own, and team datasets for look-alike images to add (see [Find Similar Images](#find-similar-images)) |
| **Generate Similar Images** | Create AI-generated variations, then add the ones you keep (see [Generate Similar Images](#generate-similar-images)) |
| **Blur Faces**              | Blur the faces detected in the image (see [Blur Faces](#blur-faces))                                                 |
| **Copy** / **Cut**          | Copy or cut the image to paste it into another dataset (see [Copy and Move Images](#copy-and-move-images))           |
| **Paste**                   | Paste copied or cut images into this dataset; shown when the clipboard holds images from another dataset             |
| **Download**                | Download the full-size image file, turned as displayed if you rotated it                                             |
| **Delete**                  | Permanently delete the image after you confirm; images don't go to [Trash](../account/trash.md)                      |

![Ultralytics Platform Datasets Image Card Context Menu](https://cdn.ul.run/i/platform-datasets-image-card-context-menu.avif)

!!! tip "Single vs Bulk"

    The image context menu acts on the image you clicked, except **Paste**, which adds the clipboard's images. For bulk operations on multiple images, use **Table** view with checkbox selection.

### Bulk Move to Split

Reassign selected images to a different split within the same dataset:

1. Switch to **Table** view
2. Select images using checkboxes
3. Right-click to open the context menu
4. Choose `Move to split` > **Train**, **Validation**, or **Test**

You can also drag and drop images onto the split filter tabs in grid view. If an image would collide with an image of the same filename or identical content already in the target split, Platform asks **How should conflicts be handled?**: **Skip** leaves the conflicting images where they are, **Keep Both** moves them and renames a filename clash to `<name> copy` (identical images are still skipped), and **Replace** deletes the existing images they collide with (in a depth dataset, a moved image without a depth map is skipped instead when the identical existing image holds one).

!!! tip "Organizing Train/Val Splits"

    Upload all images to one dataset, then use bulk move-to-split to organize subsets into train, validation, and test splits.

### Split Redistribution

Redistribute images across train, validation, and test splits using custom ratios:

1. In the **Images** tab, click the thin colored **split bar** directly below **All / Train / Val / Test** to open the **Redistribute Splits** dialog
2. Adjust split percentages using any of the methods below
3. Review the live image count preview to confirm the distribution
4. Click **Apply** to randomly reassign images according to your percentages

![Ultralytics Platform Datasets Split Redistribution Dialog](https://cdn.ul.run/i/platform-datasets-split-redistribution-dialog.avif)

The dialog provides three ways to set your target split ratios:

| Method   | Description                                                                                  |
| -------- | -------------------------------------------------------------------------------------------- |
| **Drag** | Drag the handles between the colored segments to visually adjust split boundaries            |
| **Type** | Edit the percentage input for any split (the other two splits auto-rebalance proportionally) |
| **Auto** | One-click to instantly set an 80/20 train/validation split with the test split set to 0%     |

A live preview shows how many images will land in each split before you apply.

!!! note "Class balance and duplicate images"

    Redistribution shuffles images without regard to class, so it does not keep each class's share the same across splits, and a rare class can end up with few or no validation images. For an imbalanced classification dataset, split each class locally with [`split_classify_dataset`](../../reference/data/split.md#ultralytics.data.split.split_classify_dataset), which splits every class folder at the same ratio, then upload the `train/` and `val/` folders in a [classification layout](#preparing-your-dataset). An image that is in more than one split stays in each of them with its annotations, and only the other images move. The final counts can differ from the preview when those copies already fill more than a split's share.

!!! tip "Quick 80/20 Split"

    Click the **Auto** button to instantly set the recommended 80/20 train/validation split. This is the most common ratio for training.

### Bulk Delete

Delete multiple images at once:

1. Select images in the table view
2. Right-click and choose `Delete`, or press `Cmd/Ctrl+Delete`
3. Confirm deletion

### Copy and Move Images

Copy or move images from one dataset you can edit into another, including a dataset in a different workspace:

1. In the source dataset, right-click an image in **Grid** or **Compact** view and choose **Copy** or **Cut**, or select images in **Table** view and press `Cmd/Ctrl+C` or `Cmd/Ctrl+X`. `Esc` clears the clipboard.
2. Open the destination dataset, right-click an image and choose **Paste**, or press `Cmd/Ctrl+V`.

Pasted images keep their labels, splits, and filenames, and an image identical to one the destination already holds in the same split is skipped, and its labels are not added to the image already there. **Cut** removes the pasted images from the source dataset; **Copy** leaves it unchanged. The source and destination must have the same task and compatible image channels, pose keypoint settings, and depth scale, even when the copied images have no labels. An empty destination can inherit unset image-channel and pose settings. Images cannot be pasted into a [connected dataset](#what-is-not-available-for-connected-datasets).

Classes are matched by name, ignoring case except for one- and two-character names, and a destination without classes takes the source's class list. When a pasted image uses a class the destination does not have, the **Map classes** dialog asks you to map each such class to a dataset class or a new class, or to clear its **Include** checkbox to drop that class's labels; the images are pasted either way.

### Merge Datasets

To merge two Platform datasets, [copy and paste](#copy-and-move-images) the images of one into the other. Copy and paste never renames: a pasted image that shares a filename with a different image in the destination is added under the same name.

To add images from outside Platform whose filenames clash with images already in the dataset and keep both, import them through the [ingest API](../api/index.md#ingest-dataset-data) with `"conflictPolicy": "keep_both"`. In each split, an incoming image whose filename is taken is added as `<name> copy` (then `<name> copy 2`, and so on), and an image identical to one already in that split is skipped.

```python
from ultralytics_platform import Platform

client = Platform()  # reads ULTRALYTICS_API_KEY
job = client.datasets.ingest(
    "acme-vision",
    "warehouse",
    body={"sourceUrl": "https://example.com/warehouse-night.zip", "conflictPolicy": "keep_both"},
)
print(job)  # {'jobId': '...', 'status': 'queued'}
```

For an archive on your computer, upload it as in the [ingest API example](../api/index.md#ingest-dataset-data) and send its `sessionId` in place of `sourceUrl`. Don't merge two Platform datasets by importing one's [NDJSON export](#export-dataset) into the other: images stored as JPEG are re-encoded on import and no longer match the copies the destination already holds, so `keep_both` adds them again. Neither copy and paste nor an upload or URL import can add images to a [connected dataset](#what-is-not-available-for-connected-datasets), and images in a connected dataset cannot be copied.

### Generate Similar Images

Create new [synthetic training images](https://www.ultralytics.com/glossary/synthetic-data) from one you already have. In a dataset you can edit, right-click an image in **Grid** or **Compact** view (or a single selected row in **Table** view) and choose **Generate similar images**. Platform describes new scenes inspired by the image and generates one image for each, so the results share the source's subjects and style without copying it.

| Setting              | Description                                                                                                        |
| -------------------- | ------------------------------------------------------------------------------------------------------------------ |
| **Model**            | **Ultralytics Image 4B** (default) is the fastest; **Ultralytics Image 6B** has a different style and takes longer |
| **Number of images** | Variations to create, from `1` to `16` (default `4`)                                                               |
| **Image Size**       | Target longest edge from `256` to `2048` px in steps of `64` (default `1024`)                                      |
| **Instructions**     | Optional description of what to vary or keep, such as lighting, viewpoint, background, or objects                  |

![Ultralytics Platform Datasets Generate Similar Images Dialog](https://cdn.ul.run/i/platform-datasets-generate-similar-images-dialog.avif)

**Ultralytics Image 9B** and **Krea 2 Turbo** are also listed, but you can select them only after you turn on [Early access](../account/settings.md#early-access). Krea 2 Turbo is the slowest option. Source proportions are preserved where supported. Very narrow images may need a larger longest edge, and output dimensions are rounded and limited to the generator's supported sizes.

Click **Generate**, or press ⌘/Ctrl+Enter in **Instructions**. Images appear as they finish, all selected, and **Stop** ends a running batch while keeping the images that already arrived. To try other instructions or settings, change them and click **Generate more**: each new batch appears above the earlier ones, which keep their selection. Click an image to view it full size, clear the checkbox of any you don't want, and click **Add N to dataset**. The kept images are uploaded as JPEGs named after the source image, without labels, counted against your storage, and ready for [annotation](annotation.md). They use the active split filter: choose **Train** before generating to add them to `train`. With **All** selected, normal upload split assignment applies, including automatic validation splitting when needed. **Cancel** discards the previews without adding them. Generated images follow the dataset's [upload face-blurring setting](#blur-faces). On cloud storage datasets, the action needs [AI features](../integrations/index.md#ai-features) on and a bucket with write access: kept images are written to a `generated/` folder in the dataset's folder instead of Platform storage. It is unavailable on read-only buckets and On Premise datasets.

#### Paid Image Generation Models

![Ultralytics Platform Datasets Generate Similar Images Model Picker](https://cdn.ul.run/i/platform-datasets-generate-similar-images-model-picker.avif)

The model picker also lists paid models from each provider. OpenAI models generate at low quality.

<platform-image-models></platform-image-models>

A paid model generates with the provider key saved in the dataset workspace's [**Settings > API Keys**](../account/api-keys.md#provider-keys-for-agents-and-annotation), and the provider bills that key for each image, as with [paid annotation models](annotation.md#class-prompted-smart-annotation). If the workspace has no key for that provider, selecting the model asks the workspace owner to enter one and click **Save Key**; other members can ask the owner to add it. If the provider rejects the key, the error links to **Check API key**. Each batch lists its model, size, and cost: **Free** for a hosted model; for a paid model, what the provider charged, otherwise **Billed by** and the provider name. Above the results, **Total** shows the running cost of the paid batches as images arrive.

### Blur Faces

In a dataset you can edit, blur the faces in its images, for example to protect the [privacy](https://www.ultralytics.com/glossary/data-privacy) of people in your data. Blur Faces is not available for [connected datasets](#what-is-not-available-for-connected-datasets) or for datasets with more than three image channels.

- **One image:** right-click the image in **Grid** or **Compact** view (or a single selected row in **Table** view), or, while annotating in the fullscreen viewer (not on classification datasets), right-click the image or an annotation, and choose **Blur faces**.
- **Whole dataset:** open **More actions** (`⋯`) on the dataset page and choose **Blur faces**.

The dialog first previews the detected faces on up to six images (or on the one image) without changing them. Adjust **Confidence** (default `0.25`) and **Box scale** (`0.5`–`1.5`, default `1`, which scales each face box around its center) to re-run the preview, then click **Apply** to replace the original pixels of every image in which faces are found. Images without detected faces are left unchanged, labels and splits are kept, and some faces may be missed, so review the result. Blurring does not automatically create a [version snapshot](#versions-tab). Blurring a whole dataset costs $1.00 per 1,000 processed images, with a minimum of $0.01 per run (billed as **Auto-Annotation**), and the dialog shows the estimate before you apply; previews and single-image blurring are free.

![Ultralytics Platform Datasets Blur Faces Dialog Preview](https://cdn.ul.run/i/platform-datasets-blur-faces-dialog-preview.avif)

To blur faces in images as they are uploaded, turn on **Blur faces** when you create a dataset from **Upload** or **URL**, or **Blur future uploads** in the whole-dataset **Blur faces** dialog. The **Blur future uploads** switch saves immediately, even if you close the dialog without clicking **Apply**. Images uploaded to the dataset afterward are blurred during processing, at no charge; changing this setting does not blur images already in the dataset.

## Dataset URI

Reference Platform datasets using the `ul://` URI format (see [Using Platform Datasets](../api/index.md#using-platform-datasets)):

```text
ul://username/datasets/dataset-slug
```

You can also paste a dataset or model web URL directly (e.g. `https://platform.ultralytics.com/username/datasets/dataset-slug`); it is automatically rewritten to the `ul://` URI. Passing a list of datasets fine-tunes one base model across each in series, for example `model.train(data=["ul://username/datasets/a", "ul://username/datasets/b"])`.

Use this URI to train models from anywhere:

=== "CLI"

    ```bash
    yolo login YOUR_API_KEY # once, on any OS
    yolo train model=yolo26n.pt data=ul://username/datasets/my-dataset epochs=100
    ```

=== "Python"

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n.pt")
    model.train(data="ul://username/datasets/my-dataset", epochs=100)
    ```

!!! example "Train Anywhere with Platform Data"

    The `ul://` URI works from any environment:

    - **Local machine**: Train on your hardware, data downloaded automatically
    - **[Google Colab](../../integrations/google-colab.md)**: Access your Platform datasets in notebooks
    - **Remote servers**: Train on cloud VMs with full dataset access

## Available Licenses

The Platform supports the following licenses for datasets:

| License         | Type                |
| --------------- | ------------------- |
| None            | No license selected |
| CC0-1.0         | Public domain       |
| PDM-1.0         | Public domain       |
| CC-BY-2.5       | Permissive          |
| CC-BY-3.0       | Permissive          |
| CC-BY-4.0       | Permissive          |
| CC-BY-NC-2.0    | Non-commercial      |
| CC-BY-NC-3.0    | Non-commercial      |
| CC-BY-NC-4.0    | Non-commercial      |
| CC-BY-SA-3.0    | Copyleft            |
| CC-BY-SA-4.0    | Copyleft            |
| CC-BY-NC-SA-3.0 | Copyleft            |
| CC-BY-NC-SA-4.0 | Copyleft            |
| CC-BY-ND-4.0    | No derivatives      |
| CC-BY-NC-ND-2.0 | Non-commercial      |
| CC-BY-NC-ND-4.0 | Non-commercial      |
| Apache-2.0      | Permissive          |
| MIT             | Permissive          |
| BSD-3-Clause    | Permissive          |
| AGPL-3.0        | Copyleft            |
| GPL-2.0         | Copyleft            |
| GPL-3.0         | Copyleft            |
| LGPL-3.0        | Copyleft            |
| ODbL-1.0        | Copyleft            |
| DbCL-1.0        | Requires ODbL       |
| Research-Only   | Restricted          |
| Other           | Custom              |

!!! note "Copyleft Licenses"

    When cloning a dataset with a copyleft license (AGPL-3.0, GPL-2.0, GPL-3.0, LGPL-3.0, ODbL-1.0, CC-BY-SA-3.0, CC-BY-SA-4.0, CC-BY-NC-SA-3.0, CC-BY-NC-SA-4.0), the clone inherits the license and the license selector is locked.

## Visibility Settings

Control who can see your dataset:

| Setting     | Description                                      |
| ----------- | ------------------------------------------------ |
| **Private** | You and permitted workspace members can access   |
| **Public**  | Anyone can view, including from the Explore page |

Visibility is set when creating a dataset in the `New Dataset` dialog using a toggle switch, which starts at the workspace's [default visibility](../account/settings.md#default-visibility). To change it later, click the **Public** or **Private** badge next to the dataset name in the page breadcrumb; making a dataset public asks for confirmation. [On Premise](../integrations/on-premise.md) datasets are always private. Public datasets are visible on the [Explore](../explore.md) page.

## Edit Dataset

Dataset metadata is edited inline directly on the dataset page — no dialog needed:

- **Name**: Click the dataset name to edit it. Changes auto-save on blur or `Enter`. Names are limited to 100 characters.
- **Description**: Click the description (or "Add a description..." placeholder) to edit it in Markdown, which supports links and lists. It saves when you click outside or press `Ctrl+Enter` (`Cmd+Enter` on Mac), `Escape` cancels, and the saved description shows rendered. Descriptions are limited to 1,000 characters, and a long one shows its first four lines until you hover over or focus it. On touch screens, it shows in full.
- **Task type**: Click the task badge to select a different task type.
- **License**: Click the license selector to change the dataset license.
- **Icon**: Click the dataset icon to upload your own image, promote one of the dataset's own images to the icon, or pick a letter and color.

!!! info "Changing Task Type"

    Each image stores annotations for all task types together. Changing the dataset task type controls which annotations are visible in the editor and included in exports and training. Annotations for other task types are preserved in the database and reappear when you switch back. A detect dataset also shows, exports, and trains [OBB](../../datasets/obb/index.md) annotations as their enclosing boxes. [Depth](../../datasets/depth/index.md#depth-map-format) is the exception: its ground truth is a paired file rather than an annotation, so a dataset can only switch to or from depth while it holds no images — re-import it instead.

### Custom Metadata

Open **More actions** and select **Information** to review two sections:

- **Ultralytics Metadata**: Read-only Platform details such as the dataset ID, owner, task, image and annotation counts, storage region, and timestamps
- **Custom Metadata**: Your own JSON object for provenance, capture conditions, customer IDs, governance, or other contextual data

Workspace viewers can inspect metadata, while members with edit access can replace the custom metadata object. The serialized metadata object is limited to 500,000 characters, and each top-level key is limited to 128 characters. Save an empty object (`{}`) to clear custom metadata.

## Clone Dataset

When viewing a public dataset you do not own, click `Clone Dataset` to open the clone dialog. Review the destination workspace, name, visibility, and license, then confirm the clone. The copy includes all images, annotations, and class definitions unless you pick only some of its **Splits** or one of its saved **Versions**, and **Existing dataset** adds the images without labels to a dataset you own instead. To copy only some images, tick them in **Grid** or **Compact** view and click **Clone Images**; its **Annotations** switch decides whether their labels come along. A clone always goes to a different workspace than its source: to duplicate a dataset in its own workspace, or to copy images between datasets you can edit, create or open the destination dataset and use [Copy and Paste](#copy-and-move-images) instead. Public source datasets stay public by default unless the workspace's [default dataset visibility](../account/settings.md#default-visibility) is Private. If the original dataset has a copyleft license, the clone inherits it and the license selector is locked.

For a new dataset, the clone dialog keeps **Clone Dataset** disabled while the URL is already used in the target workspace. Cloning requires enough remaining storage quota to hold the copy.

A dataset created by cloning shows **Forked from** under its name and stats, linking to the source dataset's current owner and URL. The link appears only to viewers who can still open the source, so it is hidden when the source is deleted or private to a workspace they are not in.

!!! note "Connected Datasets"

    Datasets backed by [cloud storage](../integrations/index.md) or [On Premise](../integrations/on-premise.md) sources cannot be cloned, because Platform does not hold their image bytes.

## Star and Share

- **Star**: Click the star button to bookmark a dataset. The star count is visible to all users.
- **Share**: For public datasets, click the share button to copy a link, grab an embed snippet, or share to social platforms.

## Delete Dataset

Delete a dataset you no longer need:

1. Open **More actions** (the `…` button) in the dataset header
2. Choose **Delete Dataset**
3. Confirm in the dialog: "This will move [name] to trash. You can restore it within 30 days."

The same menu holds **Information**, which opens the metadata dialog described in [Custom Metadata](#custom-metadata), and **Refresh**, which re-reads the dataset from the server.

To delete several datasets at once, select their rows in the table view of the **Datasets** tab on your profile (or on a team profile where you are an Editor or above) and click **Delete (N)**, choose it from the right-click menu, or press `Cmd/Ctrl+Delete`.

!!! note "Trash and Restore"

    Deleted datasets are moved to Trash — not permanently deleted. You can restore them within 30 days from [`Settings > Trash`](../account/trash.md).

## Train on Dataset

Start from a dataset you can edit. If you are viewing another workspace's public dataset, [clone it](#clone-dataset) and open the copy first.

1. Click `New Model` on the dataset page
2. Select a project or create new
3. Configure training parameters
4. Start training

```mermaid
flowchart TD
    A([Dataset page]) --> B[Open the New Model dialog]
    B --> C[Select a project]
    C --> D[Configure training]
    D --> E([Start training])
```

See [Cloud Training](../train/cloud-training.md) for details.

## FAQ

### What happens to my data after upload?

Your data is processed and stored in your selected region (US, EU, or AP). Images are:

1. Validated for format and size
2. Rejected if minimum dimension is below 28px
3. Normalized if larger than 4096px (preserving aspect ratio; encoded for optimized storage; most TIFF originals stored as uploaded)
4. Stored with deduplication, so identical images are kept only once
5. Thumbnails generated at 256px WebP for fast browsing

### How does storage work?

Ultralytics Platform manages storage efficiently:

- **Deduplication**: Identical images in the same data region are stored once
- **Integrity**: Uploads are verified for data integrity
- **Efficiency**: Clones reuse stored images instead of copying them, while still counting toward the destination workspace's storage quota
- **Regional**: Data stays in your selected region (US, EU, or AP)

### Can I add images to an existing dataset?

Yes. Drag files onto the dataset gallery or click the upload icon in the page header, which opens your browser's native file picker directly. New statistics are computed automatically after processing.

### How do I find and remove duplicate images?

Open [Clustering](#clustering), where similar images sit close together, lasso a tight group, and delete the copies from the gallery. This finds copies and near-duplicates such as resized images or consecutive video frames, but you choose what to delete: Platform has no automatic duplicate removal.

By default, uploads already skip an image whose content is in the dataset, whatever its filename. The same image can still be in two splits, for example when one upload holds it in both `train/` and `val/`, which makes validation scores look better than they are.

### Can I copy or move images to another dataset?

Yes. Copy or cut images in one dataset and paste them into another dataset you can edit; they keep their labels and splits, and **Cut** removes them from the source. Classes are matched by name, and the **Map classes** dialog handles any the destination does not have. See [Copy and Move Images](#copy-and-move-images).

### Can I download my dataset in YOLO format?

Platform exports datasets as NDJSON, not as YOLO folders. Once `ul login YOUR_API_KEY` has saved your [API key](../account/api-keys.md), `ul cloud download data=ul://username/datasets/my-dataset` downloads the images and builds the YOLO folders in one step. See [Export Dataset](#export-dataset) for other ways. [On Premise](../integrations/on-premise.md) datasets cannot be exported. To download only some of the images, such as one split or one class, see [Download Filtered Images](#download-filtered-images).

### How does Platform split my images into train, val and test?

Your upload sets the split. With the **All** split filter selected, images inside `train/`, `val/` or `test/` folders keep that split. Selecting **Train**, **Val** or **Test** before uploading sends every new image to that split instead. If an upload with no split selected leaves `val` empty, Platform moves about 20% of the train images (at least one) to `val`. Classification datasets use their folder structure instead, except classification projects [imported from Label Studio](../integrations/label-studio.md), which move about 20% of their labeled images to `val`, and depth datasets follow separate rules for paired depth maps. Check the dataset's `Ready` badge before training.

To change the split afterwards:

- **Change the ratio**: in the **Images** tab, click the thin colored split bar below **All / Train / Val / Test** and set the percentages, or click **Auto** for 80/20 train/val. See [Split Redistribution](#split-redistribution).
- **Move specific images**: select them in **Table** view, right-click, and choose `Move to split`. See [Bulk Move to Split](#bulk-move-to-split).

### Are my datasets private?

Check the visibility toggle before you create a dataset: new datasets start with the workspace's [default visibility](../account/settings.md#default-visibility), which is **Public** on Free and Pro plans and **Private** on Enterprise until an owner or admin changes it. A public dataset can be viewed by anyone, including people who are not signed in, and appears on [Explore](../explore.md). A private dataset is visible only to you and permitted workspace members. Members with edit access can change visibility from the badge next to the dataset name, and [On Premise](../integrations/on-premise.md) datasets are always private. Making a dataset private does not remove copies other users have already cloned. See [Visibility Settings](#visibility-settings).

### What label formats are supported?

Ultralytics Platform supports YOLO labels, COCO JSON, [LabelMe](../integrations/labelme.md) JSON, [CVAT for images 1.1](../integrations/cvat.md#import-from-self-hosted-cvat) XML, Ultralytics and [Labelbox](../integrations/labelbox.md) NDJSON, [semantic PNG masks and depth maps](#preparing-your-dataset), and raw image uploads. Pascal VOC XML labels are detected but not imported:

=== "YOLO Format"

    One `.txt` file per image with normalized coordinates (0-1 range):

    | Task     | Format                           | Example                             |
    | -------- | -------------------------------- | ----------------------------------- |
    | Detect   | `class cx cy w h`                | `0 0.5 0.5 0.2 0.3`                 |
    | Segment  | `class x1 y1 x2 y2 ...`          | `0 0.1 0.1 0.9 0.1 0.9 0.9`         |
    | Semantic | `class x1 y1 x2 y2 ...`          | `0 0.1 0.1 0.9 0.1 0.9 0.9`         |
    | Classify | Directory structure              | `train/cats/`, `train/dogs/`        |
    | Pose     | `class cx cy w h kx1 ky1 v1 ...` | `0 0.5 0.5 0.2 0.3 0.6 0.7 2`       |
    | OBB      | `class x1 y1 x2 y2 x3 y3 x4 y4`  | `0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9` |

    Pose visibility flags: 0=not labeled, 1=labeled but occluded, 2=labeled and visible. Semantic datasets also accept
    PNG masks instead of polygon files (see [Semantic Masks](#preparing-your-dataset)).

=== "COCO Format"

    JSON files with `images`, `annotations`, and `categories` arrays. Supports detection (`bbox`), segmentation (polygons or RLE masks), and pose (`keypoints`) tasks. COCO uses absolute pixel coordinates which are automatically converted to normalized format during upload.

=== "NDJSON"

    Ultralytics NDJSON exports can be re-imported into Platform. This is the most complete way to move dataset metadata, splits, and annotations between workspaces.

### Can I annotate the same dataset for multiple task types?

Yes. Each image stores annotations for all 6 annotation task types (detect, segment, semantic, classify, pose, OBB) together. You can switch the dataset's active task type at any time without losing existing annotations. Only annotations matching the active task type are shown in the editor and included in exports and training (a detect dataset also uses OBB annotations as their enclosing boxes) — annotations for other tasks are preserved and reappear when you switch back.

### Are there limits on classes and annotations?

Yes:

| Limit                      | Value                         |
| -------------------------- | ----------------------------- |
| Classes per dataset        | 25,000                        |
| Annotations per image      | 10,000                        |
| Coordinates per annotation | 10,000                        |
| Class name                 | 100 characters                |
| Dataset name               | 100 characters                |
| Dataset description        | 1,000 characters              |
| Custom metadata            | 500,000 serialized characters |
| Metadata top-level key     | 128 characters                |

### What is not available for connected datasets?

Datasets that read from [cloud storage](../integrations/index.md) or [On Premise](../integrations/on-premise.md) sources keep their pixels outside Platform. Features that need Platform-owned copies of the image bytes are unavailable, and features that read images on Ultralytics GPUs need [AI features](../integrations/index.md#ai-features) on for cloud storage:

| Feature                                                      | Cloud-connected                   | On Premise  |
| ------------------------------------------------------------ | --------------------------------- | ----------- |
| [Smart and Batch Annotation](annotation.md#smart-annotation) | With AI features                  | Unavailable |
| [Clustering analysis](#clustering)                           | With AI features                  | Unavailable |
| [Cloning](#clone-dataset)                                    | Unavailable                       | Unavailable |
| [Version snapshots](#versions-tab)                           | Unavailable                       | Unavailable |
| [NDJSON export](#export-dataset)                             | Available                         | Unavailable |
| [Semantic PNG mask import](#preparing-your-dataset)          | Unavailable                       | Available   |
| [Blur faces](#blur-faces)                                    | Unavailable                       | Unavailable |
| [Find similar images](#find-similar-images)                  | With AI features, browse only     | Unavailable |
| [Generate similar images](#generate-similar-images)          | With AI features and write access | Unavailable |
| [Pasting images](#copy-and-move-images) into the dataset     | Unavailable                       | Unavailable |

Browsing, manual annotation, class management, splits, statistics, and training all work normally.
