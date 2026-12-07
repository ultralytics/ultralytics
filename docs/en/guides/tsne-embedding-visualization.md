---
comments: true
title: t-SNE Visualization of YOLO Image Embeddings
description: Make a t-SNE plot of an image dataset in Python with YOLO model.embed() and scikit-learn TSNE to check train and val coverage and spot outliers.
keywords: t-SNE visualization, t-SNE plot, tsne, image embeddings, embedding visualization, model.embed, YOLO embeddings, scikit-learn TSNE, dimensionality reduction, dataset exploration, Ultralytics, YOLO26
---

# t-SNE Visualization of YOLO Image Embeddings

A t-SNE plot turns every image in a dataset into one point on a 2D map, with similar images placed close together. It shows at a glance whether your validation images look like your training images, which kinds of scene your data contains, and which images sit apart from the rest. The short answer: [`model.embed()`](../modes/predict.md#how-do-i-extract-embeddings-from-a-yolo-model) returns one feature vector per image, [scikit-learn's `TSNE`](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html) projects those vectors to two dimensions, and Matplotlib draws the map.

<p align="center"><img width="800" src="https://cdn.ul.run/i/9dd388b10a0161eb2ce7b8307bd656e9.avif" alt="t-SNE map of Construction-PPE images drawn as thumbnails: wide site and warehouse views on the left, closer shots of workers in high-visibility vests and near forklifts on the right"></p>

## How It Works

[t-distributed stochastic neighbor embedding (t-SNE)](https://www.ultralytics.com/glossary/t-distributed-stochastic-neighbor-embedding-t-sne) is a [dimensionality reduction](https://www.ultralytics.com/glossary/dimensionality-reduction) method that keeps each point's nearest neighbors close. A YOLO model supplies the [embeddings](https://www.ultralytics.com/glossary/embeddings): `model.embed()` runs the image through the network, average-pools the feature map of the second-to-last layer, and returns it as a 1D vector, 256 values for YOLO26n.

```mermaid
flowchart LR
    A[Dataset images] --> B["model.embed()"]
    B --> C[One vector per image]
    C --> D["TSNE().fit_transform()"]
    D --> E[2D points]
    E --> F[Scatter plot or thumbnail map]
```

Read the map by its neighborhoods: images next to each other look alike to the model. The gaps between clusters and the size of a cluster carry little meaning in t-SNE, so don't compare them.

## Create a t-SNE Plot of a Dataset

This example embeds the 1,000 images of the [Construction-PPE dataset](../datasets/detect/construction-ppe.md) with YOLO26n and colors each point by its split. It needs scikit-learn (`pip install scikit-learn`); Matplotlib comes with `ultralytics`.

!!! example "t-SNE plot of train and val images"

    === "Python"

        ```python
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        from sklearn.manifold import TSNE

        from ultralytics import YOLO
        from ultralytics.data.utils import check_det_dataset

        data = check_det_dataset("construction-ppe.yaml")  # downloads the dataset on first use
        files = {split: sorted(Path(data[split]).glob("*.jpg")) for split in ("train", "val")}

        model = YOLO("yolo26n.pt")
        features, splits = [], []
        for split, paths in files.items():
            for embedding in model.embed(paths, stream=True, verbose=False):  # one 1D tensor per image
                features.append(embedding.cpu().numpy())
                splits.append(split)
        features, splits = np.stack(features), np.array(splits)  # (1000, 256) for YOLO26n

        points = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(features)

        for split, color in (("train", "tab:blue"), ("val", "tab:orange")):
            mask = splits == split
            plt.scatter(points[mask, 0], points[mask, 1], s=8, c=color, alpha=0.7, label=f"{split} ({mask.sum()})")
        plt.legend()
        plt.title("Construction-PPE image embeddings (YOLO26n, t-SNE)")
        plt.axis("off")
        plt.savefig("tsne.png", dpi=200, bbox_inches="tight")
        ```

After the dataset download, the script took about 25 seconds on a 16-thread CPU. It saves this plot:

<p align="center"><img width="800" src="https://cdn.ul.run/i/a21e91bf4c653cab090a221549eee0c1.avif" alt="t-SNE scatter plot of Construction-PPE image embeddings with 800 train points in blue and 200 val points in orange spread evenly through every cluster"></p>

The 200 val points are spread through every cluster of the 800 train points, so val tests the same kinds of scene as training and its [metrics](yolo-performance-metrics.md) cover them. Watch for the opposite: a cluster with only train points suggests val doesn't test those scenes, and val points with no train points around them suggest scenes training lacks. Because t-SNE keeps neighborhoods but not distances, confirm a suspected gap by checking those images' nearest neighbors in the original embeddings, for example by cosine similarity on `features`. To color by something else, such as the class an image contains or the camera it came from, replace `splits` with that label.

## See What Each Cluster Holds

Points alone don't say what a cluster is. Drawing a thumbnail at a sample of the points does. Run this after the example above, which defines `files` and `points`:

```python
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

paths = files["train"] + files["val"]  # same order as points
fig, ax = plt.subplots(figsize=(12, 12))
ax.scatter(points[:, 0], points[:, 1], s=2, c="lightgray")
rng = np.random.default_rng(0)
for i in rng.choice(len(paths), size=150, replace=False):
    thumb = Image.open(paths[i]).convert("RGB")
    thumb.thumbnail((80, 80))
    ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(thumb)), points[i], frameon=False))
ax.axis("off")
fig.savefig("tsne_thumbnails.jpg", dpi=150, bbox_inches="tight")
```

The map at the top of this page is its output. Wide views of sites and warehouses, where workers are small, gather on the left; closer shots of workers in high-visibility vests and beside forklifts fill the right; and a few fisheye frames from a doorway camera sit together apart from the rest. A small group like that is worth a look before training: it may be a camera you deploy to and need more images from, or data that doesn't belong.

## Choose the Model, Layer, and t-SNE Settings

| Setting               | Where                  | Guidance                                                                                                                                                                                         |
| --------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Model                 | `YOLO("...")`          | Any Ultralytics PyTorch `.pt` model, including your own trained weights, which group images by what your model learned. Exported formats such as ONNX have no layers to embed and raise an error |
| Layer                 | `embed=[...]`          | The second-to-last layer by default. Pass layer indices to concatenate the pooled outputs of several layers: for YOLO26n, `model.embed(paths, embed=[10, 22])` returns 512 values per image      |
| Image size and device | `imgsz`, `device`, ... | `model.embed()` takes the same [inference arguments](../modes/predict.md#inference-arguments) as `model.predict()`, except `tile`                                                                |
| Perplexity            | `TSNE(perplexity=30)`  | Roughly how many neighbors each point considers. scikit-learn requires it to be below the number of images; lower values separate small groups, higher values show broader structure             |
| Reproducibility       | `random_state`         | Fix it, as above, to get the same layout on each run                                                                                                                                             |

!!! tip "No code on Ultralytics Platform"

    For a dataset on [Ultralytics Platform](../platform/index.md), click **Analyze Dataset** in its [Clustering](../platform/data/datasets.md#clustering) panel, which then draws an interactive 2D map of its images in the browser, colored by split, class, or image properties, and a lasso selection filters the gallery to the images in any region.

## FAQ

### How do I color a t-SNE plot by class?

Build a list with one label per image, in the same order as `points`, and use it in place of `splits`. For a YOLO detection dataset, read each image's label file in the matching `labels/` folder and take, for example, its most frequent class ID, with a separate label for images that have no objects. Images of one class that land in another class's cluster are worth checking for wrong labels.

### Why does my t-SNE plot look different every time?

t-SNE starts from a random state, so each run can rotate, mirror, or rearrange the clusters. Pass a fixed `random_state` to `TSNE` to get the same layout from the same embeddings. The neighborhoods, which images sit next to which, should stay similar between runs even when the layout changes.

### Should I use t-SNE or PCA to visualize embeddings?

PCA is a fast linear projection that keeps the largest directions of variation, so it shows broad trends but often squeezes clusters together. t-SNE keeps each image's nearest neighbors close, which makes clusters and outliers easier to see, at the cost of distances between clusters losing their meaning. A common approach is to try both, or to reduce to about 50 dimensions with PCA before running t-SNE on large embedding vectors.

### Can I find duplicate or near-duplicate images with t-SNE?

Use the embeddings themselves, not the 2D t-SNE coordinates: two images whose embedding vectors have a cosine similarity close to 1 are likely near-duplicates. The t-SNE map helps you spot where such tight groups are. The [Similarity Search guide](similarity-search.md) uses the same cosine similarity to rank a folder of images against a text query.
