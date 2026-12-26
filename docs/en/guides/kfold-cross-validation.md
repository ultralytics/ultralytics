---
comments: true
description: Split a YOLO detection dataset into k folds with scikit-learn KFold, write a dataset YAML per fold, and train an Ultralytics YOLO26 model on each fold to estimate generalization.
keywords: Ultralytics, YOLO, K-Fold Cross Validation, object detection, sklearn, pandas, PyYAML, machine learning, dataset split
---

# K-Fold Cross Validation with Ultralytics

## Introduction

This guide shows how to implement [K-Fold Cross Validation](https://www.ultralytics.com/glossary/cross-validation) for [object detection](https://www.ultralytics.com/glossary/object-detection) datasets in the Ultralytics ecosystem. It uses the YOLO detection format and Python libraries such as scikit-learn, pandas, and PyYAML to walk through the setup, generating feature vectors, running a K-Fold dataset split, and training an Ultralytics YOLO26 model on each fold.

<p align="center">
  <img width="800" src="https://cdn.ul.run/i/03cfaaf1b9825617174407b4b4b49691.avif" alt="K-fold cross validation on African Wildlife images: each of five folds serves once as the validation fold">
</p>

Whether your project involves the African Wildlife dataset or a custom data source, this tutorial helps you understand and apply K-Fold Cross Validation to estimate how well your [machine learning](https://www.ultralytics.com/glossary/machine-learning-ml) model generalizes. While we're applying `k=5` folds for this tutorial, keep in mind that the optimal number of folds can vary depending on your dataset and the specifics of your project. K-Fold Cross Validation delivers the most value when your dataset is small, noisy, or highly variable; for large, diverse datasets, a [well-constructed train/val/test split](https://academy.ultralytics.com/courses/computer-vision-foundations/splits-that-tell-the-truth) is usually sufficient.

## Setup

- Your annotations should be in the [YOLO detection format](../datasets/detect/index.md).

- For our demonstration, we use the [African Wildlife](../datasets/detect/african-wildlife.md) dataset, which downloads automatically on first use.
    - The guide folds its 1,247 train and val images and leaves its 216 test images untouched.
    - It includes 4 class labels, with the instance counts in the folded images listed below.

| Class Label | Instance Count |
| :---------- | :------------: |
| buffalo     |      541       |
| elephant    |      670       |
| rhino       |      482       |
| zebra       |      721       |

Create a new Python virtual environment (`venv`) for your project, activate it, and install Ultralytics, scikit-learn, pandas, and PyYAML:

```bash
pip install -U ultralytics scikit-learn pandas pyyaml
```

## Generating Feature Vectors for Object Detection Dataset

1. Start by creating a new `example.py` Python file for the steps below.

2. Load the training and validation images listed in your dataset YAML with the Ultralytics `YOLODataset` class, leaving the test split untouched. The train and val splits must not share images (`coco128.yaml` uses the same folder for both): shared images are pooled twice, which inflates the val folds and makes the class-ratio table in [K-Fold Dataset Split](#k-fold-dataset-split) disagree with the written fold lists.

    ```python
    from pathlib import Path

    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset

    yaml_file = "african-wildlife.yaml"  # or path/to/data.yaml for your own dataset
    data = check_det_dataset(yaml_file)
    dataset_path = Path(data["path"])
    sources = []
    for split in ("train", "val"):
        source = data.get(split)
        if source:
            sources.extend(source if isinstance(source, list) else [source])
    dataset = YOLODataset(sources, data=data, augment=False)
    images = [Path(p) for p in dataset.im_files]
    ```

3. Now, take the class names and their indices from the parsed dataset YAML.

    ```python
    classes = data["names"]
    cls_idx = sorted(classes.keys())
    ```

4. Initialize an empty `pandas` DataFrame.

    ```python
    import pandas as pd

    labels_df = pd.DataFrame(0.0, columns=cls_idx, index=images)
    ```

5. Count the instances of each class label present in the annotation files.

    ```python
    from collections import Counter

    for image, label in zip(images, dataset.labels):
        lbl_counter = Counter(label["cls"].flatten().astype(int))
        labels_df.loc[image, list(lbl_counter)] = list(lbl_counter.values())
    ```

6. The following is a sample view of the populated DataFrame:

    ```text
                                                                   0    1    2    3
    /path/to/datasets/african-wildlife/images/train/1 (100).jpg  3.0  0.0  0.0  0.0
    /path/to/datasets/african-wildlife/images/train/1 (101).jpg  4.0  0.0  0.0  0.0
    /path/to/datasets/african-wildlife/images/train/1 (104).jpg  2.0  0.0  0.0  0.0
    /path/to/datasets/african-wildlife/images/train/2 (150).jpg  0.0  1.0  0.0  0.0
    /path/to/datasets/african-wildlife/images/train/3 (218).jpg  0.0  0.0  1.0  0.0
    /path/to/datasets/african-wildlife/images/val/2 (198).jpg    0.0  2.0  0.0  0.0
    /path/to/datasets/african-wildlife/images/val/4 (97).jpg     0.0  0.0  0.0  2.0
    ```

The rows use absolute image paths, and the columns correspond to class-label indices. Missing labels remain all-zero background rows. This data structure enables the application of K-Fold Cross Validation to an object detection dataset.

## K-Fold Dataset Split

1. Now we will use the `KFold` class from `sklearn.model_selection` to generate `k` splits of the dataset.
    - Important:
        - Setting `shuffle=True` assigns images to folds at random. `KFold` does not balance classes, so check the class distribution with the ratio table in step 3.
        - By setting `random_state=M` where `M` is a chosen integer, you can obtain repeatable results.

    ```python
    from sklearn.model_selection import KFold

    ksplit = 5
    kf = KFold(n_splits=ksplit, shuffle=True, random_state=20)  # setting random_state for repeatable results

    kfolds = list(kf.split(labels_df))
    ```

2. The dataset has now been split into `k` folds, each having a list of `train` and `val` indices. We will construct a DataFrame to display these results more clearly.

    ```python
    folds = [f"split_{n}" for n in range(1, ksplit + 1)]
    folds_df = pd.DataFrame(index=labels_df.index, columns=folds)

    for i, (train, val) in enumerate(kfolds, start=1):
        folds_df.loc[labels_df.index[train], f"split_{i}"] = "train"
        folds_df.loc[labels_df.index[val], f"split_{i}"] = "val"
    ```

3. Now we will calculate the distribution of class labels for each fold as a ratio of the classes present in `val` to those present in `train`.

    ```python
    fold_lbl_distrb = pd.DataFrame(index=folds, columns=cls_idx)

    for n, (train_indices, val_indices) in enumerate(kfolds, start=1):
        train_totals = labels_df.iloc[train_indices].sum()
        val_totals = labels_df.iloc[val_indices].sum()

        # To avoid division by zero, we add a small value (1E-7) to the denominator
        ratio = val_totals / (train_totals + 1e-7)
        fold_lbl_distrb.loc[f"split_{n}"] = ratio
    ```

    The ideal scenario is for all class ratios to be reasonably similar for each split and across classes, close to `1 / (k - 1)`, which is 0.25 for `k=5`. This, however, will be subject to the specifics of your dataset. On African Wildlife every split holds 249 or 250 val images out of 1,247, yet the per-class ratios spread wider, because `KFold` moves whole images and instances cluster in them (a single zebra image holds up to 25 zebras). Rounded to three decimals:

    ```text
                 0      1      2      3
    split_1  0.202  0.288  0.208  0.428
    split_2  0.235  0.223  0.289  0.235
    split_3  0.273  0.306  0.223  0.172
    split_4  0.316  0.203  0.265  0.186
    split_5  0.230  0.236  0.268  0.260
    ```

4. Write image lists and a dataset YAML for each split. [Text lists of image paths](../datasets/detect/index.md#ultralytics-yolo-format) avoid copying the dataset `k` times, and each YAML keeps the class names and task keys, such as `kpt_shape` for pose, from the original dataset YAML.

    ```python
    import yaml

    save_path = dataset_path / f"{ksplit}-Fold_Cross-val"
    save_path.mkdir(parents=True, exist_ok=True)
    ds_yamls = []

    for split in folds_df.columns:
        for partition in ("train", "val"):
            split_images = folds_df.index[folds_df[split] == partition]
            paths = "\n".join(map(str, split_images))
            (save_path / f"{split}_{partition}.txt").write_text(f"{paths}\n")

        dataset_yaml = save_path / f"{split}.yaml"
        ds_yamls.append(dataset_yaml)
        with open(dataset_yaml, "w") as ds_y:
            yaml.safe_dump(
                {
                    "path": save_path.as_posix(),
                    "train": f"{split}_train.txt",
                    "val": f"{split}_val.txt",
                    **{
                        key: data[key] for key in ("names", "channels", "kpt_shape", "flip_idx", "kpt_names") if key in data
                    },
                },
                ds_y,
            )
    ```

## Save Records (Optional)

Optionally, you can save the records of the K-Fold split and label distribution DataFrames as CSV files for future reference.

```python
folds_df.to_csv(save_path / "kfold_datasplit.csv")
fold_lbl_distrb.to_csv(save_path / "kfold_label_distribution.csv")
```

## Train YOLO using K-Fold Data Splits

1. Train a fresh Ultralytics YOLO26 model on each fold's dataset YAML. With `project="kfold_demo"`, the runs are saved to `runs/detect/kfold_demo/fold_1` through `fold_5`; see [where training results are saved](../modes/train.md#where-training-results-are-saved) for how `project` and `name` set the folder.

    ```python
    from ultralytics import YOLO

    weights_path = "yolo26n.pt"
    results = {}

    # Define your additional arguments here
    batch = 16
    project = "kfold_demo"
    epochs = 100

    for k, dataset_yaml in enumerate(ds_yamls):
        model = YOLO(weights_path)
        results[k] = model.train(
            data=dataset_yaml, epochs=epochs, batch=batch, project=project, name=f"fold_{k + 1}"
        )  # include any additional train arguments
    ```

2. Each `model.train()` call returns the validation metrics of that fold's best checkpoint. Collect the mAP50-95 of every fold and compute the mean and the standard deviation.

    ```python
    scores = pd.Series({k + 1: r.box.map for k, r in results.items()}, name="mAP50-95")
    print(scores.round(3))
    print(f"mean {scores.mean():.3f}, std {scores.std():.3f}")
    ```

Compare the validation scores across folds to see how much performance depends on the split. Each run reuses the same pool of examples with a different fold held out. After choosing your training settings, train a fresh model on the full cross-validation pool and evaluate it on the untouched test set.

## FAQ

### What is K-Fold Cross Validation and why is it useful in object detection?

K-Fold Cross Validation divides your data into `k` folds. Train a fresh model on `k - 1` folds and use the remaining fold as [validation data](https://www.ultralytics.com/glossary/validation-data). Repeat until every fold has served as validation data once. The mean score estimates performance on unseen examples, and the spread shows how sensitive that estimate is to the split.

### How should I design folds for other YOLO tasks like segmentation, classification, pose, or OBB?

The workflow in this guide targets the Ultralytics YOLO detection format. The same code splits instance segmentation, pose, and OBB datasets when you train matching weights such as `yolo26n-seg.pt`, while single-label classification datasets are class folders that need a folder-based split. The task changes how you compose the folds, not whether cross-validation helps:

| Task       | Fold design                                                                                                                                                                |
| :--------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `detect`   | Split at the image level, balancing object and class distributions across folds. Keep related images (same patient, video sequence, camera, or site) within a single fold. |
| `segment`  | Use the same image-level strategy as detection, additionally preserving mask and class coverage in every fold.                                                             |
| `classify` | Prefer stratified folds so class frequencies stay balanced between training and validation.                                                                                |
| `pose`     | Split by subject or sequence so the same person or animal never appears on both sides of a fold.                                                                           |
| `obb`      | Split at the image level, keeping tiles or crops from the same scene together — especially important for aerial imagery.                                                   |

Whatever the task, keep near-duplicate and related samples out of opposing folds: that kind of [leakage](https://www.ultralytics.com/glossary/data-leakage) inflates validation metrics well beyond what the model will achieve in production.
