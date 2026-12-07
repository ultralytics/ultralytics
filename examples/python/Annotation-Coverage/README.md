# Train YOLO26 with partial class annotations

This example adapts the annotation-coverage loss in Chapter 3 of Jonathan Hart's [*Machine Learning for Digital Appraisal of Book Conditions*](https://proquest.com/docview/3419190957) (ProQuest publication no. 32908007). It demonstrates the [custom trainer approach discussed upstream](https://github.com/orgs/ultralytics/discussions/15710).

The trainer passes a boolean class coverage mask for each image. The loss keeps classification terms for covered classes and for assigned positive targets, including soft positives. Stock target assignment and box regression still use all available annotations. Validation uses the original labels. This example handles whole-class annotation gaps. It assumes annotations within covered classes are complete.

## Run the comparison

From the Ultralytics checkout, install the package and download the [COCO128 archive](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip). Extract the archive, then run:

```bash
python -m pip install -e .
env -u ULTRALYTICS_API_KEY YOLO_CONFIG_DIR="$(mktemp -d)" \
    python examples/python/Annotation-Coverage/train.py /path/to/coco128 /path/to/new-comparison-directory
```

The script sorts images by filename within two groups, images with and without a person annotation. It holds out images with zero-based indices divisible by five in each group and withholds all person annotations from odd-indexed training images in the person-positive group. The generated split and the list of images with withheld labels are saved under `dataset/`. Both runs see the same training images and remaining labels. Image-mixing augmentations are disabled to preserve the meaning of each image's mask.

The script uses a single device and defaults to CPU. It saves run logs and checkpoints alongside `per_class.csv` with validation precision, recall, AP50, and AP50–95 from each run's best checkpoint. The default checkpoint was pretrained on COCO, so the held-out images are held out from this fine-tuning run only. Use `--model yolo26n.yaml` to run with random initialization. The small split makes this a demonstration. Its results can vary substantially across splits or seeds.

## Check the loss

```bash
python -m pytest -q examples/python/Annotation-Coverage/test_coverage.py
```
