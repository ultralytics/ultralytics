<a href="https://www.ultralytics.com" target="_blank"><img src="https://raw.githubusercontent.com/ultralytics/assets/main/logo/Ultralytics_Logotype_Original.svg" width="320" alt="Ultralytics logo"></a>

# Ultralytics Model Configurations

The YAML files in this directory define the layers, connections, and sizes of [Ultralytics models](https://docs.ultralytics.com/models). Start with the [Model YAML Configuration Guide](https://docs.ultralytics.com/guides/model-yaml-config) to customize an architecture.

<img width="1024" src="https://cdn.ul.run/i/a563b72f7404e71fb4c61b7710d28acf.avif" alt="Model YAML configuration workflow.">

## Configuration Structure

Open [`26/yolo26.yaml`](26/yolo26.yaml) to see how a detection model is organized.

- **Parameters** set the class count (`nc`) and model sizes (`scales`). Loading `yolo26n.yaml` selects the `n` scale with depth 0.50 and width 0.25.
- **Backbone** layers extract features from the input image.
- **Head** layers combine features and produce task-specific outputs. Compare the [detection](26/yolo26.yaml), [instance segmentation](26/yolo26-seg.yaml), [semantic segmentation](26/yolo26-sem.yaml), [depth](26/yolo26-depth.yaml), [classification](26/yolo26-cls.yaml), [pose](26/yolo26-pose.yaml), and [OBB](26/yolo26-obb.yaml) configurations.

Each layer uses `[from, repeats, module, args]`. Layer indices continue from the backbone into the head.

```yaml
- [-1, 1, Conv, [64, 3, 2]]
```

This layer takes the previous output (`-1`) and applies one convolution with 64 output channels before width scaling, a 3 × 3 kernel, and stride 2. See [connection patterns](https://docs.ultralytics.com/guides/model-yaml-config#connection-patterns) for layers with multiple inputs.

## Train from YAML

Use a YAML file to build the architecture from scratch or a `.pt` checkpoint to start with pretrained weights.

```bash
yolo detect train model=yolo26n.yaml data=coco8.yaml epochs=100 imgsz=640
```

```python
from ultralytics import YOLO

model = YOLO("yolo26n.yaml")
model.info()
model.train(data="coco8.yaml", epochs=100, imgsz=640)
```

## Train a YOLO26 P2 Model from Pretrained Weights

[`yolo26-p2.yaml`](26/yolo26-p2.yaml) adds a stride-4 output for small objects. It ships as YAML only. Load the standard YOLO26n weights to initialize layers that match by name and shape.

```python
from ultralytics import YOLO

model = YOLO("yolo26n-p2.yaml").load("yolo26n.pt")
print(model.model.stride)  # tensor([ 4.,  8., 16., 32.])
model.train(data="coco8.yaml", epochs=100, imgsz=640)
```

```bash
yolo train model=yolo26n-p2.yaml pretrained=yolo26n.pt data=coco8.yaml epochs=100 imgsz=640
```

For custom architectures, see [available modules](https://docs.ultralytics.com/guides/model-yaml-config#available-modules), [custom module integration](https://docs.ultralytics.com/guides/model-yaml-config#custom-module-integration), and [troubleshooting](https://docs.ultralytics.com/guides/model-yaml-config#troubleshooting).

## Contribute New Models

See the [Contributing Guide](https://docs.ultralytics.com/help/contributing) to submit a model configuration or an architecture improvement.
