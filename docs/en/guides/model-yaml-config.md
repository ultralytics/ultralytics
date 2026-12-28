---
comments: true
description: Structure and customize Ultralytics model architectures with YAML configuration files, covering module definitions, layer connections, scaling, custom modules, and training P2 and other custom YAMLs from pretrained weights.
keywords: Ultralytics, YOLO, model architecture, YAML configuration, neural networks, deep learning, backbone, head, modules, custom models, YOLO P2, yolo26-p2, small object detection, pretrained weights
---

# Model YAML Configuration Guide

The model [YAML](https://www.ultralytics.com/glossary/yaml) configuration file serves as the architectural blueprint for Ultralytics [neural networks](https://www.ultralytics.com/glossary/neural-network-nn). It defines how layers connect, what parameters each module uses, and how the entire network scales across different model sizes.

```mermaid
flowchart LR
    Y([yolo26.yaml]) --> P["Parameters<br>nc, scales"]
    Y --> B["Backbone<br>Conv, C3k2, SPPF, C2PSA"]
    Y --> H["Head<br>Upsample, Concat, C3k2, Detect"]
    P --> M["parse_model()"]
    B --> M
    H --> M
    M --> O([YOLO26n, s, m, l or x])
```

## Configuration Structure

Model YAML files are organized into three main sections that work together to define the architecture.

### Parameters Section

The **parameters** section specifies the model's global characteristics and scaling behavior:

```yaml
# Parameters
nc: 80 # number of classes
scales: # compound scaling constants [depth, width, max_channels]
    n: [0.50, 0.25, 1024] # nano: shallow layers, narrow channels
    s: [0.50, 0.50, 1024] # small: shallow depth, standard width
    m: [0.50, 1.00, 512] # medium: moderate depth, full width
    l: [1.00, 1.00, 512] # large: full depth and width
    x: [1.00, 1.50, 512] # extra-large: maximum performance
kpt_shape: [17, 3] # pose models only
```

- `nc` sets the number of classes the model predicts.
- `scales` define compound scaling factors that adjust model depth, width, and maximum channels to produce different size variants (nano through extra-large).
- `kpt_shape` applies to pose models. It can be `[N, 2]` for `(x, y)` keypoints or `[N, 3]` for `(x, y, visibility)`.

!!! tip "Reduce redundancy with `scales`"

    The `scales` parameter lets you generate multiple model sizes from a single base YAML. For instance, when you load `yolo26n.yaml`, Ultralytics reads the base `yolo26.yaml` and applies the `n` scaling factors (`depth=0.50`, `width=0.25`) to build the nano variant.

!!! note "`nc` and `kpt_shape` are dataset-dependent"

    If your dataset specifies a different `nc` or `kpt_shape`, Ultralytics automatically overrides the model config at runtime to match the dataset YAML.

### Backbone and Head Architecture

The model architecture consists of [backbone](https://www.ultralytics.com/glossary/backbone) (feature extraction) and head (task-specific) sections:

```yaml
nc: 80

backbone:
    # [from, repeats, module, args]
    - [-1, 1, Conv, [64, 3, 2]] # 0: Initial convolution
    - [-1, 1, Conv, [128, 3, 2]] # 1: Downsample
    - [-1, 3, C2f, [128, True]] # 2: Feature processing

head:
    - [-1, 1, nn.Upsample, [None, 2, nearest]] # 3: Upsample
    - [[-1, 0], 1, Concat, [1]] # 4: Spatially compatible skip connection
    - [-1, 3, C2f, [256]] # 5: Process features
    - [[5], 1, Detect, [nc]] # 6: Detection layer
```

Layer indices continue across the backbone and head, and concatenated feature maps must have matching spatial dimensions.

## Layer Specification Format

Every layer follows the consistent pattern: **`[from, repeats, module, args]`**

| Component   | Purpose               | Examples                                                  |
| ----------- | --------------------- | --------------------------------------------------------- |
| **from**    | Input connections     | `-1` (previous), `6` (layer 6), `[4, 6, 8]` (multi-input) |
| **repeats** | Number of repetitions | `1` (single), `3` (repeat 3 times)                        |
| **module**  | Module type           | `Conv`, `C2f`, `TorchVision`, `Detect`                    |
| **args**    | Module arguments      | `[64, 3, 2]` (channels, kernel, stride)                   |

### Connection Patterns

The `from` field creates flexible data flow patterns throughout your network:

=== "Sequential Flow"

    ```yaml
    - [-1, 1, Conv, [64, 3, 2]] # Takes input from previous layer
    ```

=== "Skip Connections"

    ```yaml
    - [[-1, 6], 1, Concat, [1]] # Combines current layer with layer 6
    ```

=== "Multi-Input Fusion"

    ```yaml
    - [[4, 6, 8], 1, Detect, [nc]] # Detection head using 3 feature scales
    ```

!!! note "Layer Indexing"

    Layers are indexed starting from 0. Negative indices reference previous layers (`-1` = previous layer), while positive indices reference specific layers by their position.

### Module Repetition

The `repeats` parameter creates deeper network sections:

```yaml
- [-1, 3, C2f, [128, True]] # Creates 3 consecutive C2f blocks
- [-1, 1, Conv, [64, 3, 2]] # Single convolution layer
```

The actual repetition count gets multiplied by the depth scaling factor from your model size configuration.

## Available Modules

Modules are organized by functionality and defined in the [Ultralytics modules directory](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/nn/modules). The following tables show commonly used modules by category, with many more available in the source code:

### Basic Operations

| Module        | Purpose                              | Source                                                                                         | Arguments                               |
| ------------- | ------------------------------------ | ---------------------------------------------------------------------------------------------- | --------------------------------------- |
| `Conv`        | Convolution + BatchNorm + Activation | [conv.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/conv.py) | `[out_ch, kernel, stride, pad, groups]` |
| `nn.Upsample` | Spatial upsampling                   | [PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.Upsample.html)               | `[size, scale_factor, mode]`            |
| `nn.Identity` | Pass-through operation               | [PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.Identity.html)               | `[]`                                    |

### Composite Blocks

| Module   | Purpose                            | Source                                                                                           | Arguments                               |
| -------- | ---------------------------------- | ------------------------------------------------------------------------------------------------ | --------------------------------------- |
| `C2f`    | CSP bottleneck with 2 convolutions | [block.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/block.py) | `[out_ch, shortcut, groups, expansion]` |
| `SPPF`   | Spatial Pyramid Pooling (fast)     | [block.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/block.py) | `[out_ch, kernel_size]`                 |
| `Concat` | Channel-wise concatenation         | [conv.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/conv.py)   | `[dimension]`                           |

### Specialized Modules

| Module        | Purpose                           | Source                                                                                           | Arguments                                                |
| ------------- | --------------------------------- | ------------------------------------------------------------------------------------------------ | -------------------------------------------------------- |
| `TorchVision` | Load any torchvision model        | [block.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/block.py) | `[out_ch, model_name, weights, unwrap, truncate, split]` |
| `Index`       | Extract specific tensor from list | [conv.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/conv.py)   | `[out_ch, index]`                                        |
| `Detect`      | YOLO detection head               | [head.py](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/head.py)   | `[nc]`                                                   |

!!! info "Complete Module List"

    This represents a subset of available modules. For the full list of modules and their parameters, explore the [modules directory](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/nn/modules).

## Advanced Features

### TorchVision Integration

The TorchVision module lets you use any [TorchVision model](https://docs.pytorch.org/vision/stable/models.html) as a backbone:

=== "Python"

    ```python
    from ultralytics import YOLO

    # Model with ConvNeXt backbone
    model = YOLO("convnext_backbone.yaml")
    results = model.train(data="imagenet10", epochs=100)
    ```

=== "YAML Configuration"

    ```yaml
    nc: 1000

    backbone:
        - [-1, 1, TorchVision, [768, convnext_tiny, DEFAULT, True, 2, False]]
    head:
        - [-1, 1, Classify, [nc]]
    ```

    **Parameter Breakdown:**

    - `768`: Expected output channels
    - `convnext_tiny`: Model architecture ([available models](https://docs.pytorch.org/vision/stable/models.html))
    - `DEFAULT`: Use pretrained weights
    - `True`: Unwrap child layers before truncating them; `False` keeps the model structure and sets `head` and `heads` to `nn.Identity`
    - `2`: Truncate last 2 layers
    - `False`: Return single tensor (not list)

!!! tip "Multi-Scale Features"

    Set the last parameter to `True` to get intermediate feature maps for multi-scale detection.

### Index Module for Feature Selection

When using models that output multiple feature maps, the Index module selects specific outputs:

```yaml
nc: 80

backbone:
    - [-1, 1, TorchVision, [768, convnext_tiny, DEFAULT, True, 2, True]] # Multi-output
head:
    - [0, 1, Index, [192, 4]] # Select 4th feature map (192 channels)
    - [0, 1, Index, [384, 6]] # Select 6th feature map (384 channels)
    - [0, 1, Index, [768, 8]] # Select 8th feature map (768 channels)
    - [[1, 2, 3], 1, Detect, [nc]] # Multi-scale detection
```

## Module Resolution System

Understanding how Ultralytics locates and imports modules is crucial for customization:

### Module Lookup Process

Ultralytics uses a three-tier system in [`parse_model`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/tasks.py):

```python
# Core resolution logic
m = (
    getattr(torch.nn, m[3:])
    if m.startswith("nn.")
    else getattr(__import__("torchvision").ops, m[16:])
    if m.startswith("torchvision.ops.")
    else globals()[m]
)  # get module
```

1. **PyTorch modules**: Names starting with `'nn.'` → `torch.nn` namespace
2. **TorchVision operations**: Names starting with `'torchvision.ops.'` → `torchvision.ops` namespace
3. **Ultralytics modules**: All other names → global namespace via imports

### Module Import Chain

Standard modules become available through imports in [`tasks.py`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/tasks.py):

```python
from ultralytics.nn.modules import (  # noqa: F401
    SPPF,
    C2f,
    Conv,
    Detect,
    # ... many more modules
    Index,
    TorchVision,
)
```

## Custom Module Integration

### Source Code Modification

Modifying the source code is the most versatile way to integrate your custom modules, but it can be tricky. To define and use a custom module, follow these steps:

1. **Install Ultralytics in development mode** using the Git clone method from the [Quickstart guide](../quickstart.md#how-do-i-clone-the-ultralytics-repository-for-development).

2. **Define your module** in [`ultralytics/nn/modules/block.py`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/block.py):

    ```python
    class CustomBlock(nn.Module):
        """Custom block with Conv-BatchNorm-ReLU sequence."""

        def __init__(self, c1, c2):
            """Initialize CustomBlock with input and output channels."""
            super().__init__()
            self.layers = nn.Sequential(nn.Conv2d(c1, c2, 3, 1, 1), nn.BatchNorm2d(c2), nn.ReLU())

        def forward(self, x):
            """Forward pass through the block."""
            return self.layers(x)
    ```

3. **Expose your module at the package level** in [`ultralytics/nn/modules/__init__.py`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/__init__.py):

    ```python
    from .block import CustomBlock  # noqa makes CustomBlock available as ultralytics.nn.modules.CustomBlock
    ```

4. **Add to imports** in [`ultralytics/nn/tasks.py`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/tasks.py):

    ```python
    from ultralytics.nn.modules import CustomBlock  # noqa
    ```

5. **Add the module to `base_modules`** inside [`parse_model()`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/tasks.py). Modules in this set automatically receive input and output channels:

    ```python
    base_modules = frozenset(
        {
            # Existing modules...
            CustomBlock,
        }
    )
    ```

6. **Use the module** in your model YAML:

    ```yaml
    # custom_model.yaml
    nc: 1
    backbone:
        - [-1, 1, CustomBlock, [64]]
    head:
        - [-1, 1, Classify, [nc]]
    ```

7. **Check FLOPs** to ensure the forward pass works:

    ```python
    from ultralytics import YOLO

    model = YOLO("custom_model.yaml", task="classify")
    model.info()  # should print non-zero FLOPs if working
    ```

## Example Configurations

### Basic Detection Model

```yaml
# Simple YOLO detection model
nc: 80
scales:
    n: [0.33, 0.25, 1024]

backbone:
    - [-1, 1, Conv, [64, 3, 2]] # 0-P1/2
    - [-1, 1, Conv, [128, 3, 2]] # 1-P2/4
    - [-1, 3, C2f, [128, True]] # 2
    - [-1, 1, Conv, [256, 3, 2]] # 3-P3/8
    - [-1, 6, C2f, [256, True]] # 4
    - [-1, 1, SPPF, [256, 5]] # 5

head:
    - [-1, 1, Conv, [256, 3, 1]] # 6
    - [[6], 1, Detect, [nc]] # 7
```

### TorchVision Backbone Model

```yaml
# ConvNeXt backbone with YOLO head
nc: 80

backbone:
    - [-1, 1, TorchVision, [768, convnext_tiny, DEFAULT, True, 2, True]]

head:
    - [0, 1, Index, [192, 4]] # P3 features
    - [0, 1, Index, [384, 6]] # P4 features
    - [0, 1, Index, [768, 8]] # P5 features
    - [[1, 2, 3], 1, Detect, [nc]] # Multi-scale detection
```

### Classification Model

```yaml
# Simple classification model
nc: 1000

backbone:
    - [-1, 1, Conv, [64, 7, 2, 3]]
    - [-1, 1, nn.MaxPool2d, [3, 2, 1]]
    - [-1, 4, C2f, [64, True]]
    - [-1, 1, Conv, [128, 3, 2]]
    - [-1, 8, C2f, [128, True]]

head:
    - [-1, 1, Classify, [nc]]
```

`Classify` already performs adaptive average pooling internally.

## Train a YOLO26 P2 Model from Pretrained Weights

[`yolo26-p2.yaml`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26-p2.yaml) adds a P2 output at stride 4 to the standard P3–P5 outputs, so the head sees finer features for very small objects. It ships as a YAML only, with no `yolo26n-p2.pt` weights, so build it from the YAML and load the standard `yolo26n.pt` weights into it before training:

!!! example "Train YOLO26n-P2 from yolo26n.pt weights"

    === "Python"

        ```python
        from ultralytics import YOLO

        model = YOLO("yolo26n-p2.yaml").load("yolo26n.pt")  # build the P2 architecture, then load matching weights
        model.train(data="coco8.yaml", epochs=100, imgsz=640)
        ```

    === "CLI"

        ```bash
        yolo train model=yolo26n-p2.yaml pretrained=yolo26n.pt data=coco8.yaml epochs=100 imgsz=640
        ```

Weights load by layer name and shape, and the log reports how many tensors matched: `Transferred 360/902 items from pretrained weights` for YOLO26n. Layers 0–16, the backbone and the top-down neck down to P3, have the same indices and shapes in both YAMLs, so they load completely. The P2 branch inserted at layer 17 shifts every later layer index, so the bottom-up path and the four-output `Detect` head start mostly from random initialization and learn during training.

Check that the P2 output is really there before a long run:

```python
from ultralytics import YOLO

model = YOLO("yolo26n-p2.yaml").load("yolo26n.pt")
print(model.model.stride)  # tensor([ 4.,  8., 16., 32.]): the stride-4 entry is the P2 output
model.info()  # YOLO26n-p2 summary: 329 layers, 2,662,400 parameters, 2,662,400 gradients, 9.6 GFLOPs
```

The same check on `yolo26n.yaml` reports strides `[8, 16, 32]` and 6.2 GFLOPs, so the P2 output costs about 1.5x the compute at the same image size. Reach for it when your targets are only a few pixels wide at your training `imgsz`; otherwise the standard model is cheaper to train and run.

## Best Practices

### Architecture Design Tips

**Start Simple**: Begin with proven architectures before customizing. Use existing YOLO configurations as templates and modify incrementally rather than building from scratch.

**Test Incrementally**: Validate each modification step-by-step. Add one custom module at a time and verify it works before proceeding to the next change.

**Monitor Channels**: Ensure channel dimensions match between connected layers. The output channels (`c2`) of one layer must match the input channels (`c1`) of the next layer in the sequence.

**Use Skip Connections**: Leverage feature reuse with `[[-1, N], 1, Concat, [1]]` patterns. These connections help with gradient flow and allow the model to combine features from different scales.

**Scale Appropriately**: Choose model scales based on your computational constraints. Use nano (`n`) for edge devices, small (`s`) for balanced performance, and larger scales (`m`, `l`, `x`) for maximum accuracy.

### Performance Considerations

**Depth vs Width**: Deep networks capture complex hierarchical features through multiple transformation layers, while wide networks process more information in parallel at each layer. Balance these based on your task complexity.

**Skip Connections**: Improve gradient flow during training and enable feature reuse throughout the network. They're particularly important in deeper architectures to prevent [vanishing gradients](https://www.ultralytics.com/glossary/vanishing-gradient).

**Bottleneck Blocks**: Reduce computational cost while maintaining model expressiveness. Modules like `C2f` use fewer parameters than standard convolutions while preserving feature learning capacity.

**Multi-Scale Features**: Essential for detecting objects at different sizes in the same image. Use [Feature Pyramid Network (FPN)](https://www.ultralytics.com/glossary/feature-pyramid-network-fpn) patterns with multiple detection heads at different scales.

## Troubleshooting

### Common Issues

| Problem                                         | Cause                          | Solution                                                                                                  |
| ----------------------------------------------- | ------------------------------ | --------------------------------------------------------------------------------------------------------- |
| `KeyError: 'ModuleName'`                        | Module not imported            | Add to [`tasks.py`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/tasks.py) imports |
| Channel dimension mismatch                      | Incorrect `args` specification | Verify input/output channel compatibility                                                                 |
| `AttributeError: 'int' object has no attribute` | Wrong argument type            | Check module documentation for correct argument types                                                     |
| Model fails to build                            | Invalid `from` reference       | Ensure referenced layers exist                                                                            |

### Debugging Tips

When developing custom architectures, systematic debugging helps identify issues early:

**Use Identity Head for Testing**

Replace complex heads with `nn.Identity` to isolate backbone issues:

```yaml
nc: 1
backbone:
    - [-1, 1, CustomBlock, [64]]
head:
    - [-1, 1, nn.Identity, []] # Pass-through for debugging
```

This allows direct inspection of backbone outputs:

```python
import torch

from ultralytics import YOLO

model = YOLO("debug_model.yaml", task="detect")
output = model.model(torch.randn(1, 3, 640, 640))
print(f"Output shape: {output.shape}")  # Should match expected dimensions
```

**Model Architecture Inspection**

Checking the FLOPs count and printing out each layer can also help debug issues with your custom model config. FLOPs count should be non-zero for a valid model. If it's zero, then there's likely an issue with the forward pass. Running a simple forward pass should show the exact error being encountered.

```python
from ultralytics import YOLO

# Build model with verbose output to see layer details
model = YOLO("debug_model.yaml", task="detect", verbose=True)

# Check model FLOPs. Failed forward pass causes 0 FLOPs.
model.info()

# Inspect individual layers
for i, layer in enumerate(model.model.model):
    print(f"Layer {i}: {layer}")
```

**Step-by-Step Validation**

1. **Start minimal**: Test with simplest possible architecture first
2. **Add incrementally**: Build complexity layer by layer
3. **Check dimensions**: Verify channel and spatial size compatibility
4. **Validate scaling**: Test with different model scales (`n`, `s`, `m`)

## FAQ

### How do I change the number of classes in my model?

Set the `nc` parameter at the top of your YAML file to match your dataset's number of classes.

```yaml
nc: 5 # 5 classes
```

### Can I use a custom backbone in my model YAML?

Yes. You can use any supported module, including [TorchVision backbones](#torchvision-integration), or define your own custom module and import it as described in [Custom Module Integration](#custom-module-integration).

### How do I scale my model for different sizes (nano, small, medium, etc.)?

Use the [`scales` section](#parameters-section) in your YAML to define scaling factors for depth, width, and max channels. The model will automatically apply these when you load the base YAML file with the scale appended to the filename (e.g., `yolo26n.yaml`).

### What does the `[from, repeats, module, args]` format mean?

This format specifies how each layer is constructed:

- `from`: input source(s)
- `repeats`: number of times to repeat the module
- `module`: the layer type
- `args`: arguments for the module

### How do I troubleshoot channel mismatch errors?

Check that the output channels of one layer match the expected input channels of the next. Use `print(model.model.model)` to inspect your model's architecture.

### Where can I find a list of available modules and their arguments?

Check the source code in the [`ultralytics/nn/modules` directory](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/nn/modules) for all available modules and their arguments.

### How do I add a custom module to my YAML configuration?

Define your module in the source code, import it as shown in [Source Code Modification](#source-code-modification), and reference it by name in your YAML file.

### Can I use pretrained weights with a custom YAML?

Yes. `YOLO("custom.yaml").load("yolo26n.pt")` loads every layer whose name and shape match the checkpoint, and the log reports how many tensors transferred; layers that differ start from random initialization. [Train a YOLO26 P2 Model from Pretrained Weights](#train-a-yolo26-p2-model-from-pretrained-weights) walks through a worked example.

### How do I validate my model configuration?

Use `model.info()` to check whether FLOPs count is non-zero. A valid model should show non-zero FLOPs count. If it's zero, follow the suggestions in [Debugging Tips](#debugging-tips) to find the issue.
