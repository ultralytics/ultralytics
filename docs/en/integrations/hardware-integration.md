---
comments: true
description: How hardware vendors add an Ultralytics YOLO export format, from the evidence needed first to the exporter and backend structure, registration, docs and tests.
keywords: Ultralytics, YOLO, hardware integration, export format, contribute, NPU, accelerator, exporter, AutoBackend, partner integration, edge AI
---

# Contribute a Hardware Integration

This page is for hardware vendors and contributors who want Ultralytics YOLO models to run on a new accelerator, NPU or runtime. It covers what to settle before writing code, how an export format is structured, every place a new format must be registered, and what a pull request needs to show. Read the [Contributing Guide](../help/contributing.md) first and sign the [Contributor License Agreement](../help/CLA.md).

## Start with the Need

Every `format=` is code that Ultralytics tests and maintains for as long as it ships, so a new format has to do something users cannot already do. Answer these three questions in an issue or in the pull request description before you write the exporter:

1. **Who asks for it?** Link issues, discussions or projects from users other than your own team that run Ultralytics models on the hardware.
2. **What serves those users today?** If your SDK already ships a maintained conversion workflow for Ultralytics models, or its compiler accepts the Ultralytics [ONNX](onnx.md) export directly, the better contribution is usually an integrations page that walks users through that workflow, as the [Ambarella](ambarella.md) page does, with no new export format.
3. **What does `format=` add over that?** Give a number: accuracy against the workflow users run today, latency, or the steps it removes.

A format can also ship export-only, with deployment through your runtime described on its page, as [D-Robotics RDK](rdk.md) does. A runtime backend that lets `predict` and `val` run the exported model can follow in its own pull request.

## Export

Every format is one row in `export_formats()`, one `export_<format>()` method on the `Exporter` in [`ultralytics/engine/exporter.py`](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/engine/exporter.py), and one converter module in [`ultralytics/utils/export/`](https://github.com/ultralytics/ultralytics/tree/main/ultralytics/utils/export).

### The `export_formats()` Row

| Column      | What to set                                                                                                                                                                                                                                              |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Format`    | The display name, for example `Huawei Ascend`.                                                                                                                                                                                                           |
| `Argument`  | The `format=` value, which also names the `export_<format>()` method that `Exporter.__call__` dispatches to.                                                                                                                                             |
| `Suffix`    | A unique file or directory suffix such as `_partner_model`. `AutoBackend._model_type()` detects the format from it.                                                                                                                                      |
| `CPU`/`GPU` | `False` when the model runs only on your accelerator. `benchmark()`, which CI runs on every pull request, skips formats with neither.                                                                                                                    |
| `Arguments` | The existing arguments the format accepts. `validate_args()` rejects any other non-default argument. Do not add a new argument to `ultralytics/cfg/default.yaml`: select the target chip with `name`, as RKNN, Qualcomm QNN, Hailo and Huawei Ascend do. |
| `Env`       | The `EXPORT_ENVS` entry CI exports the format in: `base` when the SDK installs alongside the test dependencies, or an `isolated-<format>` entry for a toolchain with conflicting pins, built by `.github/scripts/create-export-env.py --env <id>`.       |

Precision is the single `quantize` argument. Add the format to each precision set it supports (`FP16_FORMATS`, `INT8_FORMATS`, `W8A16_FORMATS`, `W8A32_FORMATS`) and to `FP32_UNSUPPORTED_FORMATS` if it cannot run FP32. An INT8-only format also joins the `if self.args.quantize is None and fmt in {...}` set in `Exporter.__call__`, which makes INT8 its default. Do not use the legacy `half`, `int8` or `end2end` arguments.

### The Export Method and Converter

Keep the method thin and put the conversion in `ultralytics/utils/export/<format>.py`, re-exported from `ultralytics/utils/export/__init__.py`. The smallest complete example is Huawei Ascend: `export_ascend()` caps the ONNX opset the compiler accepts and passes `self.export_onnx()` to `onnx2ascend()`, which checks that the compiler is on `PATH`, runs it once with `subprocess.run(..., check=True)` and saves `metadata.yaml` next to the compiled model.

```python
@try_export
def export_partner(self, prefix=colorstr("Partner:")):
    """Export YOLO model to Partner format."""
    from ultralytics.utils.export.partner import onnx2partner

    self.args.opset = min(self.args.opset or 17, 17)  # the Partner ONNX parser accepts opset<=17
    return onnx2partner(
        onnx_file=self.export_onnx(),
        output_dir=self.file.parent / f"{self.file.stem}_partner_model",
        dataset=self.get_int8_calibration_dataloader(prefix),
        name=self.args.name,
        metadata=self.metadata,
        prefix=prefix,
    )
```

Reuse what the exporter already owns instead of writing your own:

- **ONNX.** A compiler that reads ONNX takes `self.export_onnx()`, which already applies `nms`, `dynamic`, `simplify` and the model metadata.
- **Calibration.** `self.get_int8_calibration_dataloader(prefix)` reads `data` and `fraction`. SDKs that take a preprocessing callback get `self._transform_fn`.
- **Head cut.** A quantizer that needs the box decode outside the INT8 graph cuts it with `head_outputs()` in `ultralytics/utils/export/onnx.py` and the exporter's `_head_scope()`, as RKNN and RDK do.
- **Model changes.** Wrap the model at export time with an `ExportWrapper` subclass, as `QNNModel` does. Never add format branches to `ultralytics/nn/modules/head.py`.
- **Logging and errors.** `@try_export` times the export, logs success or failure and rejects an output under 0.1 MB. Unsupported tasks, hosts and models are `assert` statements in the method, which `benchmark()` reports as skips.

Leave out what no other converter carries: staging directories, timeouts, retained logs, fallbacks between two build paths and post-compile verification. If the compiler fails, it should exit non-zero.

### Dependencies

Your SDK must not change what other users install. Put it in its own `export-<format>` group under `[project.optional-dependencies]` in [`pyproject.toml`](https://github.com/ultralytics/ultralytics/blob/main/pyproject.toml), never in the aggregate `export` group, and import it inside the converter. It must install from PyPI or another public index that CI can reach, with `>=` floors and no upper caps unless a known break needs one. Reference the group in the format's `EXPORT_ENVS` entry so CI installs it.

## Runtime

A backend lets `predict`, `val`, `track` and `benchmark` run the exported model. Implement it in `ultralytics/nn/backends/<format>.py` as a subclass of `BaseBackend` with `load_model()` and `forward()`, export it from `ultralytics/nn/backends/__init__.py` and add it to `AutoBackend._BACKEND_MAP` under the `Argument` value:

```python
from __future__ import annotations


class PartnerBackend(BaseBackend):
    """Partner runtime inference backend."""

    def load_model(self, weight: str | Path) -> None:
        """Load a Partner model directory."""
        check_requirements("partner-runtime")
        import partner_runtime

        w = Path(weight)
        self.model = partner_runtime.Model(str(next(w.rglob("*.partner"))))
        self.apply_metadata(self.read_metadata(w))

    def forward(self, im: torch.Tensor):
        """Run inference and return the runtime's outputs."""
        return self.model.run(im.cpu().numpy())
```

`forward()` may return NumPy arrays: `AutoBackend` converts them to tensors on the inference device. `read_metadata()` finds the `metadata.yaml` your converter saved without importing your SDK, which is also how `YOLO("yolo26n_partner_model")` learns the task. If your runtime expects NHWC input, supports FP16 or runs on a CUDA GPU, add the format to the matching set in `AutoBackend.__init__()`.

## Register the Format Everywhere

A format that is missing from one of these lists is wrong somewhere for users. Copy the row of a neighboring format.

- **Code:** the `format` comment in `ultralytics/cfg/default.yaml`; the format tables in the module docstrings of `ultralytics/engine/exporter.py`, `ultralytics/utils/benchmarks.py`, `ultralytics/engine/predictor.py` and `ultralytics/engine/validator.py`; and, with a backend, the suffix table in the `AutoBackend` docstring.
- **Docs:** the integration page described below; [`docs/macros/export-table.md`](https://github.com/ultralytics/ultralytics/blob/main/docs/macros/export-table.md); the `opset` row of `docs/macros/export-args.md` if the format caps it; the quantization table in [`docs/en/modes/export.md`](../modes/export.md); [`docs/en/integrations/index.md`](index.md); both lists in [`docs/en/guides/model-deployment-options.md`](../guides/model-deployment-options.md); the `Hardware & devices` navigation in `mkdocs.yml`; the export formats table in `examples/tutorial.ipynb`; and the reference pages, which `python docs/build_reference.py` generates from your docstrings.
- **Ultralytics Platform:** say in the pull request whether the export needs anything a cloud export cannot provide, such as hardware or a toolchain that only runs on one host. Platform support, the Platform pages and the "Export to ... in the cloud" hint in `ultralytics/engine/model.py` are settled in review.

## Write the Integration Page

Add `docs/en/integrations/<format>.md` with the same sections as every export page, in this order: **At a Glance**, **Quickstart**, **Supported Tasks**, **Export Arguments**, **Output Format**, **Deploy**, **Limitations and Troubleshooting**, **Benchmarks**, **About** your company or product, and **FAQ**. [Huawei Ascend](ascend.md) and [D-Robotics RDK](rdk.md) are good pages to copy. Run every command on the page in a fresh environment, and state the device, precision, SDK version and dataset behind each number.

## Test and Show the Results

- **Tests.** Add tests to `tests/test_exports.py` named `test_export_<format>` or `test_export_<format>_<detail>`, so that CI, which runs the file once per `--export-env`, runs each one only in its format's `Env`. Use the `isolated_model` fixture and run the real export and inference, never a mock of the platform or device. When CI cannot install your toolchain, add no test and put the evidence in the pull request instead.
- **Evidence.** Export every task you support and measure the exported model on a few hundred validation images against the PyTorch model, with `val()` when the format has a backend and through your simulator when it does not. Post the commands, the versions and the results in the pull request, plus latency on the device if you have it. Reviewers rerun what they can.
- **Size.** Ultralytics treats a pull request that adds more than 50 net non-documentation code lines, or any new argument, as an exception the author must justify. Keep the converter in the shape above and explain in the description why each remaining part cannot be smaller or reuse existing code.

## Maintenance

An integration stays in Ultralytics only while it keeps working. Give a GitHub handle we can tag on issues and failing CI for the format, and update the dependency floors and the integration page when your SDK releases a new version. A format that stays broken may be removed in a future release.
