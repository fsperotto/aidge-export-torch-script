# Aidge Export Torch Script

Export an Aidge `GraphView` as a readable, standalone PyTorch model. The export directory contains `model.py` and `main.py`, plus `weights.pt` for tensors from Aidge `Producer` nodes and `example_inputs.pt` if examples were supplied. Generated programs require Python and PyTorch. Install Aidge in the environment that performs the export.

## Install

Install compatible versions of `aidge_core` and any Aidge plugins used to prepare the graph, such as `aidge_backend_cpu`. Install PyTorch for the device you intend to use, then install this package from the repository root.

```bash
python -m pip install .
```

For development, use `python -m pip install -e ".[test]"` and run `python -m pytest`. The tests use Aidge CPU and PyTorch. They require no model downloads.

## Export and run a model

```python
import aidge_backend_cpu
import aidge_core as ai
import torch

from aidge_export_torch_script import export

graph = ai.FC(3, 10, name="hidden") >> ai.ReLU("activation") >> ai.FC(10, 2, name="scores")
graph.compile("cpu", ai.dtype.float32, dims=[[1, 3]])
# For a trained network, export the graph with its trained weights loaded.
export(graph, "my_export", example_inputs=[torch.ones(1, 3)])
```

```bash
python my_export/main.py
python my_export/main.py --device cpu --inputs inputs.pt --output outputs.pt
```

Create `inputs.pt` with `torch.save([input_tensor, ...], "inputs.pt")` in the input order shown in `model.py`. The runner uses bundled examples by default and requires `--inputs` when the model has inputs and no examples were bundled. It prints outputs unless `--output` is provided, in which case it saves the tuple of output tensors on CPU. Use an empty export directory or a new path when regenerating. Existing generated files are protected from overwrite.

Device selection follows `--device`, then the optional `default_device` export argument, then a uniform Aidge `cpu` or `cuda` operator backend, then CPU. Select a specific GPU with `--device cuda:1`. The runner reports an unavailable CUDA device. Inference uses eager PyTorch by default. Use `--compile` to opt in to `torch.compile` for workloads that benefit from it. Measure the first inference separately from warmed-up inference.

To call the module directly from your own code, make the export directory importable and use:

```python
from model import Model

model = Model().eval()
with torch.inference_mode():
    (scores,) = model(torch.ones(4, 3))
```

Outputs always use a tuple in graph output order. Tensors from Aidge `Producer` nodes, including weights, biases and other fixed values, are registered as PyTorch buffers under `model.producers` and move with `Model.to(device)`. Supply tensors with the layout and dtype expected by the graph. Supported models can vary dimensions such as batch size at runtime when the operators and weights allow it.

## Trace generated code to the Aidge graph

Local variables preserve Aidge node names when they are valid, distinct Python identifiers. Names that need rewriting get a safe spelling and a suffix when needed. Every emitted node has a comment with its original Aidge name, operator type, and output port. Comments also identify the original graph ports behind the `forward()` arguments and returned values.

```python
# Aidge ReLU 'activation' output[0] -> activation
activation = torch.relu(hidden)
```

## Implemented operators

The exporter supports 66 Aidge operator types.

| Aidge operators | Supported configurations |
| --- | --- |
| `Abs`, `Ceil`, `Erf`, `Exp`, `Floor`, `Ln`, `Neg`, `Reciprocal`, `Sign`, `Sqrt` | Elementwise math. Transcendental operations expect floating-point inputs |
| `Acos`, `Acosh`, `Asin`, `Asinh`, `Atan`, `Atanh`, `Cos`, `Cosh`, `Sin`, `Sinh`, `Tan`, `Tanh` | Elementwise trigonometric and hyperbolic functions |
| `Add`, `Div`, `Max`, `Min`, `Mod`, `Mul`, `Pow`, `Sub` | Elementwise operations. `Div` requires floating point. `Mod` with `fmod=False` requires integer inputs |
| `And`, `Equal`, `Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual`, `Not`, `Where` | Logical, comparison, and selection operations |
| `FC`, `MatMul` | Dense and matrix operations |
| `Conv1D`, `Conv2D`, `Conv3D` | Channels-first layouts, stride, dilation and optional bias |
| `BatchNorm2D` | NCHW inference using stored running statistics |
| `AvgPooling2D` | Floating-point NCHW, unit dilation, zero `ignore_pads` |
| `MaxPooling2D` | NCHW, row-major indices in Aidge's full-input indexing convention |
| `Clip` | Scalar bounds |
| `Concat`, `Flatten`, `Identity`, `Squeeze`, `Transpose`, `Unsqueeze` | Aidge axis and permutation conventions |
| `Gather` | Axis-based indexing with a linked indices tensor or indices and shape attributes |
| `Pad` | Constant, edge, and reflect modes |
| `Reshape`, `Shape` | Runtime dimensions, including Reshape dimensions copied from the input when specified as zero and `allow_zero=False` and Aidge's inclusive Shape end axis |
| `Resize` | Sizes or scales, nearest rounding modes and linear spatial interpolation. Edge padding and stretch aspect ratio. Linear supports half-pixel and align-corners coordinates. Nearest also supports asymmetric coordinates |
| `LeakyReLU`, `LogSoftmax`, `ReLU`, `Sigmoid`, `Softmax` | Activations with configured slope or axis where applicable |
| `Cast` | Bool, float16/32/64, int8/16/32/64, uint8 and uint64 |
| `Split` | Explicit section sizes in the operator attributes |
| `Producer` | Materialized tensors from Aidge `Producer` nodes |

Resize currently rejects cubic interpolation, ROI, antialiasing and `exclude_outside`.

`SUPPORTED_OPERATORS` exposes the operator names programmatically. The exporter raises `ExportError` with node context for unsupported operators or configurations it detects. The supported graph is feed-forward. Prepare ONNX imports and graph transformations in Aidge before export.

## Migration from the prototype

Replace calls using `export_folder_path` with the positional or keyword `output_dir`. Replace `default_input_values` and `input_dtype` with typed tensors passed through `example_inputs`. Import `Model` from `model.py` in place of importing the prototype's generated `forward.py` function.

## Aidge-to-PyTorch operator mapping

**Direct** means the exporter passes the ordered Aidge operands to one PyTorch call. **Adapted** means it translates attributes, arguments, or conventions. **Composed** means it combines operations or adds processing around the PyTorch call. This table describes the generated source. The supported configurations are listed above.

| Aidge operator | Emitted PyTorch | Translation | Details |
| --- | --- | --- | --- |
| `Abs` | `torch.abs` | Direct | |
| `Acos` | `torch.acos` | Direct | |
| `Acosh` | `torch.acosh` | Direct | |
| `Add` | `torch.add` | Direct | |
| `And` | `torch.logical_and` | Direct | |
| `Asin` | `torch.asin` | Direct | |
| `Asinh` | `torch.asinh` | Direct | |
| `Atan` | `torch.atan` | Direct | |
| `Atanh` | `torch.atanh` | Direct | |
| `AvgPooling2D` | `torch.nn.functional.avg_pool2d` | Adapted | Maps `kernel_dims`, `stride_dims`, and `ceil_mode` to `kernel_size`, `stride`, and `ceil_mode`. |
| `BatchNorm2D` | `torch.nn.functional.batch_norm` | Adapted | Reorders inputs to `(x, mean, variance, scale, shift)` and passes `epsilon` as `eps`. Uses inference mode with stored statistics. |
| `Cast` | `Tensor.to(dtype=...)` | Adapted | Maps the Aidge target dtype to the corresponding Torch dtype. |
| `Ceil` | `torch.ceil` | Direct | |
| `Clip` | `torch.clamp` | Adapted | Uses scalar `min` and `max` from attributes or extracts connected bounds with `Tensor.item()`. |
| `Concat` | `torch.cat` | Adapted | Packs the ordered operands into a list and passes Aidge `axis` as `dim`. |
| `Conv1D` | `torch.nn.functional.conv1d` | Adapted | Passes the input, weights and optional bias. Maps `stride_dims` and `dilation_dims` to `stride` and `dilation`. |
| `Conv2D` | `torch.nn.functional.conv2d` | Adapted | Passes the input, weights and optional bias. Maps `stride_dims` and `dilation_dims` to `stride` and `dilation`. |
| `Conv3D` | `torch.nn.functional.conv3d` | Adapted | Passes the input, weights and optional bias. Maps `stride_dims` and `dilation_dims` to `stride` and `dilation`. |
| `Cos` | `torch.cos` | Direct | |
| `Cosh` | `torch.cosh` | Direct | |
| `Div` | `torch.div` | Direct | |
| `Equal` | `torch.eq` | Direct | |
| `Erf` | `torch.erf` | Direct | |
| `Exp` | `torch.exp` | Direct | |
| `FC` | `torch.nn.functional.linear` | Direct | |
| `Flatten` | `Tensor.reshape` | Adapted | Normalizes the split axis and uses `math.prod` on the runtime dimensions on each side to form a two-dimensional shape. |
| `Floor` | `torch.floor` | Direct | |
| `Gather` | `Tensor indexing` | Adapted | Normalizes the axis and uses a `torch.long` index tensor at that axis. Attribute indices are materialized with `torch.tensor` and reshaped to `gathered_shape`. |
| `Greater` | `torch.gt` | Direct | |
| `GreaterOrEqual` | `torch.ge` | Direct | |
| `Identity` | `Python assignment` | Alias | Reuses the input tensor directly. |
| `LeakyReLU` | `torch.nn.functional.leaky_relu` | Adapted | Passes the Aidge `negative_slope`. |
| `Less` | `torch.lt` | Direct | |
| `LessOrEqual` | `torch.le` | Direct | |
| `Ln` | `torch.log` | Direct | |
| `LogSoftmax` | `torch.log_softmax` | Adapted | Passes Aidge `axis` as `dim`. |
| `MatMul` | `torch.matmul` | Direct | |
| `Max` | `torch.maximum` | Composed | Applies pairwise elementwise maxima in operand order. |
| `MaxPooling2D` | `torch.nn.functional.max_pool2d` | Adapted / composed | Maps kernel size, stride, dilation and ceiling mode. If indices are used, requests them and adds the batch/channel plane offset to produce full-input row-major indices. |
| `Min` | `torch.minimum` | Composed | Applies pairwise elementwise minima in operand order. |
| `Mod` | `torch.fmod` / `torch.remainder` | Adapted | Selects `torch.fmod` when `fmod=True`, otherwise `torch.remainder` for integer inputs. |
| `Mul` | `torch.mul` | Direct | |
| `Neg` | `torch.neg` | Direct | |
| `Not` | `torch.logical_not` | Direct | |
| `Pad` | `torch.nn.functional.pad` / `Tensor.index_select` | Adapted / composed | Constant mode reorders the pad pairs for `F.pad`. Edge and reflect modes build per-axis indices with `torch.arange` and adjust them before `index_select`. |
| `Pow` | `torch.pow` | Direct | |
| `Producer` | `Module.register_buffer` | Stored tensor | Registers the saved tensor under `self.producers` at model construction and reads that buffer in `forward()`. |
| `ReLU` | `torch.relu` | Direct | |
| `Reciprocal` | `torch.reciprocal` | Direct | |
| `Reshape` | `Tensor.reshape` | Adapted | Reads the shape from an attribute or tensor. With `allow_zero=False`, replaces zeros with the corresponding runtime input dimensions. |
| `Resize` | `torch.nn.functional.interpolate` / `Tensor.index_select` | Adapted / composed | Linear modes select linear, bilinear, or trilinear interpolation and set `align_corners`. Nearest modes build source coordinates per axis, apply the selected rounding and edge clamping, then use `index_select`. |
| `Shape` | `Tensor.shape → torch.tensor` | Composed | Slices runtime dimensions using Aidge's inclusive end axis and packs them into an `int64` tensor on the input device. |
| `Sigmoid` | `torch.sigmoid` | Direct | |
| `Sign` | `torch.sign` | Direct | |
| `Sin` | `torch.sin` | Direct | |
| `Sinh` | `torch.sinh` | Direct | |
| `Softmax` | `torch.softmax` | Adapted | Passes Aidge `axis` as `dim`. |
| `Split` | `torch.split` | Adapted | Passes the explicit section sizes and Aidge `axis` as `dim`, then unpacks the returned tensors in port order. |
| `Sqrt` | `torch.sqrt` | Direct | |
| `Squeeze` | `Tensor.squeeze` | Adapted | Reads axes from attributes or a connected tensor. An empty axis list squeezes all singleton dimensions. |
| `Sub` | `torch.sub` | Direct | |
| `Tan` | `torch.tan` | Direct | |
| `Tanh` | `torch.tanh` | Direct | |
| `Transpose` | `Tensor.permute` | Adapted | Passes the full Aidge `output_dims_order` permutation. |
| `Unsqueeze` | `Tensor.unsqueeze` | Composed | Reads the axes, normalizes negative axes against the output rank, sorts them, then inserts dimensions sequentially. |
| `Where` | `torch.where` | Direct | |
