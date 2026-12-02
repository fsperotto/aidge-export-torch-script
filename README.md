# Aidge Export Torch Script

Export an Aidge `GraphView` as a readable, standalone PyTorch model. The export directory contains `model.py` and `main.py`, plus `weights.pt` for weights and constants and `example_inputs.pt` if examples were supplied. Generated programs require Python and PyTorch. Install Aidge in the environment that performs the export.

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

Outputs always use a tuple in graph output order. Frozen weights and constants are PyTorch buffers and move with `Model.to(device)`. Supply tensors with the layout and dtype expected by the graph. Supported models can vary dimensions such as batch size at runtime when the operators and weights allow it.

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
| `Producer` | Materialized weights and constants |

Resize currently rejects cubic interpolation, ROI, antialiasing and `exclude_outside`.

`SUPPORTED_OPERATORS` exposes the operator names programmatically. The exporter raises `ExportError` with node context for unsupported operators or configurations it detects. The supported graph is feed-forward. Prepare ONNX imports and graph transformations in Aidge before export.

## Migration from the prototype

Replace calls using `export_folder_path` with the positional or keyword `output_dir`. Replace `default_input_values` and `input_dtype` with typed tensors passed through `example_inputs`. Import `Model` from `model.py` in place of importing the prototype's generated `forward.py` function.
