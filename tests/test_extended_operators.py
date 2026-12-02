import aidge_core as ai
import numpy as np
import pytest
import torch

from aidge_export_torch_script import ExportError, export
from test_basic import assert_parity, load_model


@pytest.mark.parametrize(
    ("node", "inputs"),
    [
        (ai.Acos(), [[-0.7, 0.2]]),
        (ai.Acosh(), [[1.0, 2.0]]),
        (ai.Asin(), [[-0.7, 0.2]]),
        (ai.Asinh(), [[-0.7, 0.2]]),
        (ai.Atan(), [[-0.7, 0.2]]),
        (ai.Atanh(), [[-0.7, 0.2]]),
        (ai.Ceil(), [[-0.7, 0.2]]),
        (ai.Clip(min=-0.5, max=0.1), [[-0.7, 0.2]]),
        (ai.Cos(), [[-0.7, 0.2]]),
        (ai.Cosh(), [[-0.7, 0.2]]),
        (ai.Equal(), [[-0.7, 0.2], [-0.7, 0.5]]),
        (ai.Erf(), [[-0.7, 0.2]]),
        (ai.Floor(), [[-0.7, 0.2]]),
        (ai.Greater(), [[-0.7, 0.2], [-0.7, 0.5]]),
        (ai.GreaterOrEqual(), [[-0.7, 0.2], [-0.7, 0.5]]),
        (ai.Less(), [[-0.7, 0.2], [-0.7, 0.5]]),
        (ai.LessOrEqual(), [[-0.7, 0.2], [-0.7, 0.5]]),
        (ai.LogSoftmax(-1), [[-0.7, 0.2]]),
        (ai.Mod(fmod=True), [[-3.0, 3.0], [2.0, -2.0]]),
        (ai.Pow(), [[0.7, 0.2], [1.5, 2.0]]),
        (ai.Reciprocal(), [[-0.7, 0.2]]),
        (ai.Sign(), [[-0.7, 0.0, 0.2]]),
        (ai.Sin(), [[-0.7, 0.2]]),
        (ai.Sinh(), [[-0.7, 0.2]]),
        (ai.Tan(), [[-0.7, 0.2]]),
        (ai.Pad([1, 2, 0, 1], axes=[0, 1], constant_value=-3.0), [[[1.0, 2.0]]]),
        (ai.Reshape([0, -1]), [[[[1.0, 2.0]], [[3.0, 4.0]]]]),
        (ai.Gather(1, [2, 0], [2]), [[[1.0, 2.0, 3.0]]]),
        (ai.Squeeze([0, -1]), [[[[1.0], [2.0]]]]),
        (ai.Unsqueeze([0, -1]), [[1.0, 2.0]]),
    ],
)
def test_operator_parity(tmp_path, node, inputs):
    graph = ai.GraphView().push(node)
    tensors = [torch.tensor(value, dtype=torch.float32) for value in inputs]
    graph.compile("cpu", ai.dtype.float32, dims=[list(tensor.shape) for tensor in tensors])
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), tensors)


def test_batch_norm_inference(tmp_path):
    node = ai.BatchNorm2D(2, epsilon=0.01)
    graph = ai.GraphView().push(node)
    x = torch.arange(24, dtype=torch.float32).reshape(2, 2, 2, 3)
    graph.compile("cpu", ai.dtype.float32, dims=[list(x.shape)])
    for port, values in zip(node.inputs()[1:], ([2., 3.], [1., -1.], [3., 6.], [0.5, 2.])):
        target = port.node.get_operator().get_output(0)
        target.copy_from(ai.Tensor(np.array(values, dtype=np.float32)))
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), [x])


@pytest.mark.parametrize("mode,coordinate", [
    ("linear", "half_pixel"), ("linear", "align_corners"),
    ("floor", "asymmetric"), ("round_prefer_floor", "half_pixel"),
    ("round_prefer_ceil", "half_pixel"), ("ceil", "half_pixel"),
])
@pytest.mark.parametrize("use_sizes", [False, True])
def test_resize(tmp_path, mode, coordinate, use_sizes):
    dimensions = {"size": [1, 2, 5, 7]} if use_sizes else {"scale": [1.0, 1.0, 1.75, 2.0]}
    node = ai.Resize(
        **dimensions, interpolation_mode=mode, coord_transfo_mode=coordinate,
    )
    graph = ai.GraphView().push(node)
    x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    graph.compile("cpu", ai.dtype.float32, dims=[list(x.shape)])
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), [x])


def test_reject_unsupported_resize(tmp_path):
    graph = ai.GraphView().push(ai.Resize(
        scale=[1., 1., 2., 2.], interpolation_mode="cubic", name="cubic resize",
    ))
    with pytest.raises(ExportError, match="cubic resize.*CUBIC"):
        export(graph, tmp_path / "export")
    assert not (tmp_path / "export").exists()


@pytest.mark.parametrize("node,inputs,dtype", [
    (ai.And(), [[True, False], [False, True]], ai.dtype.boolean),
    (ai.Not(), [[True, False]], ai.dtype.boolean),
    (ai.Where(), [[True, False], [1.0, 2.0], [3.0, 4.0]], ai.dtype.float32),
    (ai.Mod(), [[-3, 3], [2, -2]], ai.dtype.int64),
])
def test_logical_and_integer_ops(tmp_path, node, inputs, dtype):
    graph = ai.GraphView().push(node)
    tensors = [torch.tensor(value) for value in inputs]
    graph.compile("cpu", dtype, dims=[list(tensor.shape) for tensor in tensors])
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), tensors)


@pytest.mark.parametrize("rank", [1, 3])
def test_convolution(tmp_path, rank):
    from test_mlp import initialize_parameters

    conv = {1: ai.Conv1D, 3: ai.Conv3D}[rank]
    graph = ai.GraphView().push(conv(2, 3, [2] * rank, no_bias=True))
    x = torch.linspace(-1, 1, 4 ** rank * 2).reshape(1, 2, *([4] * rank))
    graph.compile("cpu", ai.dtype.float32, dims=[list(x.shape)])
    initialize_parameters(graph)
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), [x])


@pytest.mark.parametrize("mode", ["edge", "reflect"])
def test_pad_modes(tmp_path, mode):
    graph = ai.GraphView().push(ai.Pad([1, 0, 0, 1], axes=[0, 1], mode=mode))
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    graph.compile("cpu", ai.dtype.float32, dims=[list(x.shape)])
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), [x])


def test_shape_follows_runtime_input_dimensions(tmp_path):
    graph = ai.GraphView().push(ai.Shape(start=-2, end=-1))
    model = load_model(export(graph, tmp_path / "export"))
    for height in (2, 5):
        x = torch.zeros(1, height, 3)
        (shape,) = model(x)
        torch.testing.assert_close(shape, torch.tensor([height, 3]))
