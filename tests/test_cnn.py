import aidge_core as ai
import torch

from aidge_export_torch_script import export
from test_basic import assert_parity, load_model
from test_mlp import initialize_parameters


def test_lenet_style_cnn(tmp_path):
    graph = (
        ai.Conv2D(1, 3, [3, 3], name="conv")
        >> ai.ReLU("relu")
        >> ai.MaxPooling2D([2, 2], stride_dims=[2, 2], name="pool")
        >> ai.Flatten(name="flatten")
        >> ai.FC(27, 2, name="scores")
    )
    graph.compile("cpu", ai.dtype.float32, dims=[[2, 1, 8, 8]])
    initialize_parameters(graph)
    model = load_model(export(graph, tmp_path / "export"))
    inputs = [torch.arange(128, dtype=torch.float32).reshape(2, 1, 8, 8) / 128]
    assert_parity(graph, model, inputs)


def test_max_pool_indices_include_batch_and_channel(tmp_path):
    graph = ai.GraphView().push(ai.MaxPooling2D([2, 2], stride_dims=[2, 2]))
    inputs = [torch.arange(64, dtype=torch.float32).reshape(2, 2, 4, 4)]
    graph.compile("cpu", ai.dtype.float32, dims=[[2, 2, 4, 4]])
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), inputs)
