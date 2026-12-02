import aidge_core as ai
import torch

from aidge_export_torch_script import export
from test_basic import assert_parity, load_model
from test_mlp import initialize_parameters


def test_acas_xu_architecture(tmp_path):
    # Synthetic weights keep the test reproducible without the external ACAS ONNX file.
    graph = ai.FC(5, 50, name="hidden_1") >> ai.ReLU("relu_1")
    for layer in range(2, 7):
        graph = graph >> ai.FC(50, 50, name=f"hidden_{layer}") >> ai.ReLU(f"relu_{layer}")
    graph = graph >> ai.FC(50, 5, name="advisory_scores")
    graph.compile("cpu", ai.dtype.float32, dims=[[1, 5]])
    initialize_parameters(graph)
    inputs = [torch.linspace(-1, 1, 5).reshape(1, 5)]
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), inputs)
