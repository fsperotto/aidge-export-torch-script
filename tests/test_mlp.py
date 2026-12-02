import aidge_core as ai
import numpy as np
import torch

from aidge_export_torch_script import export
from test_basic import assert_parity, load_model


def initialize_parameters(graph):
    rng = np.random.default_rng(42)
    for node in graph.get_ordered_nodes():
        if node.type() == "Producer":
            tensor = node.get_operator().get_output(0)
            tensor.copy_from(ai.Tensor(rng.normal(size=tensor.dims).astype(np.float32)))


def test_dense_network_at_two_batch_sizes(tmp_path):
    def graph_for_batch(batch):
        graph = ai.FC(3, 10, name="hidden") >> ai.ReLU("activation") >> ai.FC(10, 2, name="scores")
        graph.compile("cpu", ai.dtype.float32, dims=[[batch, 3]])
        initialize_parameters(graph)
        return graph

    model = load_model(export(graph_for_batch(1), tmp_path / "export"))
    for batch in (1, 4):
        inputs = [torch.arange(batch * 3, dtype=torch.float32).reshape(batch, 3) / 10]
        assert_parity(graph_for_batch(batch), model, inputs)
