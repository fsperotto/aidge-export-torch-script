import importlib.util
import subprocess
import sys

import aidge_backend_cpu  # Registers Aidge's CPU kernels.
import aidge_core as ai
import numpy as np
import pytest
import torch

from aidge_export_torch_script import ExportError, export


def load_model(directory):
    spec = importlib.util.spec_from_file_location("generated_model", directory / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model().eval()


def reference(graph, tensors):
    outputs = ai.SequentialScheduler(graph).forward(
        data=[ai.Tensor(tensor.contiguous().numpy().copy()) for tensor in tensors]
    )
    return tuple(torch.from_numpy(np.array(value)) for value in outputs)


def assert_parity(graph, model, tensors):
    with torch.inference_mode():
        actual = model(*tensors)
    torch.testing.assert_close(actual, reference(graph, tensors), rtol=1e-5, atol=1e-6)


def test_branch_ports_names_and_standalone_runner(tmp_path):
    constant = ai.Producer(ai.Tensor(np.array([2.0], dtype=np.float32)), "training")
    add = ai.Add("branch-a")
    sub = ai.Sub("branch_a")
    constant.link_to(add, 0, 1)
    constant.link_to(sub, 0, 0)
    graph = ai.GraphView().push(constant, add, sub)
    graph.set_ordered_inputs([ai.Port(sub, 1), ai.Port(add, 0)])
    graph.set_ordered_outputs([ai.Port(add, 0), ai.Port(sub, 0)])
    graph.compile("cpu", ai.dtype.float32, dims=[[2], [2]])
    inputs = [torch.tensor([1.0, 3.0]), torch.tensor([4.0, 8.0])]
    directory = export(graph, tmp_path / "export", example_inputs=inputs, default_device="cuda")
    assert add.get_operator().backend() == "cpu"
    source = (directory / "model.py").read_text()
    assert "Aidge Add 'branch-a' output[0]" in source
    assert "Aidge Sub 'branch_a' output[0]" in source
    assert "Aidge Sub 'branch_a' input[1]" in source
    assert "Aidge Producer 'training' output[0]" in source
    assert_parity(graph, load_model(directory), inputs)

    # Keep PyTorch's dependencies available without adding the Aidge installation.
    check = """
import importlib.abc
import runpy
import sys

class BlockAidge(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('aidge'):
            raise ImportError('Aidge is unavailable')

sys.meta_path.insert(0, BlockAidge())
sys.path.insert(0, sys.argv[1])
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    output = tmp_path / "result.pt"
    run = [sys.executable, "-c", check, str(directory), str(directory / "main.py")]
    subprocess.run(run + ["--device", "cpu", "--output", str(output)], check=True, cwd=tmp_path)
    torch.testing.assert_close(torch.load(output, weights_only=True), reference(graph, inputs))
    torch.save(list(reversed(inputs)), tmp_path / "other.pt")
    subprocess.run(
        run + ["--device", "cpu", "--inputs", "other.pt", "--output", "result.pt"],
        check=True, cwd=tmp_path,
    )
    torch.testing.assert_close(
        torch.load(output, weights_only=True), reference(graph, list(reversed(inputs)))
    )
    if not torch.cuda.is_available():
        failed = subprocess.run(run, capture_output=True, text=True, cwd=tmp_path)
        assert failed.returncode == 2
        assert "Selected CUDA device cuda is unavailable" in failed.stderr


def test_split_output_ports_and_cast(tmp_path):
    split = ai.Split(2, axis=-1, split=[1, 2], name="partition")
    cast = ai.Cast(ai.dtype.int64, name="integer output")
    split.link_to(cast, 1, 0)
    graph = ai.GraphView().push(split, cast)
    graph.set_ordered_outputs([ai.Port(cast, 0), ai.Port(split, 0)])
    graph.compile("cpu", ai.dtype.float32, dims=[[1, 3]])
    directory = export(graph, tmp_path / "export")
    model = load_model(directory)
    with torch.inference_mode():
        outputs = model(torch.tensor([[1.0, 2.0, 3.0]]))
    torch.testing.assert_close(outputs, (torch.tensor([[2, 3]]), torch.tensor([[1.0]])))
    assert "Aidge Split 'partition' output[1] -> partition_out_1" in (
        directory / "model.py"
    ).read_text()


def test_validation_and_existing_files(tmp_path):
    directory = tmp_path / "export"
    directory.mkdir()
    notes = directory / "notes.txt"
    notes.write_text("keep")
    unsupported = ai.GraphView().push(ai.Round("unsupported round"))
    with pytest.raises(ExportError, match="Round 'unsupported round'.*unsupported"):
        export(unsupported, directory)
    assert list(directory.iterdir()) == [notes]

    graph = ai.GraphView().push(ai.ReLU("class\nname"))
    export(graph, directory)
    model = directory / "model.py"
    previous = model.read_text()
    assert repr("class\nname") in previous
    with pytest.raises(ExportError, match="already contains"):
        export(graph, directory)
    assert model.read_text() == previous
    assert notes.read_text() == "keep"


@pytest.mark.parametrize(
    ("node", "inputs"),
    [
        (ai.Abs(), [[-1.0, 2.0]]),
        (ai.Div(), [[0.5, 1.0], [2.0, 4.0]]),
        (ai.Exp(), [[0.5, 1.0]]),
        (ai.Identity(), [[0.5, 1.0]]),
        (ai.LeakyReLU(0.2), [[-1.0, 2.0]]),
        (ai.Ln(), [[0.5, 1.0]]),
        (ai.MatMul(), [[[1.0, 2.0]], [[2.0], [3.0]]]),
        (ai.Max(2), [[0.5, 1.0], [2.0, 0.3]]),
        (ai.Min(2), [[0.5, 1.0], [2.0, 0.3]]),
        (ai.Mul(), [[0.5, 1.0], [2.0, 0.3]]),
        (ai.Neg(), [[0.5, 1.0]]),
        (ai.Sigmoid(), [[0.5, 1.0]]),
        (ai.Softmax(-1), [[0.5, 1.0]]),
        (ai.Sqrt(), [[0.5, 1.0]]),
        (ai.Tanh(), [[0.5, 1.0]]),
        (ai.Concat(2, 1), [[[0.5, 1.0]], [[2.0]]]),
        (ai.Transpose([1, 0]), [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]),
        (ai.AvgPooling2D([2, 2]), [[[[[1.0, 2.0], [3.0, 4.0]]]]]),
    ],
)
def test_operator_parity(tmp_path, node, inputs):
    graph = ai.GraphView().push(node)
    tensors = [torch.tensor(value, dtype=torch.float32) for value in inputs]
    graph.compile("cpu", ai.dtype.float32, dims=[list(tensor.shape) for tensor in tensors])
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), tensors)
