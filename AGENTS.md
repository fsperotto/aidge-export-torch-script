# Aidge Export Torch Script

## Purpose

Generate readable Python source from an Aidge `GraphView`. The output is an ordinary PyTorch model that applications can import and a command-line runner for standalone inference. The generated artifact runs with Python and PyTorch alone. Aidge is needed on the export side.

Keep `README.md` and the operator registry in sync as export coverage grows.

## Export pipeline

- Keep a graph-first public API. Aim for `aidge_export_torch_script.export(graph, output_dir, *, example_inputs=None, default_device=None)`. Keep ONNX loading and application-specific preprocessing in the caller or example. Check existing callers before changing the prototype API and document any migration.
- Use the C++ exporter's division of responsibilities: graph preparation, operator mapping, source generation, and application composition. Walk the supported feed-forward graph in deterministic topological order, use PyTorch's runtime allocation and shape propagation, and keep the first implementation independent of hardware deployment, static memory planning, and the C++ project generator. Consider `ExportConfig` and `ExportArtifact` integration when there is a concrete common CLI or deployment use case.
- Preserve graph input and output order, ordered operands, and node output ports, including branching, shared values, and multi-output operators. Generate stable, collision-free Python identifiers and keep their relationship to the Aidge node names visible. Avoid timestamps and absolute build paths in generated source.
- In generated `model.py`, annotate each emitted node with its original Aidge name, operator type, and output port. Also annotate the original graph ports behind the arguments and return values. Keep the original name visible even when the Python identifier must change.
- Resolve graph metadata and operator support before writing the artifact. Use read-only inspection where possible. If export dispatch requires a backend change or graph rewrite, work on a copy. Preserve the caller's graph, including its backend settings and tensor state.
- Keep a small, explicit operator registry. Use a table for direct equivalents and dedicated emitters for operators that need attribute, input, or output translation. Match Aidge semantics for axis conventions, padding, layouts, broadcasting, explicit casts, and result dtypes. A matching operator name alone is insufficient to establish equivalence.
- Fail at export time for unsupported operators, attributes, dtypes, graph structures, or unresolved connections. Include the node name, operator type, and reason in the error. Validate and render before publishing so failure cannot leave a partial export that looks runnable. Preserve unrelated files in the destination.

## Generated files

- `model.py` defines `Model(torch.nn.Module)` with a readable, straight-line `forward()` that calls ordinary Torch operations. Keep device selection, argument parsing, file I/O, and example input construction outside `forward()`. Emit tensor operations for supported runtime shape calculations and preserve the original input/output contract.
- `weights.pt` is optional and stores the tensors needed by the generated model. Load them once on model construction or through an explicit loader using `torch.load(..., map_location="cpu", weights_only=True)`. Register frozen weights and constants as buffers so moving the model also moves them. Preserve their original dtypes. Avoid constructing constant tensors from Python literals on each inference call.
- `main.py` loads the model and inputs, resolves the device, prepares tensors, and calls the model in evaluation mode under `torch.inference_mode()`. Resolve bundled files relative to the generated scripts. Use bundled example inputs when supplied and accept user-provided inputs with a documented CLI. Provide a clear input requirement when there is no example. Apply the same input order and dtype rules to both paths.

## Runtime configuration and performance

- Keep device selection in the runner. Use this precedence: CLI `--device` > explicit export default > a single recognized Aidge backend (`cpu` or `cuda`) > `cpu`. Resolve the inferred export default from the original graph before any exporter-specific binding. Unset, mixed, and unrecognized backends fall back to CPU when no explicit default was given.
- Support explicit device choices such as `cpu`, `cuda`, and `cuda:1`. Report an unavailable selected CUDA device clearly. Move the model, its registered buffers, and all input tensors to the selected device before inference.
- Treat example shapes and dtypes as defaults or examples within the model's documented contract. Support shape variation where the graph and its operators allow it. For example, support a variable batch size when the remaining dimensions meet a fully connected layer's requirements. Preserve explicit casts and avoid silently changing input or model precision.
- Use eager PyTorch by default. Keep CLI parsing, file loading, dtype or device preparation, and output formatting outside the measured forward pass. Fixed Python literals alone are insufficient to establish a performance improvement.
- If compilation is useful for repeated inference, make `torch.compile` an opt-in runner mode using the same generated model. Compare first-inference latency, including compilation when enabled, and warmed-up latency separately on the same hardware, input shape, dtype, and layout. Synchronize CUDA for timings as needed. Check for recompilation when input shapes vary and measure the benefit before adding specialization options.

## Validation

- Begin with a small branched graph with two inputs and two outputs to catch wiring and ordering errors. Reuse the prototype MLP and ACAS examples for dense layers and constants, and use LeNet for convolution, pooling, and flatten.
- Compare every output with Aidge CPU on the same inputs. Check shapes, dtypes, and values with appropriate tolerances. Exercise at least two batch sizes for a model that supports a varying batch dimension. Treat CPU and CUDA numerical parity as tolerance-based where appropriate.
- Test both entry points: import and call `Model` directly, and run `python main.py` in a fresh process with PyTorch available and Aidge absent. Check default device resolution and the CLI override on CPU, and exercise CUDA when available. Check that unsupported graphs fail before producing a runnable artifact and that export leaves the source graph usable.
- Keep generated Python easy to read and test. Reuse the prototype code where it matches these requirements. Keep graph traversal and naming independent of Torch where practical so a future NumPy exporter can reuse the approach. Add shared infrastructure only when both exporters have a concrete need for it.

## References

- [Current Aidge export architecture](https://eclipse.dev/aidge/source/UserGuide/aidge_export_structure.html)
- [LeNet example using the current core export API](https://gitlab.eclipse.org/eclipse/aidge/aidge/-/blob/main/examples/exports/lenet/lenet.py)
- [ACETONE exporter](https://gitlab.eclipse.org/eclipse/aidge/aidge_export_acetone)
- [SONNX MNIST tutorial and numerical comparison](https://gitlab.eclipse.org/eclipse/aidge/aidge/-/blob/main/examples/tutorials/Export_sonnx_tutorial/mnist_tutorial/mnist_tutorial.ipynb)
