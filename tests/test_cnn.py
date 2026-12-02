import numpy as np
import aidge_core as ai
import aidge_onnx as aix

# import aidge_export_torch_script
# from aidge_export_torch_script import ExportLibTorchScript
from aidge_export_torch_script import export
from argparse import ArgumentParser
import importlib.util
import sys
from pathlib import Path
import torch

#####################################

# define corresponding datatypes
np_dtype = np.float32
ai_dtype = ai.dtype.float32
torch_dtype = torch.float32
str_dtype = "float32"

#####################################

# FUNCTION TO DEFINE: MLP


class AidgeSinkNode(ai.Node):
    def __new__(cls, name: str = ""):
        return ai.GenericOperator("Sink", nb_data=1, nb_param=0, nb_out=0, name=name)


conv1 = ai.Conv2D(1, 1, [2, 2], name="conv1")
pool1 = ai.MaxPooling2D([2, 2], name="pool1")
sink = AidgeSinkNode(name="sink")
flat = ai.Flatten(name="flat")
# fc1 = ai.FC(4, 10, name="fc1")
fc1 = ai.FC(9, 10, name="fc1")
relu = ai.ReLU("relu")
fc2 = ai.FC(10, 2, name="fc2")

pool1.link_to(
    sink, 1, 0
)  # maxpool has 2 outputs, max and idx, should disconsider the second

# g =  conv1 >> pool1 >> flat >> fc1 >> relu >> fc2

g = conv1 >> flat >> fc1 >> relu >> fc2

#####################################
# ensure that nodes have names

for i, node in enumerate(g.get_ordered_nodes()):
    if not node.name():
        node.set_name("node" + str(i))

#####################################

# print graph
print()
print(g)
g.print()

#####################################

print("\ninputs:")
inputs_ai = g.get_ordered_inputs()
for item in inputs_ai:
    print(item)

print("\noutputs:")
outputs_ai = g.get_ordered_outputs()
for item in outputs_ai:
    print(item)

print("\n")
aix.native_coverage_report(g)

#####################################

default_inputs_np = [np.zeros((1, 1, 4, 4), dtype=np_dtype)]
default_inputs_lists = [v.tolist() for v in default_inputs_np]

# parse arguments
parser = ArgumentParser()
parser.add_argument("v", type=float, nargs="*", default=default_inputs_lists)
args = parser.parse_args()
input_values = args.v

inputs_np = [np.array(v, dtype=np_dtype) for v in input_values]
input_dims = [list(v.shape) for v in inputs_np]

print(input_dims)

#####################################

backend = "cpu"
device = 0  # 'cpu'

g.compile(backend=backend, datatype=ai_dtype, device=device, dims=input_dims)
# g.set_backend(backend)
# g.set_datatype(ai_dtype)
# g.forward_dtype(ai_dtype)
# g.forward_dims(input_dims, allow_data_dependency=False)

# create scheduler
scheduler = ai.SequentialScheduler(g)

#####################################

inputs_ai = [ai.Tensor(v) for v in inputs_np]

print("\ninference")
result_ai = scheduler.forward(data=inputs_ai)

print("* aidge backend cpu inference result:")
print(result_ai)
# for node, out_idx in outputs_ai:
#    print(node.get_operator().get_output(out_idx))

#####################################

backend = "export_torch_script"
g.set_backend(backend)

export_folder_path = "export_output_" + Path(__file__).stem
forward_script_filename = "forward.py"

export(
    graph=g,
    export_folder_path=export_folder_path,
    forward_script_filename=forward_script_filename,
    default_input_values=[v.tolist() for v in inputs_np],
    input_dtype=str_dtype,
)

print()
print("DONE!")
print()
print("python script exported to", export_folder_path)
print(
    " - you can run it calling: python",
    export_folder_path + "/" + forward_script_filename,
)
print()

#####################################

module_path = Path(export_folder_path + "/" + forward_script_filename)
module_name = module_path.stem
module_spec = importlib.util.spec_from_file_location(module_name, module_path)
module = importlib.util.module_from_spec(module_spec)
sys.modules[module_name] = module
module_spec.loader.exec_module(module)

inputs_torch = [torch.tensor(v, dtype=torch_dtype) for v in inputs_np]

result_module = module.forward(*inputs_torch)
print("* exported torch script inference result:")
print(result_module)
