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

# FUNCTION TO DEFINE:
# given inputs x, y, constant c, return output z for:
#
# z = ReLU(max(((x + c) * c), ((y - c) / c))
#
# p = (x + c)     #elementwise sum
# q = (y - c)     #elementwise subtraction
# m = (p * c)     #elementwise multiplication
# n = (q / c)     #elementwise division
# w = max(m, n)   #elementwise max
# z = ReLU(w)     #elementwise linear rectifier

# CREATE NODES:
# - Producer node
c_np = np.array([3.0], dtype=np_dtype)
c_ai = ai.Tensor(c_np)
c = ai.Producer(c_ai, "c")
# - Add node
p = ai.Add("p")
# - Sub node
q = ai.Sub("q")
# - Mul node
m = ai.Mul("m")
# - Div node
n = ai.Sub("n")
# - Max node
w = ai.Max(2, "w")
# - ReLU node
z = ai.ReLU("z")

# CONNECT NODES:
# - connect producer to the input nodes
c.link_to(p, 0, 1)  # out_idx=0 and in_idx=1
c.link_to(q, 0, 1)  # out_idx=0 and in_idx=1
# - connect intermediate operations
p.link_to(m)  # out_idx=0 and in_idx=0
c.link_to(m)  # out_idx=0 and in_idx=1
q.link_to(n)  # out_idx=0 and in_idx=0
c.link_to(n)  # out_idx=0 and in_idx=1
m.link_to(w)  # out_idx=0 and in_idx=0
n.link_to(w)  # out_idx=0 and in_idx=1
# - connect add result to the relu input: w.output[0] -> z.input[0]
w.link_to(z)  # out_idx=0 and in_idx=0 by default

# CREATE GRAPH:
g = ai.GraphView().push(c, p, q, m, n, w, z)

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

# parse arguments
parser = ArgumentParser()
parser.add_argument("v", type=float, nargs="*", default=[1.0, 2.0])
args = parser.parse_args()
vx, vy = args.v

x_np = np.array([vx], dtype=np_dtype)
y_np = np.array([vy], dtype=np_dtype)

inputs_np = [x_np, y_np]
input_dims = [list(x_np.shape), list(y_np.shape)]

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
