import os
import numpy as np
from pathlib import Path
import inspect
import aidge_core
from aidge_core.export_utils import ExportNode, code_generation, generate_file
from aidge_export_torch_script.utils import ROOT
from aidge_export_torch_script import ExportLibTorchScript, ExportNodeTorch

# import torch
# import torch.nn.functional as F

##############################################

AIDGE_TO_TORCH = {
    # ----- unary math -----
    "Abs": "torch.abs",
    "Asin": "torch.asin",
    "Atan": "torch.atan",
    "Ceil": "torch.ceil",
    "Cos": "torch.cos",
    "Cosh": "torch.cosh",
    "Erf": "torch.erf",
    "Exp": "torch.exp",
    "Floor": "torch.floor",
    "Ln": "torch.log",
    "Neg": "torch.neg",
    "Reciprocal": "torch.reciprocal",
    "Round": "torch.round",
    "Sigmoid": "torch.sigmoid",
    "Sin": "torch.sin",
    "Sinh": "torch.sinh",
    "Sqrt": "torch.sqrt",
    "Tan": "torch.tan",
    "Tanh": "torch.tanh",
    # ----- binary arithmetic -----
    "Add": "torch.add",
    "Sub": "torch.sub",
    "Mul": "torch.mul",
    "Div": "torch.div",
    "Pow": "torch.pow",
    "Mod": "torch.remainder",
    "Max": "torch.max",
    "Min": "torch.min",
    "Mean": "torch.mean",
    "Avg": "torch.average",
    "FC": "torch.nn.functional.linear",
    # ----- logical / comparison -----
    "And": "torch.logical_and",
    "Not": "torch.logical_not",
    "Equal": "torch.eq",
    "Greater": "torch.gt",
    "Less": "torch.lt",
    "Where": "torch.where",
    # ----- reductions -----
    "ReduceSum": "torch.sum",
    "ReduceMean": "torch.mean",
    "ReduceMax": "torch.amax",
    "ReduceMin": "torch.amin",
    "Sum": "torch.sum",
    # ----- tensor shape ops -----
    "Reshape": "torch.reshape",
    "Flatten": "torch.flatten",
    "Squeeze": "torch.squeeze",
    "Unsqueeze": "torch.unsqueeze",
    "Transpose": "torch.transpose",
    "Concat": "torch.cat",
    "Stack": "torch.stack",
    "Split": "torch.split",
    "Tile": "torch.tile",
    "Expand": "torch.expand",
    # ----- indexing -----
    "Gather": "torch.gather",
    "Scatter": "torch.scatter",
    "Select": "torch.select",
    "NonZero": "torch.nonzero",
    # ----- linear algebra -----
    "MatMul": "torch.matmul",
    "TopK": "torch.topk",
    "Range": "torch.arange",
    # ----- activations -----
    # "ReLU": ("torch.nn.functional.relu", {"inplace": False}),
    "ReLU": "torch.nn.functional.relu",
    "LeakyReLU": "torch.nn.functional.leaky_relu",
    "Softmax": "torch.nn.functional.softmax",
    "HardSigmoid": "torch.nn.functional.hardsigmoid",
    # ----- pooling -----
    "AvgPooling1D": "torch.nn.functional.avg_pool1d",
    "AvgPooling2D": "torch.nn.functional.avg_pool2d",
    "AvgPooling3D": "torch.nn.functional.avg_pool3d",
    "MaxPooling1D": "torch.nn.functional.max_pool1d",
    "MaxPooling2D": "torch.nn.functional.max_pool2d",
    "MaxPooling3D": "torch.nn.functional.max_pool3d",
    # ----- convolution -----
    "Conv1D": "torch.nn.functional.conv1d",
    "Conv2D": "torch.nn.functional.conv2d",
    "Conv3D": "torch.nn.functional.conv3d",
    "ConvTranspose1D": "torch.nn.functional.conv_transpose1d",
    "ConvTranspose2D": "torch.nn.functional.conv_transpose2d",
    "ConvTranspose3D": "torch.nn.functional.conv_transpose3d",
    # ----- normalization -----
    "BatchNorm2D": "torch.nn.functional.batch_norm",
    "InstanceNorm": "torch.nn.functional.instance_norm",
    "LayerNorm": "torch.nn.functional.layer_norm",
    # ----- dropout -----
    "Dropout": "torch.nn.functional.dropout",
    # ----- misc -----
    "Pad": "torch.nn.functional.pad",
    "GridSample": "torch.nn.functional.grid_sample",
    "OneHot": "torch.nn.functional.one_hot",
    "RandomNormalLike": "torch.randn_like",
}


######################################
# FUNCTIONS FOR AUTO-REGISTER
######################################

"""
def resolve_torch_op(name):

    # explicit
    if name in UNARY_OPS:
        return UNARY_OPS[name]
    if name in BINARY_OPS:
        return BINARY_OPS[name]
    if name in REDUCE_OPS:
        return REDUCE_OPS[name]
    if name in SHAPE_OPS:
        return SHAPE_OPS[name]

    lname = name.lower()

    # torch.add etc.
    if hasattr(torch, lname):
        return (f"torch.{lname}", {})

    # torch.nn.functional
    if hasattr(F, lname):
        return (f"torch.nn.functional.{lname}", {})

    return None
"""


class GenericTorchExport(ExportNodeTorch):
    def __init__(self, node, aidge_op, torch_op, optional=None, mem_info=None):
        super().__init__(node, mem_info=None)
        self.attributes["aidge_operator"] = aidge_op
        self.attributes["torch_operator"] = torch_op
        if optional:
            self.attributes["torch_optional_arguments"] = optional


def make_exporter(aidge_op, torch_op, optional_params):

    class _Exporter(GenericTorchExport):
        def __init__(self, node, mem_info=None):
            super().__init__(node, aidge_op, torch_op, optional_params, mem_info)

    return _Exporter


"""    
def get_aidge_operator_classes(cls=aidge_core.Operator):
    result = []
    for sub in cls.__subclasses__():
        if not inspect.isabstract(sub):
            result.append(sub)
        result.extend(get_aidge_operator_classes(sub))
    return result


def get_aidge_operator_names():
    return [c.__name__ for c in get_aidge_operator_classes()]
"""


def auto_register_torch_exporters(verbose=True):

    ops = AIDGE_TO_TORCH

    registered = []
    missing = []
    fail = []

    for aidge_op, torch_op in ops.items():

        torch_op = ops[aidge_op]

        if torch_op is None:
            missing.append(aidge_op)
            continue

        optional_params = {}
        cls = make_exporter(aidge_op, torch_op, optional_params)

        try:
            ExportLibTorchScript.register(
                aidge_op,
                aidge_core.ImplSpec(aidge_core.IOSpec(aidge_core.dtype.any)),
            )(cls)
            registered.append(aidge_op)
        except:
            fail.append(aidge_op)

    if verbose:
        print(f"[TorchExport] registered {len(registered)} ops")
        print(f"[TorchExport] missing {len(missing)} ops")
        print(f"[TorchExport] fail {len(fail)} ops")
        if missing:
            print("Missing:", missing)
        if fail:
            print("Fail:", fail)

    return registered, missing, fail


###############################################################


def export_params(name: str, array: np.ndarray, filepath: str):

    # Get directory name of the file
    dirname = os.path.dirname(filepath)

    # If directory doesn't exist, create it
    if not os.path.exists(dirname):
        os.makedirs(dirname)

    generate_file(
        filepath,
        str(ROOT / "templates" / "data" / "parameters.jinja"),
        name=name,
        data_t=numpy_dtype2ctype(array.dtype),
        values=array.tolist(),
    )


##############################################
############## Operators helper ##############
##############################################


auto_register_torch_exporters()


##############################################


@ExportLibTorchScript.register(
    "Producer", aidge_core.ImplSpec(aidge_core.IOSpec(aidge_core.dtype.any))
)
class ProducerTorch(ExportNodeTorch):
    def __init__(self, node, mem_info=None):
        super().__init__(node, mem_info=None)
        self.attributes["data"] = np.array(self.operator.get_output(0)).tolist()
        if self.operator.get_output(0).dtype is not None:
            self.attributes["dtype"] = self.operator.get_output(0).dtype.name
        self.forward_template = str(ROOT / "templates" / "data" / "producer.jinja")


"""
@ExportLibTorchScript.register("ReLU", aidge_core.ImplSpec(aidge_core.IOSpec(aidge_core.dtype.any)))
class ReLUTorch(ExportNodeTorch):
    def __init__(self, node, mem_info=None):
        super().__init__(node, mem_info=None)
        self.attributes["operator"] = "torch.nn.functional.relu"
        self.attributes["optional"] = {'inplace':False}

@ExportLibTorchScript.register("Add", aidge_core.ImplSpec(aidge_core.IOSpec(aidge_core.dtype.any)))
class AddTorch(ExportNodeTorch):
    def __init__(self, node, mem_info=None):
        super().__init__(node, mem_info=None)
        self.attributes["operator"] = "torch.add"
        self.attributes["optional"] = {"alpha":1.0}

@ExportLibTorchScript.register("Sub", aidge_core.ImplSpec(aidge_core.IOSpec(aidge_core.dtype.any)))
class SubTorch(ExportNodeTorch):
    def __init__(self, node, mem_info=None):
        super().__init__(node, mem_info=None)
        self.attributes["operator"] = "torch.sub"
        self.attributes["optional"] = {"alpha":1.0}

@ExportLibTorchScript.register("Mul", aidge_core.ImplSpec(aidge_core.IOSpec(aidge_core.dtype.any)))
class MulTorch(ExportNodeTorch):
    def __init__(self, node, mem_info=None):
        super().__init__(node, mem_info=None)
        self.attributes["operator"] = "torch.mul"

@ExportLibTorchScript.register("Div", aidge_core.ImplSpec(aidge_core.IOSpec(aidge_core.dtype.any)))
class DivTorch(ExportNodeTorch):
    def __init__(self, node, mem_info=None):
        super().__init__(node, mem_info=None)
        self.attributes["operator"] = "torch.div"
        self.attributes["optional"] = {"rounding_mode":None}

@ExportLibTorchScript.register("Max", aidge_core.ImplSpec(aidge_core.IOSpec(aidge_core.dtype.any)))
class MaxTorch(ExportNodeTorch):
    def __init__(self, node, mem_info=None):
        super().__init__(node, mem_info=None)
        self.attributes["operator"] = "torch.max"

"""
