"""Translate Aidge operator attributes and ordered operands into Torch source."""

import numpy as np

DIRECT = {
    "Acos": "torch.acos",
    "Acosh": "torch.acosh",
    "And": "torch.logical_and",
    "Asin": "torch.asin",
    "Asinh": "torch.asinh",
    "Atan": "torch.atan",
    "Atanh": "torch.atanh",
    "Ceil": "torch.ceil",
    "Cos": "torch.cos",
    "Cosh": "torch.cosh",
    "Equal": "torch.eq",
    "Erf": "torch.erf",
    "Floor": "torch.floor",
    "Greater": "torch.gt",
    "GreaterOrEqual": "torch.ge",
    "Less": "torch.lt",
    "LessOrEqual": "torch.le",
    "Not": "torch.logical_not",
    "Pow": "torch.pow",
    "Reciprocal": "torch.reciprocal",
    "Sign": "torch.sign",
    "Sin": "torch.sin",
    "Sinh": "torch.sinh",
    "Tan": "torch.tan",
    "Where": "torch.where",
    "Abs": "torch.abs",
    "Add": "torch.add",
    "Div": "torch.div",
    "Exp": "torch.exp",
    "FC": "F.linear",
    "Identity": None,
    "Ln": "torch.log",
    "MatMul": "torch.matmul",
    "Mul": "torch.mul",
    "Neg": "torch.neg",
    "ReLU": "torch.relu",
    "Sigmoid": "torch.sigmoid",
    "Sqrt": "torch.sqrt",
    "Sub": "torch.sub",
    "Tanh": "torch.tanh",
}

TORCH_DTYPES = {
    "boolean": "bool",
    "float16": "float16",
    "float32": "float32",
    "float64": "float64",
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "uint8": "uint8",
    "uint64": "uint64",
}


def _extreme(kind, args, attrs, outputs):
    # Aidge Max/Min take a variable number of elementwise operands.
    fn = "torch.maximum" if kind == "Max" else "torch.minimum"
    value = args[0]
    for other in args[1:]:
        value = f"{fn}({value}, {other})"
    return value


def _conv(kind, args, attrs, outputs):
    return (
        f"F.conv{kind[-2:].lower()}({', '.join(args)}, stride={attrs['stride_dims']!r}, "
        f"dilation={attrs['dilation_dims']!r})"
    )


def _pool(kind, args, attrs, outputs):
    if len(outputs) == 2 and attrs["storage_order"]:
        raise ValueError("column-major pooling indices are unsupported")
    function = "_max_pool2d" if len(outputs) == 2 else "F.max_pool2d"
    return (
        f"{function}({args[0]}, {attrs['kernel_dims']!r}, "
        f"stride={attrs['stride_dims']!r}, dilation={attrs['dilations']!r}, "
        f"ceil_mode={attrs['ceil_mode']!r})"
    )


def _average_pool(kind, args, attrs, outputs):
    if any(attrs["ignore_pads"]) or list(attrs["dilations"]) != [1, 1]:
        raise ValueError("average pooling requires unit dilation and zero ignore_pads")
    return (
        f"F.avg_pool2d({args[0]}, {attrs['kernel_dims']!r}, "
        f"stride={attrs['stride_dims']!r}, ceil_mode={attrs['ceil_mode']!r})"
    )


def _flatten(kind, args, attrs, outputs):
    x = args[0]
    axis = attrs["axis"]
    split = str(axis) if axis >= 0 else f"{x}.ndim + ({axis})"
    return f"{x}.reshape(math.prod({x}.shape[:{split}]), math.prod({x}.shape[{split}:]))"


def _split(kind, args, attrs, outputs):
    sizes = attrs["split"]
    if args[1] != "None" or not sizes or len(sizes) != len(outputs):
        raise ValueError("Split requires explicit section sizes in its attributes")
    return f"torch.split({args[0]}, {sizes!r}, dim={attrs['axis']!r})"


def _batch_norm(kind, args, attrs, outputs):
    if attrs["training_mode"]:
        raise ValueError("only inference BatchNorm is supported")
    x, scale, shift, mean, variance = args
    return f"F.batch_norm({x}, {mean}, {variance}, {scale}, {shift}, eps={attrs['epsilon']!r})"


def _pad(kind, args, attrs, outputs):
    x, pads, value, axes = args
    mode = {"CONSTANT": "constant", "EDGE": "replicate", "REFLECT": "reflect"}.get(attrs["mode"].name)
    if mode is None:
        raise ValueError("Pad supports constant, edge, and reflect modes")
    if pads == "None":
        pads = repr(attrs["pads"])
    if axes == "None":
        axes = repr(attrs["axes"])
    if value == "None" and mode == "constant":
        scalar = np.asarray(attrs["constant_value"]).item()
        value = f"float({str(scalar)!r})"
    return f"_pad({x}, {pads}, {value}, {axes}, mode={mode!r})"


def _reshape(kind, args, attrs, outputs):
    x, shape = args
    if shape == "None":
        if not attrs["shape"]:
            raise ValueError("Reshape requires a shape")
        shape = repr(attrs["shape"])
    return f"_reshape({x}, {shape}, allow_zero={attrs['allow_zero']!r})"


def _gather(kind, args, attrs, outputs):
    x, indices = args
    if indices == "None":
        if not attrs["indices"]:
            raise ValueError("Gather requires indices")
        indices = f"torch.tensor({attrs['indices']!r}, device={x}.device, dtype=torch.long)"
        indices += f".reshape({attrs['gathered_shape']!r})"
    return f"_gather({x}, {indices}, axis={attrs['axis']!r})"


def _resize(kind, args, attrs, outputs):
    x, roi, scale, size = args
    mode = attrs["interpolation_mode"].name
    coordinate = attrs["coordinate_transformation_mode"].name
    if roi != "None" or attrs["roi"] or (scale == "None") == (size == "None"):
        raise ValueError("Resize requires exactly one scales or sizes tensor and no ROI")
    if attrs["aspect_ratio"].name != "STRETCH" or attrs["padding_mode"].name != "EDGE":
        raise ValueError("Resize requires stretch aspect ratio and edge padding")
    if attrs["antialias"] or attrs["exclude_outside"]:
        raise ValueError("Resize antialias and exclude_outside are unsupported")
    if coordinate not in {"HALF_PIXEL", "ASYMMETRIC", "ALIGN_CORNERS"}:
        raise ValueError(f"unsupported Resize coordinate mode {coordinate}")
    if mode not in {"LINEAR", "FLOOR", "CEIL", "ROUND_PREFER_FLOOR", "ROUND_PREFER_CEIL"}:
        raise ValueError(f"unsupported Resize interpolation {mode}")
    if mode == "LINEAR" and coordinate == "ASYMMETRIC":
        raise ValueError("linear Resize with asymmetric coordinates is unsupported")
    return f"_resize({x}, {scale}, {size}, {attrs['axes']!r}, {mode!r}, {coordinate!r})"


def _clip(kind, args, attrs, outputs):
    x, lower, upper = args
    if lower == "None":
        lower = repr(attrs["min"])
    else:
        lower += ".item()"
    if upper == "None":
        upper = repr(attrs["max"])
    else:
        upper += ".item()"
    return f"torch.clamp({x}, min={lower}, max={upper})"


def _axes_call(kind, args, attrs, outputs):
    x, axes = args
    if axes == "None":
        axes = repr(attrs["axes"])
    return f"_axes_call({x}, {axes}, unsqueeze={kind == 'Unsqueeze'})"


SPECIAL = {
    "BatchNorm2D": _batch_norm,
    "Clip": _clip,
    "Conv1D": _conv,
    "Conv3D": _conv,
    "Gather": _gather,
    "LogSoftmax": lambda k, a, p, o: f"torch.log_softmax({a[0]}, dim={p['axis']!r})",
    "Mod": lambda k, a, p, o: f"torch.{'fmod' if p['fmod'] else 'remainder'}({', '.join(a)})",
    "Pad": _pad,
    "Reshape": _reshape,
    "Resize": _resize,
    "Shape": lambda k, a, p, o: (
        f"torch.tensor({a[0]}.shape[{p['start']}:{p['end'] + 1 or ''}], "
        f"dtype=torch.int64, device={a[0]}.device)"
    ),
    "Squeeze": _axes_call,
    "Unsqueeze": _axes_call,
    "AvgPooling2D": _average_pool,
    "Cast": lambda k, a, p, o: f"{a[0]}.to(dtype=torch.{TORCH_DTYPES[p['target_type'].name]})",
    "Concat": lambda k, a, p, o: f"torch.cat([{', '.join(a)}], dim={p['axis']!r})",
    "Conv2D": _conv,
    "Flatten": _flatten,
    "LeakyReLU": lambda k, a, p, o: f"F.leaky_relu({a[0]}, {p['negative_slope']!r})",
    "Max": _extreme,
    "MaxPooling2D": _pool,
    "Min": _extreme,
    "Softmax": lambda k, a, p, o: f"torch.softmax({a[0]}, dim={p['axis']!r})",
    "Split": _split,
    "Transpose": lambda k, a, p, o: f"{a[0]}.permute({p['output_dims_order']!r})",
}

SUPPORTED_OPERATORS = tuple(sorted({"Producer", *DIRECT, *SPECIAL}))


def expression(kind, args, attrs, outputs):
    if kind in SPECIAL:
        return SPECIAL[kind](kind, args, attrs, outputs)
    function = DIRECT[kind]
    return f"{function}({', '.join(args)})" if function else args[0]
