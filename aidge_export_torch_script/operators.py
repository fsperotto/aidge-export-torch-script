"""Translate Aidge operator attributes and ordered operands into Torch source."""

DIRECT = {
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
        f"F.conv2d({', '.join(args)}, stride={attrs['stride_dims']!r}, "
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


SPECIAL = {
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
