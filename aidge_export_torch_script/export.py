import aidge_core as ai
from aidge_core.export_utils import generate_file, code_generation
from aidge_export_torch_script import ROOT, ExportLibTorchScript
from pathlib import Path
import os
import datetime


def export(
    graph: ai.GraphView,
    export_folder_path: str,
    # scheduler: Union[List[ai.Node], ai.Scheduler],
    # static_scheduling:list[ai.Node]=None,
    # mem_wrapping=False,
    # export_lib: ExportLib=None,
    forward_script_filename="forward.py",
    input_names=None,
    input_dims=None,
    output_names=None,
    output_dims=None,
    input_dtype=None,
    default_input_values=[],
):

    export_folder = Path().absolute() / export_folder_path
    os.makedirs(str(export_folder), exist_ok=True)

    main_template = str(ROOT / "templates" / "main" / "main.jinja")

    # topologically ordered nodes
    ordered_nodes = graph.get_ordered_nodes(reversed=False)

    if input_names is None:
        input_names = [
            node.name() + "_input_" + str(i)
            for (node, i) in graph.get_free_input_tuples()
        ]

    if output_names is None:
        output_names = [
            node.name() + "_output_" + str(i)
            for (node, i) in graph.get_free_output_tuples()
        ]

    forward_body_code = []

    for i, node in enumerate(ordered_nodes):
        # print(i, node.name())

        node.get_operator().set_backend(ExportLibTorchScript._name)
        op_impl = node.get_operator().get_impl()

        if op_impl is None:
            forward_body_code.append(
                f"  #[ERROR] Operator {node.name()}[{node.type()}] doesn't have an implementation.\n"
            )
        elif not isinstance(op_impl, ExportLibTorchScript):
            forward_body_code.append(
                f"  #[ERROR] Operator {node.name()}[{node.type()}] doesn't have an exportable backend ({op_impl}).\n"
            )
        else:
            required_specs = op_impl.get_required_spec()
            specs = op_impl.get_best_match(required_specs)
            export_node = op_impl.get_export_node(specs)
            if export_node is None:
                forward_body_code.append(
                    f"  #[ERROR] Could not find export node for {node.name()}[{node.type()}].\n"
                )
            else:
                op = export_node(node, None)
                forward_body_code += op.forward()

    attribs = {
        "input_names": input_names,
        "output_names": output_names,
        "forward_body": forward_body_code,
        "date": datetime.datetime.now().strftime("%Y-%b-%d %H:%M"),
        "default_inputs": default_input_values,
        "input_dtype": input_dtype,
    }

    generate_file(export_folder / forward_script_filename, main_template, **attribs)

    # with open(export_folder / forward_script_filename, "w") as f:
    #    f.writelines(forward_body_code)
