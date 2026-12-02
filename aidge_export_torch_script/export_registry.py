from aidge_core.export_utils import ExportLib, ExportNode, code_generation
from aidge_export_torch_script import ROOT


class ExportLibTorchScript(ExportLib):
    _name = "export_torch_script"
    static_files = {}


class ExportNodeTorch(ExportNode):
    """Base node exporter class for the export_torch_script backend."""

    def __init__(self, *args, **kwargs) -> None:
        """Initialize node attributes for export."""
        super().__init__(*args, **kwargs)
        # default template
        self.forward_template = str(
            ROOT / "templates" / "kernel_forward" / "torch_function_call_forward.jinja"
        )
        # self.config_template = None
        # self.include_list = []
        # self.kernels_to_copy = []

    def export(self, _: str) -> list[str]:
        """Define how to export the node implementation.

        Create required files for the forward implementation of the node. This may
        include supporting computation kernels, functions, or data allocation.

        Returns a list of includes required to define the node inference.
        """
        # No other files to export, since single torch script
        return []

    def forward(self) -> list[str]:
        """Generate a string with the forward implementation for the node.

        The implementation must read from the allocated variable for each input.
        The implementation must write to the allocated variable for each output.
        All intermediate variables are named as to reduce the likelihood of conflicts.
        The generated code must be properly scoped.

        See aidge_core.export_utils.scheduler_export for more information on the generated execution code context.
        See aidge_core.export_utils.node_export.ExportNode for more information on available attributes on the node and input/output tensors.

        Generates code for a forward pass using the specific `forward_template`.
        """
        if self.forward_template is None:
            raise ValueError("forward_template have not been defined")
        forward_call: str = code_generation.generate_str(
            self.forward_template, **self.attributes
        )
        return [forward_call]
