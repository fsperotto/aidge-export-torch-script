from pathlib import Path
from importlib.metadata import version

# Constants
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]


def show_version():
    version_aidge_export_torch_script = version("aidge_export_torch_script")
    print(f"Aidge Export TORCH SCRIPT: {version_aidge_export_torch_script}")


def get_project_version() -> str:
    return version("aidge_export_torch_script")
