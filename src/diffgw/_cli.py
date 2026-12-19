"""Report missing optional dependencies before starting a PyTorch tool."""

from importlib import import_module


def _run(module):
    try:
        tool = import_module(f"torchwave.{module}")
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "scipy"}:
            raise
        extra = "torch,qnm-generation" if module.startswith("qnm.") else "torch"
        raise SystemExit(f'This tool requires PyTorch. Install it with python -m pip install "diffgw[{extra}]".') from None
    return tool.main()


def benchmark():
    return _run("benchmark")


def profile():
    return _run("profile")


def generate_qnm():
    return _run("qnm.generate")


def generate_london_qnm():
    return _run("qnm.london")
