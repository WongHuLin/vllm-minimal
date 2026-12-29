"""Keep CPU-only scheduling and policy tests independent of CUDA."""

__all__ = ["LLM"]


def __getattr__(name):
    if name == "LLM":
        from .model import LLM
        return LLM
    raise AttributeError(name)
