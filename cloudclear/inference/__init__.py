"""Inference engine for full-scene cloud removal."""
from .infer import CloudClearInference
from .sliding_window import sliding_window_inference

__all__ = ["CloudClearInference", "sliding_window_inference"]
