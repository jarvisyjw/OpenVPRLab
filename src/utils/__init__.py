"""Utility entry points with optional heavy dependencies loaded on demand."""


def compute_recall_performance(*args, **kwargs):
    from .metrics import compute_recall_performance as implementation

    return implementation(*args, **kwargs)


def display_recall_performance(*args, **kwargs):
    from .metrics import display_recall_performance as implementation

    return implementation(*args, **kwargs)


__all__ = ["compute_recall_performance", "display_recall_performance"]
