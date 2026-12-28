"""Runtime defaults shared by live inference, scoring and rollout."""
import logging
import os


def default_device():
    value = os.getenv("SATORI_DEVICE", "auto").strip().lower()
    if value in ("auto", "cuda", "cpu", "dll"):
        return value
    logging.warning("Invalid SATORI_DEVICE=%r; using auto", value)
    return "auto"


def cuda_graph_enabled(override=None):
    if override is not None:
        return override
    return os.getenv("SATORI_NO_CUDAGRAPH", "").strip().lower() not in ("1", "true", "yes", "on")


def encode_workers():
    value = os.getenv("SATORI_ENCODE_WORKERS")
    if value is not None:
        try:
            workers = int(value.strip())
            if 1 <= workers <= 16:
                return workers
        except ValueError:
            pass
        logging.warning("Invalid SATORI_ENCODE_WORKERS=%r; expected 1..16, using default", value)
    return min(16, max(1, (os.cpu_count() or 2) - 2))
