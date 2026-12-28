"""Two fixed-address CUDA graphs for one long-lived native Session."""
import logging

from .satori_config import cuda_graph_enabled


def fatal_cuda_error(exc):
    message = str(exc).lower()
    return any(error in message for error in (
        "device-side assert", "illegal memory access", "misaligned address",
        "unspecified launch failure", "illegal instruction", "context is destroyed",
    ))


def live_runner(runner):
    cache = runner.cache
    if cache is None or not cuda_graph_enabled():
        return runner
    import torch

    model = cache.model
    if model.device.type != "cuda" or model.dtype != torch.bfloat16:
        return runner
    try:
        # PyTorch 2.9 allocates the default generator's seed_extragraph_ and
        # offset_extragraph_ on first registration. Inference tensors here
        # would break capture_prologue().fill_() during later rollout capture.
        with torch.inference_mode(False), torch.cuda.device(model.device):
            return _LiveRunner(runner, torch)
    except Exception as exc:
        if fatal_cuda_error(exc):
            raise
        logging.warning("CUDA live graph unavailable, using eager inference", exc_info=True)
        return runner


class _LiveRunner:
    def __init__(self, runner, torch):
        self._runner = runner
        self.cache = cache = runner.cache
        model = cache.model
        if cache.position.numel() != 1 or cache.position.item() != 0:
            raise ValueError("Expected a fresh single-seat cache")
        self.cells = torch.full((1, model.a.keys, model.a.slots), -1,
                                device=model.device, dtype=torch.int16)
        self.mask = torch.ones((1, model.a.actions), device=model.device, dtype=torch.uint8)
        self.graphs = {}
        stream = torch.cuda.Stream(device=model.device)
        stream.wait_stream(torch.cuda.current_stream())
        cache.static_window = True
        try:
            with torch.cuda.stream(stream):
                for outcome in (False, True, True):
                    model.step_batch(self.cells, self.mask, cache, outcome)
                cache.position.zero_()
                for outcome in (False, True):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        outputs = model.step_batch(self.cells, self.mask, cache, outcome)
                    self.graphs[outcome] = graph, outputs
                    cache.position.zero_()

                # Validate both paths while the ring is still disposable.
                for outcome, (graph, outputs) in self.graphs.items():
                    expected = model.step_batch(self.cells, self.mask, cache, outcome)
                    slot = cache.kv[..., 0, :].clone()
                    cache.kv[..., 0, :].zero_()
                    cache.position.zero_()
                    graph.replay()
                    torch.testing.assert_close(outputs, expected, atol=0, rtol=0)
                    torch.testing.assert_close(cache.kv[..., 0, :], slot, atol=0, rtol=0)
                    if cache.position.item() != 1:
                        raise RuntimeError("Live graph did not advance exactly once")
                    cache.position.zero_()
        finally:
            cache.static_window = False
            torch.cuda.current_stream().wait_stream(stream)
            cache.position.zero_()

    def step_batch(self, cells, mask, need_outcome=False):
        import torch

        with torch.inference_mode():
            self.cells.copy_(torch.as_tensor(cells))
            self.mask.copy_(torch.as_tensor(mask))
            graph, outputs = self.graphs[need_outcome]
            graph.replay()
            # Native Session.feed discards intermediate outputs and copies
            # the final decision to host before any subsequent graph replay.
            return outputs

    def park(self):
        # A different request thread/stream may check this ring out next.
        import torch
        self._ready = torch.cuda.current_stream(self.cache.model.device).record_event()

    def resume(self):
        import torch
        torch.cuda.current_stream(self.cache.model.device).wait_event(self._ready)
        self._ready = None

    def reset(self):
        self.cache.position.zero_()

    def close(self):
        self.graphs.clear()
        self._runner.close()
