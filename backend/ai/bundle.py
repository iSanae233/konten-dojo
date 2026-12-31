"""Authenticate the whole release before executing even its loader."""
import hashlib
import importlib.util
import logging
from pathlib import Path
import platform
import re
import sys
from threading import RLock

from .satori_config import torch_available
from .satori_identity import BUNDLE_SHA256, DEFAULT_BOT, MODEL_DIR, platform_bundle_spec

_LOCK = RLock()
_LOG = logging.getLogger(__name__)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_bundle_pin():
    platform_bundle_spec(machine=platform.machine())
    if not re.fullmatch("[0-9a-f]{64}", BUNDLE_SHA256):
        system = "macOS" if sys.platform == "darwin" else "Windows"
        raise ValueError(f"{system} 模型发布摘要尚未固定，请等待正式发布后再更新")


def read_checksums(folder):
    """Only use filenames from the pinned release manifest."""
    require_bundle_pin()
    files = _read_checksums(folder, BUNDLE_SHA256)
    foreign = ".dll" if sys.platform == "darwin" else ".dylib"
    if any(name.lower().endswith(foreign) for name in files):
        raise ValueError(f"模型清单包含其他平台的原生库 {foreign}")
    return files


def _read_checksums(folder, expected):
    root = Path(folder)
    index = root / "SHA256SUMS"
    if index.is_symlink() or not index.is_file():
        raise ValueError("Untrusted Satori SHA256SUMS")
    raw = index.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Untrusted Satori SHA256SUMS")
    files = {}
    for line in raw.decode("utf8").splitlines():
        digest, name = line.split("  ", 1)
        if name in files or Path(name).name != name:
            raise ValueError("Invalid checksum entry")
        files[name] = digest
    return files


def validate_metadata(folder):
    """Preflight from outside the trust boundary. Return verified source bytes."""
    root = Path(folder)
    index = root / "SHA256SUMS"
    files = read_checksums(root)
    sources = {}
    for path in root.iterdir():
        if path.is_symlink():
            raise ValueError(f"Linked bundle entry: {path.name}")
        if path.name == "__pycache__" and path.is_dir():
            continue
        if not path.is_file() or (path.name not in files and path != index):
            raise ValueError(f"Unexpected bundle entry: {path.name}")
    for name, expected in files.items():
        path = root / name
        if not path.is_file():
            raise ValueError(f"Missing bundle file: {name}")
        if name.endswith(".py"):
            sources[name] = path.read_bytes()
            actual = hashlib.sha256(sources[name]).hexdigest()
        else:
            actual = _digest(path)
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    return sources


def _source_module(name, path, source, *, package=False):
    # Do not execute an unverified .pyc from the ignored __pycache__ directory.
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _loader(root, sources):
    # Same isolated namespace as satori3_engine.load_engine. Preload its relative
    # imports from verified bytes without changing sys.path or import hooks.
    name = "_satori3_" + hashlib.sha256(str(root).encode()).hexdigest() + BUNDLE_SHA256
    entry = _source_module(name + "_loader", root / "satori3_engine.py",
                           sources["satori3_engine.py"])
    entry.verify_bundle(root, expected_sha256=BUNDLE_SHA256)
    if name not in sys.modules:
        package = _source_module(name, root / "engine.py", b"", package=True)
        children = ("mikiri_runtime", "_assets", "protocol")
        try:
            for child in children:
                filename = child + ".py"
                module = _source_module(name + "." + child, root / filename, sources[filename])
                setattr(package, child, module)
            exec(compile(sources["engine.py"], str(root / "engine.py"), "exec"), package.__dict__)
        except BaseException:
            for child in children:
                sys.modules.pop(name + "." + child, None)
            sys.modules.pop(name, None)
            raise
    return entry, name


def _check_cuda():
    if not torch_available():
        return False
    import torch
    if not torch.cuda.is_available():
        return False
    if not torch.cuda.is_bf16_supported() or torch.cuda.get_device_capability()[0] < 8:
        return False
    # A rollout must be able to tighten and restore the allocator limit.
    # Never guess the existing process-wide cap if a runtime lacks the getter.
    memory = getattr(torch.cuda, "memory", None)
    for name in ("get_per_process_memory_fraction", "set_per_process_memory_fraction"):
        if not callable(getattr(memory, name, None)):
            _LOG.warning("Missing torch.cuda.memory.%s, using CPU", name)
            return False
    # Exercise the exact attention capability required by ftt.py during startup.
    q = torch.zeros((1, 3, 1, 64), device="cuda", dtype=torch.bfloat16)
    torch.nn.functional.scaled_dot_product_attention(q, q[:, :1], q[:, :1], enable_gqa=True)
    torch.cuda.synchronize()
    return True


def load_bundle(path=None, device="auto", bot=DEFAULT_BOT):
    if device not in ("auto", "cuda", "cpu", "dll") or bot not in ("A", "B", "C"):
        raise ValueError("Invalid Satori device or bot")
    root = Path(path or MODEL_DIR).resolve()
    with _LOCK:
        sources = validate_metadata(root)
        loader, name = _loader(root, sources)
        if device in ("auto", "cuda"):
            try:
                if _check_cuda():
                    if name + ".ftt" not in sys.modules:
                        _source_module(name + ".ftt", root / "ftt.py", sources["ftt.py"])
                    return loader.load_engine(root, device="cuda", bot=bot)
            except Exception:
                _LOG.warning("Satori CUDA initialization failed, retrying on CPU", exc_info=True)
        # Re-enter the verified loader, never reuse a partially initialized engine.
        return loader.load_engine(root, device="cpu", bot=bot)
