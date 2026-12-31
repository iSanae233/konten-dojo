"""Standalone Satori 3.1 loader. No repository imports or sys.path mutation."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import platform
import sys
from threading import RLock

_LOCK = RLock()
NATIVE_LIBRARIES = {"win-x64": "libmikiri_c.dll", "macos-arm64": "libmikiri_c.dylib"}
_REQUIRED = {"satori3_engine.py", "engine.py", "_assets.py", "ftt.py", "protocol.py",
             "mikiri_runtime.py", "mikiri.json",
             "riichi-4p-2613.safetensors", "MODEL-LICENSE.txt", "MIKIRI-LICENSE.txt",
             "calibration.json", "config.json", "MODEL_CARD.md", "manifest.json"}


def current_platform():
    machine = platform.machine().lower()
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "win-x64"
    if sys.platform == "darwin" and machine == "arm64":
        return "macos-arm64"
    raise RuntimeError(f"Unsupported Satori platform: {sys.platform} {machine}")


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_bundle(bundle_dir=None, *, expected_sha256=None, platform=None):
    """Verify offline on any host. Loading additionally requires a matching host."""
    root = Path(bundle_dir or Path(__file__).parent)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid bundle directory")
    files = set()
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected bundle entry {path.name}")
        files.add(path.name)
    if not {"manifest.json", "SHA256SUMS"} <= files:
        raise ValueError("Missing bundle files")
    index = root/"SHA256SUMS"
    if expected_sha256 is not None and digest(index) != expected_sha256:
        raise ValueError("Untrusted checksum index")
    hashes = {}
    for line in index.read_text(encoding="utf8").splitlines():
        checksum, name = line.split("  ", 1)
        if name in hashes or Path(name).name != name or len(checksum) != 64:
            raise ValueError("Invalid checksum entry")
        hashes[name] = checksum
    if set(hashes) != files - {"SHA256SUMS"}:
        raise ValueError("Missing or untracked bundle files")
    for name, checksum in hashes.items():
        if digest(root/name) != checksum:
            raise ValueError(f"Checksum mismatch for {name}")
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf8"))
    hashes.pop("manifest.json")
    if not isinstance(manifest, dict) or manifest.get("sha256") != hashes or manifest.get("version") not in ("3.0", "3.1"):
        raise ValueError("Manifest mismatch")
    # The original 3.0 Windows release predates both platform fields.
    target = manifest.get("platform", "win-x64" if manifest["version"] == "3.0" else None)
    if not isinstance(target, str) or target not in NATIVE_LIBRARIES or platform not in (None, target):
        raise ValueError("Unsupported or mismatched bundle platform")
    native = NATIVE_LIBRARIES[target]
    if ("platform" in manifest or "native_library" in manifest) and manifest.get("native_library") != native:
        raise ValueError("Manifest native library mismatch")
    required = _REQUIRED | {native, "SHA256SUMS"}
    if target == "win-x64" and "bc_report.json" in hashes:
        required.add("bc_report.json")
    if files != required:
        raise ValueError(f"Unexpected or missing {target} bundle files: {sorted(files ^ required)}")
    return True


def load_engine(bundle_dir, device="auto", bot=None):
    verify_bundle(bundle_dir, platform=current_platform())
    root = Path(bundle_dir).resolve()
    config = json.loads((root/"config.json").read_text(encoding="utf8"))
    # Treat engine.py as a private package so all sibling imports stay local.
    name = "_satori3_" + sha256(str(root).encode()).hexdigest() + digest(root/"SHA256SUMS")
    with _LOCK:
        if name not in sys.modules:
            spec = spec_from_file_location(name, root/"engine.py", submodule_search_locations=[str(root)])
            module = module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(name, None)
                raise
        engine = sys.modules[name].Satori3Engine
    return engine(root, device=device, bot=config["default_bot"] if bot is None else bot)
