"""Build Mikiri from pinned source outside the immutable Satori release."""
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

from backend import ROOT
from .satori_identity import MODEL_DIR

REVISION = "c1d6fb4fe4d76a2f1bffefab60ea44ac331a0d9a"
SOURCE_SHA256 = "ed4bd8778b4fc6417e592c35e604f63d7f7a2fbd452ab13e27f444b5b5a9e1a1"
RUNTIME = ROOT / ".venv" / "mikiri" / REVISION


def _cached_library():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("请在 Apple Silicon Mac 上使用原生 arm64 Python 3.12（非 Rosetta）")
    library = RUNTIME / "libmikiri_c.dylib"
    receipt = RUNTIME / "SHA256SUMS"
    # Mikiri opens its bot catalog relative to the loaded dylib.
    catalog = RUNTIME / "mikiri.json"
    if any(p.is_symlink() or not p.is_file() for p in (library, catalog, receipt)):
        return None
    if catalog.read_bytes() != (MODEL_DIR / catalog.name).read_bytes():
        return None
    if receipt.read_bytes() != _checksum(library) + _checksum(catalog):
        return None
    return library


def library_path():
    library = _cached_library()
    if library is None:
        raise RuntimeError("Mikiri 未构建或已损坏，请运行 启动魂天道场.command")
    return library


def _checksum(path):
    return f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n".encode()


def build():
    cached = _cached_library()
    if cached is not None:
        return cached

    from cmake import CMAKE_BIN_DIR

    cmake = Path(CMAKE_BIN_DIR) / "cmake"
    RUNTIME.mkdir(parents=True, exist_ok=True)
    print("[Mikiri] 正在构建 Apple Silicon 原生推理库…", flush=True)
    with tempfile.TemporaryDirectory(dir=RUNTIME) as tmp:
        work = Path(tmp)
        archive = work / "source.tar.gz"
        with urlopen(f"https://codeload.github.com/nanomena/mikiri/tar.gz/{REVISION}", timeout=60) as response:
            source = response.read(4 * 1024 * 1024)
        if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
            raise ValueError("Mikiri 源码 SHA-256 校验失败")
        archive.write_bytes(source)
        with tarfile.open(archive) as tar:
            tar.extractall(work, filter="data")
        out = work / "build"
        subprocess.run([cmake, "-S", work / f"mikiri-{REVISION}", "-B", out,
                        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_OSX_ARCHITECTURES=arm64",
                        "-DMIKIRI_BUILD_CLI=OFF"], check=True)
        subprocess.run([cmake, "--build", out, "--target", "mikiri_c", "--parallel", "4"], check=True)
        library = out / "libmikiri_c.dylib"
        receipt = out / "SHA256SUMS"
        catalog = out / "mikiri.json"
        receipt.write_bytes(_checksum(library) + _checksum(catalog))
        for file in (library, catalog, receipt):
            os.replace(file, RUNTIME / file.name)
    return library_path()


if __name__ == "__main__":
    print(build())
