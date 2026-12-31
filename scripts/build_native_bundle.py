"""Build the native Satori release on its target host with Python 3.12 and CMake."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from auto_update import RELEASE_ROOT, _download_url
from backend.ai.bundle import _read_checksums
from backend.ai.satori_identity import DEFAULT_BOT, MACOS_RELEASE_TAG, MODEL_VERSION, WIN_RELEASE_TAG
from scripts.satori_bundle.satori3_engine import NATIVE_LIBRARIES, current_platform, digest, verify_bundle

REVISION = "c1d6fb4fe4d76a2f1bffefab60ea44ac331a0d9a"
SOURCE_SHA256 = "ed4bd8778b4fc6417e592c35e604f63d7f7a2fbd452ab13e27f444b5b5a9e1a1"
LEGACY_TAG = "satori-3.0"
LEGACY_PIN = "8638c2fcec37f0ec411faebbac2068e2b9981a89cab4362454b94e25f2b92db0"
LEGACY = ROOT / "models" / LEGACY_TAG
TAGS = {"win-x64": WIN_RELEASE_TAG, "macos-arm64": MACOS_RELEASE_TAG}
RUNTIME = Path(__file__).with_name("satori_bundle")
WEIGHTS = "riichi-4p-2613.safetensors"
SHARED = ("ftt.py", "mikiri_runtime.py", "protocol.py", "mikiri.json", "calibration.json",
          "config.json", "MODEL-LICENSE.txt", "MIKIRI-LICENSE.txt", "MODEL_CARD.md", WEIGHTS)


def build_mikiri(work, platform):
    archive = work / "source.tar.gz"
    _download_url(f"https://codeload.github.com/nanomena/mikiri/tar.gz/{REVISION}",
                  archive, archive.name, timeout=90)
    if digest(archive) != SOURCE_SHA256:
        raise ValueError("Mikiri source SHA-256 mismatch")
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter="data")
    source = work / f"mikiri-{REVISION}"
    out = work / "build"
    if platform == "win-x64":
        # CMake defines mikiri_c_EXPORTS for this SHARED target. MSVC omits the lib prefix.
        # Upstream only builds multiple kernels for GCC/Clang. Keep the DLL x64-safe.
        shutil.copyfile(RUNTIME.with_name("msvc_gemm.cpp"), source / "msvc_gemm.cpp")
        with (source / "CMakeLists.txt").open("a", encoding="utf8") as cmake:
            cmake.write("""
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    add_library(gemm_avx2 OBJECT src/mikiri/core/gemm.cpp)
    target_include_directories(gemm_avx2 PRIVATE src)
    target_compile_options(gemm_avx2 PRIVATE /arch:AVX2)
    target_compile_definitions(gemm_avx2 PRIVATE __FMA__=1 MIKIRI_GEMM=linear_f32_avx2)
    target_compile_definitions(mikiri_c PRIVATE MIKIRI_GEMM=linear_f32_baseline)
    target_sources(mikiri_c PRIVATE msvc_gemm.cpp $<TARGET_OBJECTS:gemm_avx2>)
endif()
""")
        flags = ["-A", "x64", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded",
                 f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE={out}"]
        binary = "mikiri_c.dll"
    else:
        flags = ["-DCMAKE_OSX_ARCHITECTURES=arm64", f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE={out}",
                 "-DCMAKE_BUILD_WITH_INSTALL_NAME_DIR=ON", "-DCMAKE_INSTALL_NAME_DIR=@rpath"]
        binary = NATIVE_LIBRARIES[platform]
    subprocess.run(["cmake", "-S", source, "-B", out, "-DCMAKE_BUILD_TYPE=Release",
                    "-DMIKIRI_BUILD_CLI=OFF", "-DMIKIRI_BUILD_SHARED=ON", *flags], check=True)
    subprocess.run(["cmake", "--build", out, "--config", "Release", "--target", "mikiri_c",
                    "--parallel", "4"], check=True)
    return out / binary


def assemble_bundle(library, destination, *, platform, source=LEGACY):
    """Copy only pinned shared assets. Publish a new directory after offline verification."""
    if any(destination.resolve().is_relative_to(p.resolve()) for p in (LEGACY, source)):
        raise ValueError("Refusing to modify the source release")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    native = NATIVE_LIBRARIES[platform]
    checksums = _read_checksums(source, LEGACY_PIN)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        for name in SHARED:
            target = stage / name
            if name == WEIGHTS and not (source / name).exists():
                _download_url(f"{RELEASE_ROOT}/{LEGACY_TAG}/{name}", target, name, timeout=90)
            else:
                shutil.copyfile(source / name, target)
            if digest(target) != checksums[name]:
                raise ValueError(f"Shared asset SHA-256 mismatch: {name}")
        for name in ("engine.py", "satori3_engine.py"):
            shutil.copyfile(RUNTIME / name, stage / name)
        assets = (RUNTIME / "_assets.py").read_text(encoding="utf8").format(native=native)
        (stage / "_assets.py").write_text(assets, encoding="utf8", newline="\n")
        shutil.copyfile(library, stage / native)
        for path in stage.glob("*.py"):
            compile(path.read_bytes(), path.name, "exec")

        card = stage / "MODEL_CARD.md"
        credit = card.read_text(encoding="utf8").split("## Runtime")[0]
        credit = credit.replace("Satori 3.0", f"Satori {MODEL_VERSION}").replace("Mikiri DLL", "Mikiri library")
        runtime = ("Windows x64. Optional CUDA requires BF16 and PyTorch with grouped-query attention."
                   if platform == "win-x64" else
                   "Apple Silicon macOS. CPU inference uses Accelerate and needs no PyTorch.")
        card.write_text(credit + f"""## Runtime

{runtime}
Python 3.11+ and NumPy are required. MJAI projection uses {native}.
Run Python with -B to keep the verified bundle free of bytecode caches.

Import satori3_engine.py from this folder and call verify_bundle(), then
load_engine(bundle_dir, device="auto", bot=None). Select "cpu" for native inference.
The SHA256SUMS digest in the external configuration can be supplied to
verify_bundle as expected_sha256. Keep that configuration separately.
""", encoding="utf8", newline="\n")
        config = json.loads((stage / "config.json").read_bytes())
        config.update(version=MODEL_VERSION, default_bot=DEFAULT_BOT)
        (stage / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n",
                                           encoding="utf8", newline="\n")
        hashes = {p.name: digest(p) for p in stage.iterdir()}
        manifest = dict(**config, sha256=hashes, benchmark=None, platform=platform,
                        native_library=native, mikiri_revision=REVISION, attribution="Miai Mahjong by nanomena",
                        model_license="Miai Model License 1.0", weights_modified=False, distillation=False)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                             encoding="utf8", newline="\n")
        hashes["manifest.json"] = digest(stage / "manifest.json")
        index = stage / "SHA256SUMS"
        index.write_text("".join(f"{hashes[n]}  {n}\n" for n in sorted(hashes)),
                         encoding="ascii", newline="\n")
        pin = digest(index)
        verify_bundle(stage, expected_sha256=pin, platform=platform)
        stage.rename(destination)
    return pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=TAGS, required=True)
    target = parser.parse_args().platform
    if target != current_platform():
        parser.error("Use a native Python interpreter on the target platform")
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        pin = assemble_bundle(build_mikiri(Path(tmp), target), dist / TAGS[target], platform=target)
    (dist / "BUNDLE_SHA256.txt").write_text(pin + "\n", encoding="ascii", newline="\n")
    print(f"BUNDLE_SHA256={pin}")


if __name__ == "__main__":
    main()
