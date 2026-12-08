#!/usr/bin/env python3
"""Build and test CyNM the way Cyngine compiles it: the engine's pinned Clang 23.1.7, CMake, Ninja
and slangc 2026.23.1, its toolchain file, its compiler options (CYNM_CYNGINE_STRICT) and its four
build tiers (Debug, Development, Test, Shipping). See docs/BuildManifest.md.

    python scripts/validate_cyngine.py                          # the four tiers on this host
    python scripts/validate_cyngine.py --wsl                    # (Windows) also on Linux, in WSL
    python scripts/validate_cyngine.py --tiers Test Shipping
    python scripts/validate_cyngine.py --cpu-only               # no Vulkan: cynm_core and cynm_bake
    python scripts/validate_cyngine.py --no-embed               # CYNM_EMBED_SPIRV=OFF, CYNNL_EMBED_SPIRV=OFF

Each tier runs cynm-tests-cpu, cynm-tests-vulkan (CoopVec path where the GPU has it) and
cynm-tests-vulkan-common (common path forced, every program read from SPIR-V files). The Vulkan
tests run on the first device of the machine (CYNM_VK_DEVICE picks another) and skip themselves
when there is none. CyNNL is built from --cynnl (default: ../CyNNL), unmodified.

The engine must have been prepared on this machine (its toolchains and toolchain files); the script
never downloads anything. Two layouts are understood: <engine>/Engine/Intermediate + <engine>/Build/
Toolchains (since 2026-12-06) and <engine>/Intermediate + <engine>/Toolchains (CyngineCore before).
On Linux the tools are in ~/.cyngine/toolchains. Exit code 0 only if every tier passed.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIERS = ["Debug", "Development", "Test", "Shipping"]
CMAKE_VERSION = "4.5.1"
SLANG_VERSION = "2026.23.1"


def log(message: str) -> None:
    print(f"[cynm-cyngine] {message}", flush=True)


def run(cmd: list[str], cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True, env=env)


def default_engine() -> Path:
    env = os.environ.get("CYNGINE_ROOT")
    if env:
        return Path(env)
    for name in ("Cyngine", "CyngineCore"):
        if (ROOT.parent / name).exists():
            return ROOT.parent / name
    return ROOT.parent / "Cyngine"


def platform_name() -> str:
    system = platform.system()
    if system == "Windows":
        return "Win64"
    if system == "Linux":
        return "Linux64"
    raise SystemExit(f"error: Cyngine builds on Windows and Linux only (this is {system})")


def toolchains_dir(engine: Path, name: str) -> Path:
    if name == "Linux64":
        return Path.home() / ".cyngine" / "toolchains"
    for candidate in (engine / "Build" / "Toolchains", engine / "Toolchains"):
        if candidate.exists():
            return candidate
    raise SystemExit(f"error: no toolchains under {engine}: prepare the engine first")


def toolchain_file(engine: Path, name: str) -> Path:
    tail = Path("Intermediate") / "Build" / "CyngineServer" / name / "Development" / "Generated" / f"toolchain-{name}.cmake"
    for base in (engine / "Engine", engine):
        if (base / tail).exists():
            return base / tail
    raise SystemExit(f"error: toolchain-{name}.cmake is missing under {engine}: prepare the engine first")


def host_tools(engine: Path) -> tuple[Path, Path, Path, Path, str]:
    """cmake, ctest, slangc, toolchain file, platform name."""
    name = platform_name()
    tools = toolchains_dir(engine, name)
    exe = ".exe" if name == "Win64" else ""
    cmake_bin = tools / "cmake" / CMAKE_VERSION / name / "bin"
    cmake, ctest = cmake_bin / f"cmake{exe}", cmake_bin / f"ctest{exe}"
    slangc = tools / "slang" / SLANG_VERSION / name / "bin" / f"slangc{exe}"
    chain = toolchain_file(engine, name)
    for path in (cmake, ctest, slangc):
        if not path.exists():
            raise SystemExit(f"error: {path} is missing: prepare the engine first")
    return cmake, ctest, slangc, chain, name


def build_root(args: argparse.Namespace, name: str) -> Path:
    if args.build_root:
        return args.build_root
    # A build on a Windows drive from WSL is slow: keep it in the Linux file system.
    if name == "Linux64" and str(ROOT).startswith("/mnt/"):
        return Path.home() / ".cache" / "cynm-cyngine"
    return ROOT / "build" / "cyngine"


def run_tier(tier: str, args: argparse.Namespace) -> None:
    cmake, ctest, slangc, chain, name = host_tools(args.engine)
    build_dir = build_root(args, name) / f"{name.lower()}-{tier.lower()}{'-noembed' if args.no_embed else ''}"
    cmd = [str(cmake), "-S", str(ROOT), "-B", str(build_dir), "-G", "Ninja",
           f"-DCMAKE_TOOLCHAIN_FILE={chain}",
           # The tier decides optimisation and NDEBUG; the build type only names the configuration.
           f"-DCMAKE_BUILD_TYPE={'Debug' if tier == 'Debug' else 'RelWithDebInfo'}",
           "-DCMAKE_CXX_STANDARD=20", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
           "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
           f"-DCYNNL_DIR={args.cynnl.resolve()}",
           "-DCYNM_BUILD_TESTS=ON", "-DCYNM_BUILD_TOOLS=ON",
           f"-DCYNM_ENABLE_VULKAN={'OFF' if args.cpu_only else 'ON'}",
           f"-DCYNM_EMBED_SPIRV={'OFF' if args.no_embed else 'ON'}",
           f"-DCYNNL_EMBED_SPIRV={'OFF' if args.no_embed else 'ON'}",
           "-DCYNNL_FETCH_SLANG=OFF", f"-DCYNNL_SLANGC_PATH={slangc}",
           f"-DCYNM_CYNGINE_TIER={tier}"]
    if args.unity:
        cmd.append("-DCMAKE_UNITY_BUILD=ON")
    run(cmd)
    run([str(cmake), "--build", str(build_dir), "--parallel"])
    run([str(ctest), "--test-dir", str(build_dir), "--output-on-failure"])


def run_wsl(args: argparse.Namespace) -> None:
    wsl = shutil.which("wsl") or shutil.which("wsl.exe")
    if wsl is None:
        raise SystemExit("error: WSL is not available")

    def linux(path: Path) -> str:
        return subprocess.run([wsl, "wslpath", "-a", path.resolve().as_posix()], capture_output=True, text=True,
                              check=True).stdout.strip()

    cmd = [wsl, "--cd", linux(ROOT), "--", "python3", "scripts/validate_cyngine.py",
           "--engine", linux(args.engine), "--cynnl", linux(args.cynnl), "--tiers", *args.tiers]
    for flag in ("cpu_only", "no_embed", "unity"):
        if getattr(args, flag):
            cmd.append("--" + flag.replace("_", "-"))
    run(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and test CyNM under Cyngine's conditions")
    parser.add_argument("--engine", type=Path, default=default_engine(),
                        help="Cyngine checkout (default: $CYNGINE_ROOT, ../Cyngine or ../CyngineCore)")
    parser.add_argument("--cynnl", type=Path, default=ROOT.parent / "CyNNL", help="CyNNL 0.4 checkout")
    parser.add_argument("--tiers", nargs="+", default=TIERS, choices=TIERS)
    parser.add_argument("--cpu-only", action="store_true", help="build without Vulkan")
    parser.add_argument("--no-embed", action="store_true", help="no embedded SPIR-V (programs from files)")
    parser.add_argument("--unity", action="store_true", help="CMAKE_UNITY_BUILD=ON")
    parser.add_argument("--build-root", type=Path, help="where the build directories go")
    parser.add_argument("--wsl", action="store_true", help="Windows: also run the tiers on Linux in WSL")
    args = parser.parse_args()

    rows: list[tuple[str, bool, float]] = []

    def step(label: str, fn) -> None:
        log(f"=== {label}")
        start = time.monotonic()
        try:
            fn()
            ok = True
        except (subprocess.CalledProcessError, SystemExit) as exc:
            log(f"FAILED: {exc}")
            ok = False
        rows.append((label, ok, time.monotonic() - start))

    for tier in args.tiers:
        step(f"{platform.system()} {tier}", lambda t=tier: run_tier(t, args))
    if args.wsl and platform.system() == "Windows":
        step("Linux (WSL), every requested tier", lambda: run_wsl(args))

    print("\n" + "=" * 70)
    for label, ok, seconds in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {label:<48} {seconds:7.1f}s")
    print("=" * 70)
    all_ok = all(ok for _, ok, _ in rows)
    print("CYNGINE VALIDATION " + ("PASSED" if all_ok else "FAILED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
