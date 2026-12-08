# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Build the samtokv2 runtime environments on top of the NeMo-RL image.

Each environment is a fresh venv whose site-packages chains to the image venvs listed in
``[tool.samtokv2.envs.<name>]`` of pyproject.toml through a ``.pth`` file. Only the packages of
the environment's extra are installed, as wheels with ``--no-deps``, plus pure-Python source
checkouts under third_parts/ (patched, then installed editable), so nothing is compiled and
the image itself is never modified.

Usage (with the image's Python, e.g. at job start):
    python3.13 jobs/env/setup_env.py [rl] [sft] [tokenizer] [--root DIR]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = os.environ.get("SAMTOKV2_ENV_ROOT", "/tmp/samtokv2_envs")


def site_packages(venv: Path | str) -> str:
    paths = glob.glob(os.path.join(venv, "lib", "python3*", "site-packages"))
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one site-packages under {venv}, found {paths}")
    return paths[0]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def unmet_requirements(python: str, packages: list[str]) -> list[str]:
    """Requirements of ``packages`` that the layered environment does not satisfy."""
    code = r"""
import importlib.metadata as md, json, sys
from packaging.requirements import Requirement
out = []
for name in json.loads(sys.argv[1]):
    for r in md.requires(Requirement(name).name) or []:
        req = Requirement(r)
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        try:
            have = md.version(req.name)
        except md.PackageNotFoundError:
            out.append(f"{name}: {req} (missing)")
            continue
        if req.specifier and not req.specifier.contains(have, prereleases=True):
            out.append(f"{name}: {req} (have {have})")
print(json.dumps(out))
"""
    res = subprocess.run([python, "-c", code, json.dumps(packages)], check=True, capture_output=True, text=True)
    return json.loads(res.stdout)


def apply_patch(src: Path, patch: Path) -> None:
    """Apply ``patch`` to the checkout ``src`` unless it is already applied."""
    already = subprocess.run(["git", "apply", "--reverse", "--check", str(patch)], cwd=src, capture_output=True)
    if already.returncode == 0:
        print(f"patch already applied: {patch.name} -> {src}")
        return
    run(["git", "-C", str(src), "apply", "--check", str(patch)])
    run(["git", "-C", str(src), "apply", str(patch)])


def dist_name(src: Path) -> str:
    return tomllib.loads((src / "pyproject.toml").read_text())["project"]["name"]


def build(name: str, cfg: dict, project: dict, root: Path) -> None:
    env = cfg["envs"][name]
    packages = project["optional-dependencies"][env["extra"]]
    venv = root / name
    run([cfg["python"], "-m", "venv", "--clear", str(venv)])
    python = str(venv / "bin" / "python")
    # venvs do not ship python3-config; Megatron-Core's dataset Makefile needs it to find its
    # prebuilt helpers extension (otherwise it tries to rebuild it).
    for tool in Path(cfg["python"]).resolve().parent.glob("python3*-config"):
        (venv / "bin" / tool.name).symlink_to(tool)

    # site.addsitedir (not a bare path) so the base venvs' own .pth files, e.g. editable
    # installs of Megatron-Core / Megatron-Bridge, are processed too.
    bases = [site_packages(b) for b in env["base"]]
    lines = [f"import site; site.addsitedir({b!r})" for b in bases]
    # Source checkouts imported in place (no build step), e.g. third_parts/sam2 without its CUDA extension.
    lines += [str(REPO / p) for p in env.get("paths", [])]
    Path(site_packages(venv), "_samtokv2_image_base.pth").write_text("\n".join(lines) + "\n")

    # Pure-Python packages published only as source distributions are listed in `sdist`; nothing is compiled.
    allow_sdist = [arg for name in env.get("sdist", []) for arg in ("--no-binary", name)]
    # Source packages build with the image's setuptools (pinned in [build-system]) instead of a fresh download.
    pip = [python, "-m", "pip", "install", "--no-deps", "--no-build-isolation"]
    run([*pip, "--only-binary", ":all:", *allow_sdist, *packages])
    editable = []
    for src, patch in env.get("editable", {}).items():
        src = REPO / src
        if not (src / "pyproject.toml").exists():
            raise FileNotFoundError(f"{src} is empty; run `git submodule update --init`")
        apply_patch(src, REPO / patch)
        run([*pip, "-e", str(src)])
        editable.append(dist_name(src))
    run([*pip, "-e", str(REPO)])

    unmet = unmet_requirements(python, packages + editable)
    print(f"[{name}] ready: {python}")
    for line in unmet:
        print(f"[{name}] unmet requirement: {line}")


def main() -> None:
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    cfg = pyproject["tool"]["samtokv2"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("envs", nargs="*", choices=sorted(cfg["envs"]), help="default: all")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="directory that holds the venvs")
    args = parser.parse_args()
    for name in args.envs or sorted(cfg["envs"]):
        build(name, cfg, pyproject["project"], Path(args.root))


if __name__ == "__main__":
    sys.exit(main())
