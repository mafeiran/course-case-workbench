"""Build a portable application directory and archive for the current OS."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
NAME = "course-case"


def main():
    platform = {"darwin": "macos", "win32": "windows", "linux": "linux"}[sys.platform]
    machine = os.uname().machine if hasattr(os, "uname") else os.environ["PROCESSOR_ARCHITECTURE"].lower()
    output = ROOT / "dist"
    output.mkdir(exist_ok=True)
    options = ["--collect-data", "course_tool", "--collect-data", "mcp", "--collect-all", "econml", "--collect-all", "sparse", "--collect-all", "lightgbm",
               "--copy-metadata", "econml", "--copy-metadata", "formulaic", "--exclude-module", "tensorflow",
               "--collect-all", "xgboost", "--hidden-import", "sklearn.utils._typedefs",
               "--hidden-import", "scipy.special._cdflib", "--hidden-import", "pandas.io.formats.style"]
    if sys.platform == "darwin":
        configured = os.environ.get("COURSE_CASE_OPENMP")
        candidates = [Path(configured)] if configured else [
            Path("/opt/homebrew/opt/libomp/lib/libomp.dylib"), Path("/usr/local/opt/libomp/lib/libomp.dylib")]
        library = next((candidate for candidate in candidates if candidate.is_file()), None)
        if library is None:
            raise SystemExit("macOS 打包需提供 libomp。请设置 COURSE_CASE_OPENMP 指向该文件。")
        options += ["--add-binary", f"{library}{os.pathsep}."]
    with TemporaryDirectory(prefix="course-case-package-") as location:
        directory = Path(location)
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
                        "--name", NAME, "--distpath", str(directory), "--workpath", str(directory / "work"),
                        "--specpath", str(directory), *options, str(ROOT / "launch.py")], check=True, cwd=ROOT)
        app = directory / NAME
        executable = app / ("course-case.exe" if sys.platform == "win32" else NAME)
        subprocess.run([str(executable), "self-test"], check=True, cwd=directory, timeout=240)
        subprocess.run([sys.executable, str(ROOT / "tests/check_mcp.py"), str(executable)], check=True, cwd=directory)
        subprocess.run([sys.executable, str(ROOT / "tests/check_package.py"), str(executable)], check=True, cwd=directory)
        for document in ("README.md", "COURSE-CASE-REQUESTS.md"):
            shutil.copy2(ROOT / document, app)
        shutil.copytree(ROOT / ".agents", app / ".agents", ignore=shutil.ignore_patterns("._*", ".DS_Store"))
        for sidecar in app.rglob("._*"):
            if sidecar.is_file():
                sidecar.unlink()
        if sys.platform == "win32":
            (app / "打开软件.cmd").write_text('@echo off\r\n"%~dp0course-case.exe" app\r\n', encoding="ascii")
            archive = shutil.make_archive(str(output / f"course-case-{platform}-{machine}"), "zip", directory, NAME)
        else:
            if sys.platform == "darwin":
                launcher = app / "打开软件.command"
                launcher.write_text('#!/bin/sh\ncd -- "$(dirname -- "$0")"\nexec ./course-case app\n', encoding="utf-8")
                launcher.chmod(0o755)
            archive = output / f"course-case-{platform}-{machine}.tar.gz"
            subprocess.run(["tar", "-czf", str(archive), "-C", str(directory), NAME],
                           check=True, env={**os.environ, "COPYFILE_DISABLE": "1"}, timeout=240)
        print(archive)


if __name__ == "__main__":
    main()
