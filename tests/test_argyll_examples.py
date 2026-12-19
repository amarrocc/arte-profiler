"""Run unchanged API examples with ARTE_PROFILER_ARGYLL_EXAMPLES=1.

On Apple Silicon, both ARM and Intel tools (Rosetta, if available) are tested.
On Intel macOS, Windows, or Linux, the matching supported tools are tested.
"""

import errno
import importlib.util
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import pytest

from arte_profiler import profiling_utils

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.environ.get("ARTE_PROFILER_ARGYLL_EXAMPLES") != "1", reason="Opt-in real ArgyllCMS examples")
@pytest.mark.parametrize("architecture", ["arm64", "x86_64"] if sys.platform == "darwin" else [None])
def test_supplied_examples_create_profiles_and_reports(tmp_path, monkeypatch, architecture):
    bins = Path(profiling_utils.get_argyll_bin_path())
    if architecture is not None:
        native = profiling_utils._macos_architecture()
        if architecture == "arm64" and native != "arm64":
            pytest.skip("ARM tools require Apple Silicon hardware")
        macos = ROOT / "src/arte_profiler/tools/argyllcms_v3.5.0/macos"
        bins = macos / "arm64/bin" if architecture == "arm64" else macos / "bin"
    for name in ("scanin", "colprof", "icclu"):
        executable = bins / (name + (".exe" if os.name == "nt" else ""))
        try:
            result = subprocess.run([str(executable), "-?"], capture_output=True, text=True, timeout=30)
        except OSError as error:
            if architecture == "x86_64" and native == "arm64" and error.errno in (errno.ENOEXEC, 86):
                pytest.skip("Intel tools on Apple Silicon require Rosetta")
            raise
        expected = "V3.2.0" if name == "icclu" else "3.5.0"
        assert result.returncode in (0, 1) and expected in result.stdout + result.stderr
    monkeypatch.setattr(profiling_utils, "get_argyll_bin_path", lambda: str(bins))
    # Copy the unchanged example into an isolated folder so its default output
    # paths cannot overwrite existing examples/output results.
    script = tmp_path / "sample_api_usage.py"
    shutil.copy2(ROOT / "examples/sample_api_usage.py", script)
    for image in (ROOT / "examples").glob("sample_*.tiff"):
        shutil.copy2(image, tmp_path / image.name)
    spec = importlib.util.spec_from_file_location("argyll_api_example", script)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    example.main()
    profiles = list((tmp_path / "output").glob("**/*.icc"))
    reports = list((tmp_path / "output").glob("**/*.pdf"))
    assert len(profiles) == 2 and len(reports) == 4
    for profile in profiles:
        data = profile.read_bytes()
        assert data[36:40] == b"acsp" and len(data) == struct.unpack_from(">I", data)[0]
        assert data[12:20] == b"scnrRGB "
    for report in reports:
        assert report.stat().st_size > 1000 and report.read_bytes().startswith(b"%PDF")
