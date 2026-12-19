"""ArgyllCMS 3.5.0 selection and checks of the bundled upstream executables."""

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import zipfile

import pytest

from arte_profiler import profiling_utils

TOOLS = Path(__file__).resolve().parents[1] / "src/arte_profiler/tools"
BUNDLE = TOOLS / "argyllcms_v3.5.0"


@pytest.mark.parametrize("system,machine,translated,relative", [
    ("Darwin", "arm64", None, "macos/arm64/bin"),
    ("Darwin", "aarch64", None, "macos/arm64/bin"),
    ("Darwin", "x86_64", "0", "macos/bin"),
    ("Darwin", "x86_64", "1", "macos/arm64/bin"),
    ("Darwin", "amd64", "missing", "macos/bin"),
    ("Windows", "AMD64", None, "windows/bin"),
    ("Linux", "x86_64", None, "linux/bin"),
])
def test_platform_selection(monkeypatch, system, machine, translated, relative):
    monkeypatch.setattr(profiling_utils.platform, "system", lambda: system)
    monkeypatch.setattr(profiling_utils.platform, "machine", lambda: machine)

    def probe(argv, **kwargs):
        assert translated is not None, "Native ARM and non-Mac hosts need no Rosetta probe"
        assert argv == ["/usr/sbin/sysctl", "-in", "sysctl.proc_translated"]
        return subprocess.CompletedProcess(argv, 1 if translated == "missing" else 0,
                                           stdout=translated, stderr="")

    monkeypatch.setattr(profiling_utils.subprocess, "run", probe)
    assert Path(profiling_utils.get_argyll_bin_path()) == BUNDLE / relative


@pytest.mark.parametrize("error", [OSError("unavailable"), subprocess.TimeoutExpired("sysctl", 5)])
def test_intel_fallback_if_rosetta_probe_is_unavailable(monkeypatch, error):
    monkeypatch.setattr(profiling_utils.platform, "machine", lambda: "x86_64")

    def probe(*args, **kwargs):
        raise error

    monkeypatch.setattr(profiling_utils.subprocess, "run", probe)
    assert profiling_utils._macos_architecture() == "x86_64"


def test_unknown_mac_architecture_is_reported(monkeypatch):
    monkeypatch.setattr(profiling_utils.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(profiling_utils.platform, "machine", lambda: "ppc")
    with pytest.raises(OSError, match="Unsupported macOS architecture"):
        profiling_utils.get_argyll_bin_path()


def test_unknown_os_is_reported(monkeypatch):
    monkeypatch.setattr(profiling_utils.platform, "system", lambda: "Unknown")
    with pytest.raises(OSError, match="Unsupported platform"):
        profiling_utils.get_argyll_bin_path()


@pytest.mark.parametrize("relative", ["macos", "macos/arm64", "windows", "linux"])
def test_binaries_match_the_declared_platform(relative):
    license_root = BUNDLE / ("macos" if relative == "macos/arm64" else relative)
    assert (license_root / "License.txt").is_file()
    assert "3.5.0" in (license_root / "ReadMe.txt").read_text()
    for name in ("scanin", "colprof", "icclu"):
        suffix = ".exe" if relative == "windows" else ""
        executable = BUNDLE / relative / "bin" / (name + suffix)
        data = executable.read_bytes()
        if relative.startswith("macos"):
            cpu = 0x0100000C if relative.endswith("arm64") else 0x01000007
            assert struct.unpack_from("<II", data) == (0xFEEDFACF, cpu)
        elif relative == "windows":
            assert data[:2] == b"MZ"
            header = struct.unpack_from("<I", data, 0x3C)[0]
            assert data[header:header + 4] == b"PE\0\0"
            assert struct.unpack_from("<H", data, header + 4)[0] == 0x8664
        else:
            assert data[:6] == b"\x7fELF\x02\x01"  # 64-bit, little-endian ELF.
            assert struct.unpack_from("<H", data, 18)[0] == 62  # x86-64.
        if not suffix:
            assert executable.stat().st_mode & 0o111
        assert (b"3.2.0" if name == "icclu" else b"3.5.0") in data


def test_tools_match_recorded_official_downloads():
    manifest = json.loads((BUNDLE / "downloads.json").read_text())
    assert manifest["version"] == "3.5.0"
    assert {item["destination"] for item in manifest["archives"]} == {
        "macos", "macos/arm64", "windows", "linux",
    }
    for item in manifest["archives"]:
        assert item["url"].startswith("https://www.argyllcms.com/Argyll_V3.5.0_")
        for name, checksum in item["tools"].items():
            suffix = ".exe" if item["destination"] == "windows" else ""
            executable = BUNDLE / item["destination"] / "bin" / (name + suffix)
            assert hashlib.sha256(executable.read_bytes()).hexdigest() == checksum


@pytest.mark.skipif(not os.environ.get("ARTE_PROFILER_TEST_WHEEL"), reason="Opt-in built wheel")
def test_wheel_contains_all_four_tool_builds():
    with zipfile.ZipFile(os.environ["ARTE_PROFILER_TEST_WHEEL"]) as archive:
        names = archive.namelist()
        assert not any("argyllcms_v3.3.0/" in name for name in names)
        root = "arte_profiler/tools/argyllcms_v3.5.0/"
        manifest = json.loads(archive.read(root + "downloads.json"))
        for item in manifest["archives"]:
            for name, checksum in item["tools"].items():
                suffix = ".exe" if item["destination"] == "windows" else ""
                member = root + item["destination"] + "/bin/" + name + suffix
                assert hashlib.sha256(archive.read(member)).hexdigest() == checksum
                if not suffix:
                    assert archive.getinfo(member).external_attr >> 16 & 0o111
