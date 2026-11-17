"""Independent Argus controls and reversible IMX708 ISP comparison settings."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
from collections.abc import Iterator


ISP_MODULES = ("black-level", "awb", "ccm", "lsc")
_LSC_SWITCHES = ("ap15Function.lensShading", "lensShading.correction_type.enableLSC")
PROCESSING_MODES = {"off": 0, "fast": 1, "high-quality": 2}
WHITE_BALANCE_MODES = {
    "off": 0, "auto": 1, "incandescent": 2, "fluorescent": 3,
    "warm-fluorescent": 4, "daylight": 5, "cloudy-daylight": 6,
    "twilight": 7, "shade": 8,
}


@dataclass(frozen=True, slots=True)
class ArgusControls:
    """None leaves the installed plugin default; strengths use -1 or [0, 1]."""

    white_balance: str | None = None
    denoise: str | None = None
    denoise_strength: float | None = None
    edge_enhancement: str | None = None
    edge_enhancement_strength: float | None = None

    def __post_init__(self) -> None:
        for name, modes in (("white_balance", WHITE_BALANCE_MODES),
                            ("denoise", PROCESSING_MODES),
                            ("edge_enhancement", PROCESSING_MODES)):
            value = getattr(self, name)
            if value is not None and value not in modes:
                raise ValueError(f"{name} must be one of {tuple(modes)}, got {value!r}")
        for name in ("denoise_strength", "edge_enhancement_strength"):
            value = getattr(self, name)
            if value is not None and not (value == -1 or 0 <= value <= 1):
                raise ValueError(f"{name} must be -1 or in [0, 1], got {value}")

    def properties(self) -> list[str]:
        values = (
            ("wbmode", None if self.white_balance is None else WHITE_BALANCE_MODES[self.white_balance]),
            ("tnr-mode", None if self.denoise is None else PROCESSING_MODES[self.denoise]),
            ("tnr-strength", self.denoise_strength),
            ("ee-mode", None if self.edge_enhancement is None else PROCESSING_MODES[self.edge_enhancement]),
            ("ee-strength", self.edge_enhancement_strength),
        )
        return [f"{name}={value}" for name, value in values if value is not None]


def _isp_group(line: str) -> str | None:
    for group, prefixes in (
        ("black-level", ("opticalBlack.",)),
        ("awb", ("awb.",)),
        ("ccm", ("colorCorrection.srgbMatrix[",)),
        ("lsc", ("ap15Function.lensShading", "lensShading.")),
    ):
        if line.lstrip().startswith(prefixes):
            return group
    return None


def render_isp(
    template: str,
    modules: frozenset[str],
    *,
    previous: str = "",
    lsc_strength: float | None = None,
    black_level_dn: int | None = None,
) -> str:
    """Select real ISP stages; AWB omission restores vendor tuning, not AWB off.

    The repository ISP remains the coefficient authority. Unknown installed
    assignments survive. Disabled black level uses zero, CCM uses identity and
    LSC switches follow module selection independently of the template defaults.
    """
    if modules.difference(ISP_MODULES):
        raise ValueError(f"Unknown ISP modules: {sorted(modules.difference(ISP_MODULES))}")
    if lsc_strength is not None:
        if "lsc" not in modules or not math.isfinite(lsc_strength) or lsc_strength < 0:
            raise ValueError(f"lsc_strength requires lsc and a finite nonnegative value, got {lsc_strength}")
    if black_level_dn is not None:
        if "black-level" not in modules or not 0 <= black_level_dn <= 1023:
            raise ValueError(f"black_level_dn requires black-level and RAW10 [0, 1023], got {black_level_dn}")
    lines = ["# Temporary far-camera ISP: " + ", ".join(sorted(modules))]
    lines.extend(line for line in previous.splitlines()
                 if line.strip() and not line.lstrip().startswith("#") and _isp_group(line) is None)
    groups = {group: [] for group in ISP_MODULES}
    for line in template.splitlines():
        group = _isp_group(line)
        if group is not None:
            groups[group].append(line)
    for group in ISP_MODULES:
        if not groups[group]:
            raise ValueError(f"ISP template has no {group} assignments")
        if group == "awb" and group not in modules:
            continue
        if group == "lsc" and group not in modules:
            lines.extend(f"{key} = FALSE;" for key in _LSC_SWITCHES)
            continue
        if group == "ccm" and group not in modules:
            lines.extend(f"colorCorrection.srgbMatrix[{row}] = "
                         + "{" + ", ".join("1.0" if row == col else "0.0" for col in range(3)) + "};"
                         for row in range(3))
            continue
        for line in groups[group]:
            if group == "lsc" and (key := line.partition("=")[0].strip()) in _LSC_SWITCHES:
                lines.append(f"{key} = TRUE;")
                continue
            if group == "black-level" and (group not in modules or black_level_dn is not None):
                value = 0 if group not in modules else black_level_dn
                replacement = f"{value / 1023:.8f}" if ".float." in line else str(value)
                line = re.sub(r"=\s*[^;]+;", f"= {replacement};", line)
            if group == "lsc" and lsc_strength is not None and ".controlPoint" in line:
                reference = re.search(r"# Gains are 1 \+ ([\d.]+) \*", template)
                if reference is None:
                    raise ValueError("ISP template is missing the reference LSC strength")
                gain = float(line.split("=", 1)[1].strip(" ;"))
                gain = 1 + lsc_strength / float(reference[1]) * (gain - 1)
                line = re.sub(r"=\s*[^;]+;", f"= {gain:.4f};", line)
            lines.append(line)
    return "\n".join(lines) + "\n"


def _run_privileged(command: list[str]) -> None:
    prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
    subprocess.run(prefix + command, check=True, timeout=30)


@contextmanager
def temporary_isp(path: Path, content: str | None, session_dir: Path) -> Iterator[None]:
    """Install before capture; restore bytes/ownership/mode even on start failure.

    Restarting nvargus-daemon affects all cameras: other capture clients must be
    stopped before entering. Backups remain in session_dir after exit or a kill.
    """
    if content is None:
        yield
        return
    digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"rescue-far-isp-{digest}.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = path.read_bytes() if path.exists() else None
        info = path.stat() if original is not None else None
        uid, gid, mode = (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) if info else (0, 0, 0o664)
        backup = session_dir / "isp.original"
        if original is not None:
            backup.write_bytes(original)
        (session_dir / "isp.restore.json").write_text(json.dumps({
            "path": str(path), "original_exists": original is not None,
            "uid": uid, "gid": gid, "mode": oct(mode),
        }, indent=2) + "\n")
        candidate = session_dir / "isp.effective"
        candidate.write_text(content)

        def install(source: Path) -> None:
            _run_privileged(["install", "-o", str(uid), "-g", str(gid), "-m", f"{mode:o}", str(source), str(path)])

        try:
            install(candidate)
            _run_privileged(["systemctl", "restart", "nvargus-daemon"])
            yield
        finally:
            if original is None:
                _run_privileged(["rm", "-f", "--", str(path)])
            else:
                install(backup)
            _run_privileged(["systemctl", "restart", "nvargus-daemon"])
