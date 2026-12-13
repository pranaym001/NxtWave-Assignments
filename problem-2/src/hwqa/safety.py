from __future__ import annotations

import fnmatch
import os
import posixpath
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from hwqa.config import SudoPolicy
from hwqa.schemas import AuditEntry, ToolStatus

SENSITIVE_KEYS = frozenset(
    {
        "serial",
        "serial_number",
        "product_serial",
        "product_uuid",
        "mac_address",
        "uuid",
    }
)

ALLOWED_PROC_SYS_PATTERNS = (
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/proc/uptime",
    "/proc/version",
    "/etc/os-release",
    "/sys/class/dmi/id/*",
    "/sys/devices/virtual/dmi/id/*",
    "/sys/block/*/queue/rotational",
    "/sys/block/*/size",
    "/sys/block/*/removable",
    "/sys/block/*/device/model",
    "/sys/block/*/device/transport",
    "/sys/class/power_supply/BAT*/*",
    "/sys/class/drm/card*/device/vendor",
    "/sys/class/drm/card*/device/device",
    "/sys/class/drm/card*/device/uevent",
    "/sys/bus/pci/devices/*/vendor",
    "/sys/bus/pci/devices/*/device",
    "/sys/bus/pci/devices/*/class",
    "/sys/bus/pci/devices/*/uevent",
    "/sys/class/net/*/operstate",
    "/sys/class/net/*/speed",
    "/sys/class/net/*/address",
    "/sys/class/net/*/type",
    "/sys/class/net/*/device/uevent",
    "/sys/class/thermal/thermal_zone*/type",
    "/sys/class/thermal/thermal_zone*/temp",
)

DENIED_SUBSTRINGS = ("..", "\x00")
DENIED_SEGMENTS = frozenset(
    {"environ", "mem", "maps", "kcore", "efivars", "shadow", "passwd"}
)

SAFE_PATH_DIRS = ("/usr/sbin", "/usr/bin", "/sbin", "/bin")


class SecurityViolationError(PermissionError):
    """Raised when a caller attempts an unlisted command or disallowed path."""


@dataclass(frozen=True)
class AllowlistedCommand:
    command_id: str
    binary: str
    args: tuple[str, ...]
    may_need_root: bool = False
    description: str = ""

    @property
    def display_command(self) -> str:
        return " ".join((self.binary, *self.args))


COMMAND_ALLOWLIST: dict[str, AllowlistedCommand] = {
    "lscpu_json": AllowlistedCommand(
        command_id="lscpu_json",
        binary="lscpu",
        args=("-J",),
        description="Read CPU topology and cache info in JSON format",
    ),
    "lscpu_text": AllowlistedCommand(
        command_id="lscpu_text",
        binary="lscpu",
        args=(),
        description="Read CPU topology in plain text (fallback for older util-linux)",
    ),
    "lsblk_json": AllowlistedCommand(
        command_id="lsblk_json",
        binary="lsblk",
        args=("-J", "-b", "-o", "NAME,KNAME,TYPE,SIZE,ROTA,TRAN,MODEL,SERIAL,MOUNTPOINTS,RM"),
        description="List block devices and partitions in JSON with byte sizes",
    ),
    "lsblk_basic": AllowlistedCommand(
        command_id="lsblk_basic",
        binary="lsblk",
        args=("-J", "-b", "-o", "NAME,TYPE,SIZE,ROTA,MODEL,MOUNTPOINT"),
        description="List block devices with minimal columns for older lsblk versions",
    ),
    "free_bytes": AllowlistedCommand(
        command_id="free_bytes",
        binary="free",
        args=("-b",),
        description="Read system RAM and swap totals in bytes",
    ),
    "lspci_vmm": AllowlistedCommand(
        command_id="lspci_vmm",
        binary="lspci",
        args=("-vmm", "-nn", "-k"),
        description="Enumerate PCI devices, IDs, and active kernel drivers",
    ),
    "dmidecode_memory": AllowlistedCommand(
        command_id="dmidecode_memory",
        binary="dmidecode",
        args=("-t", "memory"),
        may_need_root=True,
        description="Read SMBIOS physical memory slots and board maximum capacity",
    ),
    "dmidecode_system": AllowlistedCommand(
        command_id="dmidecode_system",
        binary="dmidecode",
        args=("-t", "system,baseboard,bios"),
        may_need_root=True,
        description="Read SMBIOS system, baseboard, and BIOS metadata",
    ),
    "uname_all": AllowlistedCommand(
        command_id="uname_all",
        binary="uname",
        args=("-s", "-r", "-m"),
        description="Read kernel name, release, and machine architecture",
    ),
    "nvidia_smi_query": AllowlistedCommand(
        command_id="nvidia_smi_query",
        binary="nvidia-smi",
        args=(
            "--query-gpu=name,memory.total,driver_version,pci.bus_id",
            "--format=csv,noheader,nounits",
        ),
        description="Read NVIDIA GPU model, VRAM, and driver version",
    ),
}


@dataclass(frozen=True)
class CommandOutcome:
    command_id: str
    command_str: str
    status: ToolStatus
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    used_sudo: bool = False
    duration_ms: float = 0.0
    error: str = ""


class SystemBackend(Protocol):
    """Abstraction over live Linux OS calls and fixture backends for testing."""

    @property
    def is_linux_compatible(self) -> bool: ...

    def run_allowlisted(
        self,
        spec: AllowlistedCommand,
        *,
        sudo_policy: SudoPolicy,
        timeout_sec: float,
        max_output_bytes: int,
        sudo_prompt_cb: Callable[[str], bool] | None,
    ) -> CommandOutcome: ...

    def read_virtual_file(self, posix_path: str, max_bytes: int) -> tuple[ToolStatus, str, str]: ...

    def list_virtual_dir(self, posix_dir: str) -> list[str]: ...


def _is_permission_error(exit_code: int | None, stderr: str) -> bool:
    lowered = stderr.lower()
    if any(
        token in lowered
        for token in (
            "permission denied",
            "must be root",
            "requires root",
            "operation not permitted",
            "are you root",
            "/dev/mem: permission",
            "a password is required",
        )
    ):
        return True
    return exit_code in {1, 2} and "dmidecode" in lowered and "dev/mem" in lowered


def validate_virtual_path(posix_path: str) -> str:
    """Validate that a virtual filesystem path is normalized and explicitly allowlisted."""
    if not posix_path or not posix_path.startswith("/"):
        raise SecurityViolationError(f"Path must be absolute: {posix_path!r}")
    for bad in DENIED_SUBSTRINGS:
        if bad in posix_path:
            raise SecurityViolationError(f"Blocked path segment in {posix_path!r}")

    normalized = posixpath.normpath(posix_path)
    segments = [seg for seg in normalized.split("/") if seg]
    if any(seg in DENIED_SEGMENTS for seg in segments):
        raise SecurityViolationError(f"Blocked sensitive path segment in {posix_path!r}")
    if normalized != posix_path.rstrip("/") or ".." in segments:
        raise SecurityViolationError(f"Path normalization mismatch: {posix_path!r}")

    for pattern in ALLOWED_PROC_SYS_PATTERNS:
        if fnmatch.fnmatchcase(normalized, pattern):
            return normalized

    raise SecurityViolationError(f"Path is not in the read-only allowlist: {posix_path!r}")


class LiveLinuxBackend:
    """Executes strictly allowlisted read-only Linux binaries and reads /proc or /sys."""

    @property
    def is_linux_compatible(self) -> bool:
        return sys.platform.startswith("linux")

    @staticmethod
    def _resolve_binary(binary: str) -> str | None:
        search_path = os.pathsep.join(SAFE_PATH_DIRS)
        found = shutil.which(binary, path=search_path)
        if found:
            return found
        return shutil.which(binary)

    @staticmethod
    def _sanitized_env() -> dict[str, str]:
        return {
            "PATH": os.pathsep.join(SAFE_PATH_DIRS),
            "LC_ALL": "C",
            "LANG": "C",
        }

    def run_allowlisted(
        self,
        spec: AllowlistedCommand,
        *,
        sudo_policy: SudoPolicy,
        timeout_sec: float,
        max_output_bytes: int,
        sudo_prompt_cb: Callable[[str], bool] | None,
    ) -> CommandOutcome:
        if not self.is_linux_compatible:
            return CommandOutcome(
                command_id=spec.command_id,
                command_str=spec.display_command,
                status=ToolStatus.UNSUPPORTED_OS,
                error=f"Live Linux inspection unavailable on platform '{sys.platform}'.",
            )

        resolved = self._resolve_binary(spec.binary)
        if not resolved:
            return CommandOutcome(
                command_id=spec.command_id,
                command_str=spec.display_command,
                status=ToolStatus.TOOL_MISSING,
                error=f"Binary '{spec.binary}' is not installed on this system.",
            )

        argv = [resolved, *spec.args]
        t0 = time.perf_counter()
        outcome = self._exec(spec, argv, timeout_sec, max_output_bytes, used_sudo=False)
        if outcome.status != ToolStatus.PERMISSION_DENIED:
            return outcome

        if not spec.may_need_root or sudo_policy == "never":
            return outcome

        sudo_bin = self._resolve_binary("sudo")
        if not sudo_bin:
            return outcome

        if sudo_policy == "nopasswd_only":
            sudo_argv = [sudo_bin, "-n", resolved, *spec.args]
            return self._exec(spec, sudo_argv, timeout_sec, max_output_bytes, used_sudo=True)

        if sudo_policy == "prompt" and sudo_prompt_cb is not None:
            approved = sudo_prompt_cb(spec.display_command)
            if approved:
                sudo_argv = [sudo_bin, resolved, *spec.args]
                return self._exec(spec, sudo_argv, timeout_sec, max_output_bytes, used_sudo=True)

        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        return CommandOutcome(
            command_id=spec.command_id,
            command_str=spec.display_command,
            status=ToolStatus.PERMISSION_DENIED,
            stderr=outcome.stderr,
            exit_code=outcome.exit_code,
            duration_ms=elapsed,
            error=outcome.error or "Elevated permissions required.",
        )

    @staticmethod
    def _exec(
        spec: AllowlistedCommand,
        argv: list[str],
        timeout_sec: float,
        max_output_bytes: int,
        *,
        used_sudo: bool,
    ) -> CommandOutcome:
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=LiveLinuxBackend._sanitized_env(),
                check=False,
            )
        except subprocess.TimeoutExpired:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            return CommandOutcome(
                command_id=spec.command_id,
                command_str=spec.display_command,
                status=ToolStatus.ERROR,
                used_sudo=used_sudo,
                duration_ms=elapsed,
                error=f"Command timed out after {timeout_sec:.1f}s.",
            )
        except PermissionError as exc:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            return CommandOutcome(
                command_id=spec.command_id,
                command_str=spec.display_command,
                status=ToolStatus.PERMISSION_DENIED,
                used_sudo=used_sudo,
                duration_ms=elapsed,
                error=str(exc),
            )
        except OSError as exc:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            return CommandOutcome(
                command_id=spec.command_id,
                command_str=spec.display_command,
                status=ToolStatus.ERROR,
                used_sudo=used_sudo,
                duration_ms=elapsed,
                error=str(exc),
            )

        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        stdout = (proc.stdout or "")[:max_output_bytes]
        stderr = (proc.stderr or "")[:4096]

        if proc.returncode == 0:
            return CommandOutcome(
                command_id=spec.command_id,
                command_str=spec.display_command,
                status=ToolStatus.OK,
                stdout=stdout,
                stderr=stderr,
                exit_code=0,
                used_sudo=used_sudo,
                duration_ms=elapsed,
            )

        if _is_permission_error(proc.returncode, stderr):
            return CommandOutcome(
                command_id=spec.command_id,
                command_str=spec.display_command,
                status=ToolStatus.PERMISSION_DENIED,
                stdout=stdout,
                stderr=stderr,
                exit_code=proc.returncode,
                used_sudo=used_sudo,
                duration_ms=elapsed,
                error=stderr.strip() or "Root permission required.",
            )

        return CommandOutcome(
            command_id=spec.command_id,
            command_str=spec.display_command,
            status=ToolStatus.ERROR,
            stdout=stdout,
            stderr=stderr,
            exit_code=proc.returncode,
            used_sudo=used_sudo,
            duration_ms=elapsed,
            error=stderr.strip() or f"Exited with code {proc.returncode}",
        )

    def read_virtual_file(self, posix_path: str, max_bytes: int) -> tuple[ToolStatus, str, str]:
        normalized = validate_virtual_path(posix_path)
        if not self.is_linux_compatible:
            return ToolStatus.UNSUPPORTED_OS, "", f"Platform '{sys.platform}' is not Linux."

        target = Path(normalized)
        try:
            resolved = target.resolve(strict=True)
        except FileNotFoundError:
            return ToolStatus.TOOL_MISSING, "", f"Virtual path not found: {normalized}"
        except PermissionError as exc:
            return ToolStatus.PERMISSION_DENIED, "", str(exc)

        resolved_posix = resolved.as_posix()
        allowed_roots = ("/proc/", "/sys/", "/etc/os-release", "/usr/lib/os-release")
        if not (resolved_posix in allowed_roots or resolved_posix.startswith(("/proc/", "/sys/"))):
            raise SecurityViolationError(
                f"Symlink escape blocked: {normalized} -> {resolved_posix}"
            )

        try:
            with resolved.open("r", encoding="utf-8", errors="replace") as fh:
                content = fh.read(max_bytes)
            return ToolStatus.OK, content, ""
        except PermissionError as exc:
            return ToolStatus.PERMISSION_DENIED, "", str(exc)
        except OSError as exc:
            return ToolStatus.ERROR, "", str(exc)

    def list_virtual_dir(self, posix_dir: str) -> list[str]:
        if not self.is_linux_compatible:
            return []
        for bad in DENIED_SUBSTRINGS:
            if bad in posix_dir:
                raise SecurityViolationError(f"Blocked directory path: {posix_dir!r}")
        if not posix_dir.startswith(("/sys/", "/proc/")):
            raise SecurityViolationError(f"Directory outside /sys or /proc: {posix_dir!r}")
        p = Path(posix_dir)
        if not p.is_dir():
            return []
        return sorted(entry.name for entry in p.iterdir())


class SafeSystemClient:
    """Coordinates allowlisted command execution, sysfs reads, redaction, and audit logging."""

    def __init__(
        self,
        backend: SystemBackend | None = None,
        *,
        sudo_policy: SudoPolicy = "nopasswd_only",
        redact_identifiers: bool = True,
        command_timeout_sec: float = 5.0,
        max_output_bytes: int = 262144,
        sudo_prompt_cb: Callable[[str], bool] | None = None,
    ) -> None:
        self.backend = backend or LiveLinuxBackend()
        self.sudo_policy = sudo_policy
        self.redact_identifiers = redact_identifiers
        self.command_timeout_sec = command_timeout_sec
        self.max_output_bytes = max_output_bytes
        self.sudo_prompt_cb = sudo_prompt_cb
        self.audit_log: list[AuditEntry] = []

    def run_command(self, command_id: str, *, tool_name: str) -> CommandOutcome:
        if command_id not in COMMAND_ALLOWLIST:
            raise SecurityViolationError(
                f"Command '{command_id}' is not in the read-only allowlist."
            )
        spec = COMMAND_ALLOWLIST[command_id]
        outcome = self.backend.run_allowlisted(
            spec,
            sudo_policy=self.sudo_policy,
            timeout_sec=self.command_timeout_sec,
            max_output_bytes=self.max_output_bytes,
            sudo_prompt_cb=self.sudo_prompt_cb,
        )
        note = "via sudo" if outcome.used_sudo else (outcome.error if outcome.error else "")
        self.audit_log.append(
            AuditEntry(
                tool_name=tool_name,
                source_kind="command",
                target=spec.display_command,
                status=outcome.status,
                duration_ms=outcome.duration_ms,
                note=note,
            )
        )
        return outcome

    def read_virtual_file(self, posix_path: str, *, tool_name: str) -> tuple[ToolStatus, str, str]:
        normalized = validate_virtual_path(posix_path)
        t0 = time.perf_counter()
        status, content, err = self.backend.read_virtual_file(normalized, self.max_output_bytes)
        duration_ms = round((time.perf_counter() - t0) * 1000, 2)
        kind = "procfs" if normalized.startswith("/proc/") else "sysfs"
        self.audit_log.append(
            AuditEntry(
                tool_name=tool_name,
                source_kind=kind,
                target=normalized,
                status=status,
                duration_ms=duration_ms,
                note=err,
            )
        )
        return status, content, err

    def list_virtual_dir(self, posix_dir: str) -> list[str]:
        return self.backend.list_virtual_dir(posix_dir)

    def redact_dict(self, payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        if not self.redact_identifiers:
            return payload, []
        redacted_paths: list[str] = []
        cleaned = _redact_recursive(payload, prefix="", redacted_paths=redacted_paths)
        return cleaned, redacted_paths


def _redact_recursive(
    obj: Any, *, prefix: str, redacted_paths: list[str]
) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else k
            if k.lower() in SENSITIVE_KEYS and v not in (None, "", "None", "Not Specified"):
                out[k] = "[REDACTED]"
                redacted_paths.append(path)
            else:
                out[k] = _redact_recursive(v, prefix=path, redacted_paths=redacted_paths)
        return out
    if isinstance(obj, list):
        return [
            _redact_recursive(item, prefix=f"{prefix}[]", redacted_paths=redacted_paths)
            for item in obj
        ]
    return obj
