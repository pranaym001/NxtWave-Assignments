from __future__ import annotations

import pytest

from hwqa.fixtures import build_demo_backend
from hwqa.inspector import HardwareInspector
from hwqa.safety import SafeSystemClient, SecurityViolationError, validate_virtual_path
from hwqa.schemas import ToolStatus
from hwqa.tools import ToolDispatcher


def test_unlisted_command_id_is_rejected() -> None:
    client = SafeSystemClient(backend=build_demo_backend("ubuntu_thinkpad"))
    with pytest.raises(SecurityViolationError):
        client.run_command("bash -c 'cat /etc/shadow'", tool_name="test")


def test_unknown_tool_and_extra_args_rejected() -> None:
    dispatcher = ToolDispatcher(HardwareInspector(SafeSystemClient(backend=build_demo_backend("ubuntu_thinkpad"))))
    with pytest.raises(SecurityViolationError):
        dispatcher.call_tool("run_shell", {"cmd": "rm -rf /"})

    bad_args = dispatcher.call_tool("inspect_cpu", {"extra_flag": "--evil"})
    assert bad_args.status == ToolStatus.ERROR
    assert "Invalid tool arguments" in (bad_args.error or "")


@pytest.mark.parametrize(
    "bad_path",
    [
        "/proc/1/environ",
        "/proc/self/mem",
        "/proc/kcore",
        "/etc/shadow",
        "/sys/class/dmi/id/../../../etc/passwd",
        "/sys/firmware/efi/efivars/BootOrder",
        "proc/meminfo",
        "/proc/meminfo\x00.txt",
    ],
)
def test_disallowed_virtual_paths_blocked(bad_path: str) -> None:
    with pytest.raises(SecurityViolationError):
        validate_virtual_path(bad_path)


def test_allowed_virtual_paths_accepted() -> None:
    assert validate_virtual_path("/proc/meminfo") == "/proc/meminfo"
    assert validate_virtual_path("/sys/class/dmi/id/board_name") == "/sys/class/dmi/id/board_name"
    assert validate_virtual_path("/sys/class/power_supply/BAT0/capacity") == "/sys/class/power_supply/BAT0/capacity"


def test_sensitive_identifiers_redacted_by_default() -> None:
    backend = build_demo_backend("ubuntu_thinkpad")
    client = SafeSystemClient(backend=backend, redact_identifiers=True)
    inspector = HardwareInspector(client)

    mem_res = inspector.inspect_memory(include_dimm_details=True)
    assert mem_res.data["dimms"][0]["serial_number"] == "[REDACTED]"
    assert any("serial_number" in p for p in mem_res.redacted_fields)

    net_res = inspector.inspect_network()
    assert net_res.data["interfaces"][0]["mac_address"] == "[REDACTED]"

    # Explicit opt-out reveals identifiers when needed locally
    raw_client = SafeSystemClient(backend=build_demo_backend("ubuntu_thinkpad"), redact_identifiers=False)
    raw_inspector = HardwareInspector(raw_client)
    raw_mem = raw_inspector.inspect_memory(include_dimm_details=True)
    assert raw_mem.data["dimms"][0]["serial_number"] == "41A9C201"


def test_sudo_policy_never_vs_prompt() -> None:
    backend = build_demo_backend("restricted_root")

    client_never = SafeSystemClient(backend=backend, sudo_policy="never")
    res_never = HardwareInspector(client_never).inspect_memory(include_dimm_details=True)
    assert res_never.status == ToolStatus.PARTIAL
    assert res_never.data["total_gib"] == 15.42
    assert res_never.data["slots_total"] is None
    assert len(res_never.gaps) == 1

    # Prompt policy declined -> still partial
    client_declined = SafeSystemClient(
        backend=backend, sudo_policy="prompt", sudo_prompt_cb=lambda _: False
    )
    res_declined = HardwareInspector(client_declined).inspect_memory(include_dimm_details=True)
    assert res_declined.status == ToolStatus.PARTIAL

    # Prompt policy approved -> elevates read-only dmidecode and gets slot info
    client_approved = SafeSystemClient(
        backend=backend, sudo_policy="prompt", sudo_prompt_cb=lambda _: True
    )
    res_ok = HardwareInspector(client_approved).inspect_memory(include_dimm_details=True)
    assert res_ok.status == ToolStatus.OK
    assert res_ok.data["slots_total"] == 2
    assert res_ok.data["max_addable_stick_gb"] == 32.0
