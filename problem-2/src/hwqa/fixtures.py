from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from hwqa.config import SudoPolicy
from hwqa.safety import AllowlistedCommand, CommandOutcome, validate_virtual_path
from hwqa.schemas import ToolStatus

DEMO_PROFILES = ("ubuntu_thinkpad", "restricted_root", "minimal_distro")


@dataclass
class FixtureLinuxBackend:
    """In-memory Linux command/sysfs/procfs backend for demos and tests."""

    commands: dict[str, CommandOutcome] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    dirs: dict[str, list[str]] = field(default_factory=dict)

    @property
    def is_linux_compatible(self) -> bool:
        return True

    def run_allowlisted(
        self,
        spec: AllowlistedCommand,
        *,
        sudo_policy: SudoPolicy,
        timeout_sec: float,
        max_output_bytes: int,
        sudo_prompt_cb: Callable[[str], bool] | None,
    ) -> CommandOutcome:
        outcome = self.commands.get(spec.command_id)
        if outcome is None:
            return CommandOutcome(
                command_id=spec.command_id,
                command_str=spec.display_command,
                status=ToolStatus.TOOL_MISSING,
                error=f"Binary '{spec.binary}' not present in fixture profile.",
            )

        if (
            outcome.status == ToolStatus.PERMISSION_DENIED
            and spec.may_need_root
            and sudo_policy == "prompt"
            and sudo_prompt_cb is not None
            and sudo_prompt_cb(spec.display_command)
        ):
            elevated = self.commands.get(f"{spec.command_id}__sudo")
            if elevated is not None:
                return elevated

        return outcome

    def read_virtual_file(self, posix_path: str, max_bytes: int) -> tuple[ToolStatus, str, str]:
        normalized = validate_virtual_path(posix_path)
        if normalized not in self.files:
            return ToolStatus.TOOL_MISSING, "", f"Virtual path not found: {normalized}"
        return ToolStatus.OK, self.files[normalized][:max_bytes], ""

    def list_virtual_dir(self, posix_dir: str) -> list[str]:
        return sorted(self.dirs.get(posix_dir.rstrip("/"), []))


_DMIDECODE_MEM_16_OF_64 = """# dmidecode 3.5
Getting SMBIOS data from sysfs.
SMBIOS 3.5.0 present.

Handle 0x0018, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tError Correction Type: None
\tMaximum Capacity: 64 GB
\tError Information Handle: Not Provided
\tNumber Of Devices: 2

Handle 0x0019, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0018
\tTotal Width: 64 bits
\tData Width: 64 bits
\tSize: 16 GB
\tForm Factor: SODIMM
\tSet: None
\tLocator: DIMM A
\tBank Locator: BANK 0
\tType: DDR5
\tType Detail: Synchronous
\tSpeed: 5600 MT/s
\tManufacturer: SK Hynix
\tSerial Number: 41A9C201
\tConfigured Memory Speed: 5200 MT/s

Handle 0x001A, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x0018
\tTotal Width: Unknown
\tData Width: Unknown
\tSize: No Module Installed
\tForm Factor: Unknown
\tLocator: DIMM B
\tBank Locator: BANK 1
\tType: Unknown
\tSpeed: Unknown
"""

_LSCPU_JSON = json.dumps(
    {
        "lscpu": [
            {"field": "Architecture:", "data": "x86_64"},
            {"field": "CPU(s):", "data": "16"},
            {"field": "Thread(s) per core:", "data": "2"},
            {"field": "Core(s) per socket:", "data": "8"},
            {"field": "Socket(s):", "data": "1"},
            {"field": "Vendor ID:", "data": "GenuineIntel"},
            {"field": "Model name:", "data": "13th Gen Intel(R) Core(TM) i7-13700H"},
            {"field": "CPU MHz:", "data": "2400.000"},
            {"field": "CPU max MHz:", "data": "5000.0000"},
            {"field": "Virtualization:", "data": "VT-x"},
            {"field": "L1d cache:", "data": "352 KiB"},
            {"field": "L2 cache:", "data": "11.5 MiB"},
            {"field": "L3 cache:", "data": "24 MiB"},
        ]
    }
)

_LSCPU_TEXT = """Architecture:            x86_64
CPU(s):                  8
Thread(s) per core:      2
Core(s) per socket:      4
Socket(s):               1
Vendor ID:               AuthenticAMD
Model name:              AMD Ryzen 5 5500U with Radeon Graphics
CPU MHz:                 2100.000
CPU max MHz:             4000.0000
Virtualization:          AMD-V
L3 cache:                8 MiB
"""

_LSBLK_JSON = json.dumps(
    {
        "blockdevices": [
            {
                "name": "nvme0n1",
                "kname": "nvme0n1",
                "type": "disk",
                "size": 1024209543168,
                "rota": False,
                "tran": "nvme",
                "model": "Samsung SSD 980 PRO 1TB",
                "serial": "S5GXNX0R812345",
                "mountpoints": [None],
                "rm": False,
                "children": [
                    {
                        "name": "nvme0n1p1",
                        "size": 536870912,
                        "fstype": "vfat",
                        "mountpoints": ["/boot/efi"],
                    },
                    {
                        "name": "nvme0n1p2",
                        "size": 1023671623680,
                        "fstype": "ext4",
                        "mountpoints": ["/"],
                    },
                ],
            }
        ]
    }
)

_LSBLK_OLD_STRINGS = json.dumps(
    {
        "blockdevices": [
            {
                "name": "sda",
                "type": "disk",
                "size": 512110190592,
                "rota": "0",
                "model": "Crucial_CT500MX500SSD1",
                "mountpoint": None,
                "children": [
                    {
                        "name": "sda1",
                        "size": 512109142016,
                        "fstype": "ext4",
                        "mountpoint": "/",
                    }
                ],
            }
        ]
    }
)

_LSPCI_VMM = """Slot:\t00:02.0
Class:\tVGA compatible controller [0300]
Vendor:\tIntel Corporation [8086]
Device:\tRaptor Lake-P [Iris Xe Graphics] [a7a0]
Driver:\ti915
Module:\ti915

Slot:\t01:00.0
Class:\t3D controller [0302]
Vendor:\tNVIDIA Corporation [10de]
Device:\tAD107M [GeForce RTX 4060 Max-Q / Mobile] [28e0]
Driver:\tnvidia
Module:\tnvidia
"""

_MEMINFO_16G = """MemTotal:       16164864 kB
MemFree:         4812300 kB
MemAvailable:    9542016 kB
Buffers:          312000 kB
Cached:          4120000 kB
SwapTotal:       2097148 kB
SwapFree:        2097148 kB
"""


def build_demo_backend(profile: str) -> FixtureLinuxBackend:
    if profile not in DEMO_PROFILES:
        raise ValueError(f"Unknown demo profile '{profile}'. Choose from: {', '.join(DEMO_PROFILES)}")

    base_files = {
        "/proc/meminfo": _MEMINFO_16G,
        "/etc/os-release": 'PRETTY_NAME="Ubuntu 24.04.1 LTS"\nID=ubuntu\n',
        "/sys/class/dmi/id/sys_vendor": "LENOVO\n",
        "/sys/class/dmi/id/product_name": "21K5000BUS\n",
        "/sys/class/dmi/id/product_version": "ThinkPad P16s Gen 2\n",
        "/sys/class/dmi/id/board_vendor": "LENOVO\n",
        "/sys/class/dmi/id/board_name": "21K5000BUS\n",
        "/sys/class/dmi/id/bios_version": "N3YET61W (1.26 )\n",
        "/sys/class/dmi/id/bios_date": "08/14/2024\n",
        "/sys/class/power_supply/BAT0/status": "Discharging\n",
        "/sys/class/power_supply/BAT0/capacity": "78\n",
        "/sys/class/power_supply/BAT0/cycle_count": "64\n",
        "/sys/class/power_supply/BAT0/technology": "Li-poly\n",
        "/sys/class/power_supply/BAT0/manufacturer": "SMP\n",
        "/sys/class/power_supply/BAT0/energy_full": "50200000\n",
        "/sys/class/power_supply/BAT0/energy_full_design": "52500000\n",
        "/sys/class/net/wlp0s20f3/operstate": "up\n",
        "/sys/class/net/wlp0s20f3/address": "a4:b1:c2:d3:e4:f5\n",
        "/sys/class/net/wlp0s20f3/device/uevent": "DRIVER=iwlwifi\n",
        "/sys/class/net/enp0s31f6/operstate": "down\n",
        "/sys/class/net/enp0s31f6/speed": "1000\n",
        "/sys/class/net/enp0s31f6/address": "a4:b1:c2:d3:e4:f6\n",
        "/sys/class/net/enp0s31f6/device/uevent": "DRIVER=e1000e\n",
        "/sys/class/thermal/thermal_zone0/type": "x86_pkg_temp\n",
        "/sys/class/thermal/thermal_zone0/temp": "49000\n",
    }
    base_dirs = {
        "/sys/class/power_supply": ["AC", "BAT0"],
        "/sys/class/net": ["enp0s31f6", "lo", "wlp0s20f3"],
        "/sys/class/thermal": ["thermal_zone0"],
    }

    if profile == "ubuntu_thinkpad":
        return FixtureLinuxBackend(
            commands={
                "lscpu_json": CommandOutcome(
                    command_id="lscpu_json",
                    command_str="lscpu -J",
                    status=ToolStatus.OK,
                    stdout=_LSCPU_JSON,
                    exit_code=0,
                    duration_ms=4.2,
                ),
                "dmidecode_memory": CommandOutcome(
                    command_id="dmidecode_memory",
                    command_str="dmidecode -t memory",
                    status=ToolStatus.OK,
                    stdout=_DMIDECODE_MEM_16_OF_64,
                    exit_code=0,
                    duration_ms=6.5,
                ),
                "lsblk_json": CommandOutcome(
                    command_id="lsblk_json",
                    command_str="lsblk -J -b -o NAME,KNAME,TYPE,SIZE,ROTA,TRAN,MODEL,SERIAL,MOUNTPOINTS,RM",
                    status=ToolStatus.OK,
                    stdout=_LSBLK_JSON,
                    exit_code=0,
                    duration_ms=5.1,
                ),
                "lspci_vmm": CommandOutcome(
                    command_id="lspci_vmm",
                    command_str="lspci -vmm -nn -k",
                    status=ToolStatus.OK,
                    stdout=_LSPCI_VMM,
                    exit_code=0,
                    duration_ms=3.8,
                ),
                "nvidia_smi_query": CommandOutcome(
                    command_id="nvidia_smi_query",
                    command_str="nvidia-smi --query-gpu=...",
                    status=ToolStatus.OK,
                    stdout="NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 550.90.07, 00000000:01:00.0\n",
                    exit_code=0,
                    duration_ms=18.0,
                ),
                "uname_all": CommandOutcome(
                    command_id="uname_all",
                    command_str="uname -s -r -m",
                    status=ToolStatus.OK,
                    stdout="Linux 6.8.0-45-generic x86_64\n",
                    exit_code=0,
                    duration_ms=1.1,
                ),
            },
            files=base_files,
            dirs=base_dirs,
        )

    if profile == "restricted_root":
        # Same hardware, but unprivileged user cannot read dmidecode and nvidia-smi is absent
        be = build_demo_backend("ubuntu_thinkpad")
        be.commands["dmidecode_memory"] = CommandOutcome(
            command_id="dmidecode_memory",
            command_str="dmidecode -t memory",
            status=ToolStatus.PERMISSION_DENIED,
            stderr="/dev/mem: Permission denied\n",
            exit_code=1,
            duration_ms=2.4,
            error="/dev/mem: Permission denied",
        )
        be.commands["dmidecode_memory__sudo"] = CommandOutcome(
            command_id="dmidecode_memory",
            command_str="dmidecode -t memory",
            status=ToolStatus.OK,
            stdout=_DMIDECODE_MEM_16_OF_64,
            exit_code=0,
            used_sudo=True,
            duration_ms=8.1,
        )
        be.commands.pop("nvidia_smi_query", None)
        return be

    # minimal_distro: no lscpu -J, no lspci, no dmidecode, older lsblk with string flags
    files = dict(base_files)
    files["/etc/os-release"] = 'PRETTY_NAME="Alpine Linux v3.20"\nID=alpine\n'
    files["/sys/bus/pci/devices/0000:00:02.0/class"] = "0x030000\n"
    files["/sys/bus/pci/devices/0000:00:02.0/vendor"] = "0x8086\n"
    files["/sys/bus/pci/devices/0000:00:02.0/device"] = "0x9a49\n"
    files["/sys/bus/pci/devices/0000:00:02.0/uevent"] = "DRIVER=i915\nPCI_ID=8086:9A49\n"
    dirs = dict(base_dirs)
    dirs["/sys/bus/pci/devices"] = ["0000:00:02.0"]

    return FixtureLinuxBackend(
        commands={
            "lscpu_json": CommandOutcome(
                command_id="lscpu_json",
                command_str="lscpu -J",
                status=ToolStatus.ERROR,
                stderr="lscpu: invalid option -- 'J'\n",
                exit_code=1,
                duration_ms=1.5,
                error="lscpu: invalid option -- 'J'",
            ),
            "lscpu_text": CommandOutcome(
                command_id="lscpu_text",
                command_str="lscpu",
                status=ToolStatus.OK,
                stdout=_LSCPU_TEXT,
                exit_code=0,
                duration_ms=2.1,
            ),
            "lsblk_json": CommandOutcome(
                command_id="lsblk_json",
                command_str="lsblk -J -b ...",
                status=ToolStatus.ERROR,
                stderr="lsblk: unknown column: TRAN\n",
                exit_code=1,
                duration_ms=1.7,
                error="lsblk: unknown column: TRAN",
            ),
            "lsblk_basic": CommandOutcome(
                command_id="lsblk_basic",
                command_str="lsblk -J -b -o NAME,TYPE,SIZE,ROTA,MODEL,MOUNTPOINT",
                status=ToolStatus.OK,
                stdout=_LSBLK_OLD_STRINGS,
                exit_code=0,
                duration_ms=3.0,
            ),
            "uname_all": CommandOutcome(
                command_id="uname_all",
                command_str="uname -s -r -m",
                status=ToolStatus.OK,
                stdout="Linux 6.6.32-0-lts x86_64\n",
                exit_code=0,
                duration_ms=1.0,
            ),
        },
        files=files,
        dirs=dirs,
    )
