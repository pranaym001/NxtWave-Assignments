from __future__ import annotations

import json

from hwqa.parsers import (
    parse_dmidecode_memory,
    parse_free_bytes,
    parse_lsblk_json,
    parse_lscpu_json,
    parse_lscpu_text,
    parse_lspci_vmm,
    parse_proc_cpuinfo,
    parse_proc_meminfo,
    parse_sysfs_battery,
)


def test_parse_dmidecode_memory_16gb_in_1_of_2_slots_64gb_max() -> None:
    raw = """
Handle 0x0010, DMI type 16, 23 bytes
Physical Memory Array
\tLocation: System Board Or Motherboard
\tUse: System Memory
\tMaximum Capacity: 64 GB
\tNumber Of Devices: 2

Handle 0x0011, DMI type 17, 92 bytes
Memory Device
\tSize: 16384 MB
\tForm Factor: SODIMM
\tLocator: ChannelA-DIMM0
\tType: DDR4
\tSpeed: 3200 MT/s
\tConfigured Memory Speed: 3200 MT/s

Handle 0x0012, DMI type 17, 92 bytes
Memory Device
\tSize: No Module Installed
\tLocator: ChannelB-DIMM0
\tType: Unknown
"""
    mem = parse_dmidecode_memory(raw)
    assert mem.installed_physical_gb == 16.0
    assert mem.slots_total == 2
    assert mem.slots_used == 1
    assert mem.slots_free == 1
    assert mem.max_capacity_gb == 64.0
    assert mem.per_slot_max_gb == 32.0
    assert mem.upgrade_headroom_gb == 48.0
    assert mem.max_addable_stick_gb == 32.0


def test_parse_lscpu_variants_and_cpuinfo_fallback() -> None:
    lscpu_json = json.dumps(
        {
            "lscpu": [
                {"field": "Architecture:", "data": "x86_64"},
                {"field": "CPU(s):", "data": "12"},
                {"field": "Core(s) per socket:", "data": "6"},
                {"field": "Socket(s):", "data": "1"},
                {"field": "Model name:", "data": "Intel Core i5-1240P"},
                {"field": "Virtualization:", "data": "VT-x"},
            ]
        }
    )
    c1 = parse_lscpu_json(lscpu_json)
    assert c1.physical_cores == 6
    assert c1.logical_threads == 12
    assert c1.virtualization == "VT-x"

    c2 = parse_lscpu_text("Architecture: aarch64\nCPU(s): 8\nCore(s) per socket: 8\nSocket(s): 1\nModel name: Apple M2\n")
    assert c2.architecture == "aarch64"
    assert c2.physical_cores == 8

    cpuinfo = """processor\t: 0
vendor_id\t: AuthenticAMD
model name\t: AMD Ryzen 7 7840U
physical id\t: 0
core id\t\t: 0
cpu MHz\t\t: 2200.000
flags\t\t: fpu vme svm avx2

processor\t: 1
vendor_id\t: AuthenticAMD
model name\t: AMD Ryzen 7 7840U
physical id\t: 0
core id\t\t: 1
cpu MHz\t\t: 2400.000
flags\t\t: fpu vme svm avx2
"""
    c3 = parse_proc_cpuinfo(cpuinfo)
    assert c3.physical_cores == 2
    assert c3.logical_threads == 2
    assert c3.virtualization == "AMD-V"
    assert c3.base_mhz == 2300.0


def test_parse_lsblk_handles_boolean_and_string_rota() -> None:
    payload = json.dumps(
        {
            "blockdevices": [
                {"name": "loop0", "type": "loop", "size": 1048576, "rota": False},
                {"name": "nvme0n1", "type": "disk", "size": 512110190592, "rota": False, "tran": "nvme", "model": "WD Black"},
                {"name": "sdb", "type": "disk", "size": 2000398934016, "rota": "1", "tran": "sata", "model": "Seagate HDD"},
            ]
        }
    )
    st = parse_lsblk_json(payload)
    assert st.has_nvme is True
    assert len(st.devices) == 2
    assert st.devices[0].drive_kind == "nvme_ssd"
    assert st.devices[1].drive_kind == "hdd"
    assert st.devices[1].rotational is True


def test_parse_meminfo_and_free_and_battery_and_lspci() -> None:
    m1 = parse_proc_meminfo("MemTotal:       16777216 kB\nMemAvailable:    8388608 kB\nSwapTotal: 0 kB\n")
    assert m1.total_gib == 16.0
    assert m1.available_gib == 8.0
    assert m1.used_gib == 8.0

    m2 = parse_free_bytes("               total        used        free      shared  buff/cache   available\nMem:     17179869184  6442450944  4294967296   100000000  6442450944 10737418240\n")
    assert m2.total_gib == 16.0
    assert m2.available_gib == 10.0

    gfx = parse_lspci_vmm(
        "Slot:\t00:02.0\nClass:\tVGA compatible controller [0300]\nVendor:\tIntel Corporation [8086]\nDevice:\tUHD Graphics [9a49]\nDriver:\ti915\n"
    )
    assert len(gfx.gpus) == 1
    assert gfx.gpus[0].is_integrated is True
    assert gfx.gpus[0].driver == "i915"

    bat = parse_sysfs_battery(
        {"BAT0": {"status": "Charging", "capacity": "82", "energy_full": "45000000", "energy_full_design": "50000000", "cycle_count": "120"}}
    )
    assert bat.present is True
    assert bat.batteries[0].health_pct == 90.0
    assert bat.batteries[0].cycle_count == 120
