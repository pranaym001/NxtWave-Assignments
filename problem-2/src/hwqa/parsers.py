from __future__ import annotations

import json
import re
from typing import Any

from hwqa.schemas import (
    BatteryInfo,
    BatteryUnit,
    BlockDevice,
    CpuInfo,
    GpuDevice,
    GraphicsInfo,
    MemoryDimm,
    MemoryInfo,
    NetworkInterface,
    PartitionInfo,
    StorageInfo,
    SystemBoardInfo,
    ThermalSensor,
)

_SIZE_UNIT_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(TB|TiB|GB|GiB|MB|MiB|KB|KiB|B)?\s*$", re.I)
_SPEED_RE = re.compile(r"(\d+)\s*(?:MT/s|MHz)", re.I)


def _to_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(val)
    m = re.search(r"\d+", str(val).replace(",", ""))
    return int(m.group(0)) if m else None


def _to_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    m = re.search(r"\d+(?:\.\d+)?", str(val).replace(",", ""))
    return float(m.group(0)) if m else None


def _to_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in {"1", "true", "yes"}:
        return True
    if s in {"0", "false", "no"}:
        return False
    return None


def _parse_size_to_gb(raw: str | None) -> float | None:
    """Parse dmidecode memory sizes (e.g. '16 GB', '16384 MB', '64 GiB') into GB."""
    if not raw:
        return None
    low = raw.strip().lower()
    if any(tok in low for tok in ("no module", "unknown", "not specified", "none")):
        return None
    m = _SIZE_UNIT_RE.match(raw)
    if not m:
        return None
    num = float(m.group(1))
    unit = (m.group(2) or "B").upper()
    if unit in {"TB", "TIB"}:
        return round(num * 1024.0, 2)
    if unit in {"GB", "GIB"}:
        return round(num, 2)
    if unit in {"MB", "MIB"}:
        return round(num / 1024.0, 2)
    if unit in {"KB", "KIB"}:
        return round(num / (1024.0 * 1024.0), 4)
    return round(num / (1024.0**3), 4)


def _flatten_lscpu_nodes(nodes: list[dict[str, Any]], out: dict[str, str]) -> None:
    for item in nodes:
        field = str(item.get("field", "")).rstrip(":").strip()
        data = item.get("data")
        if field and data is not None:
            out[field] = str(data).strip()
        children = item.get("children")
        if isinstance(children, list):
            _flatten_lscpu_nodes(children, out)


def parse_lscpu_json(raw: str) -> CpuInfo:
    payload = json.loads(raw)
    fields: dict[str, str] = {}
    _flatten_lscpu_nodes(payload.get("lscpu", []), fields)
    return _cpu_from_kv(fields)


def parse_lscpu_text(raw: str) -> CpuInfo:
    fields: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        fields[k.strip()] = v.strip()
    return _cpu_from_kv(fields)


def _cpu_from_kv(fields: dict[str, str]) -> CpuInfo:
    sockets = _to_int(fields.get("Socket(s)")) or 1
    cores_per_socket = _to_int(fields.get("Core(s) per socket"))
    physical_cores = cores_per_socket * sockets if cores_per_socket else None
    logical_threads = _to_int(fields.get("CPU(s)"))
    flags_raw = fields.get("Flags", "")
    flags = flags_raw.split() if flags_raw else []
    interesting_flags = [
        f for f in ("vmx", "svm", "avx2", "avx512f", "aes", "sha_ni") if f in flags
    ]
    return CpuInfo(
        vendor=fields.get("Vendor ID"),
        model_name=fields.get("Model name"),
        architecture=fields.get("Architecture"),
        physical_cores=physical_cores,
        logical_threads=logical_threads,
        sockets=sockets,
        base_mhz=_to_float(fields.get("CPU MHz")),
        max_mhz=_to_float(fields.get("CPU max MHz")),
        l1_cache=fields.get("L1d") or fields.get("L1d cache"),
        l2_cache=fields.get("L2") or fields.get("L2 cache"),
        l3_cache=fields.get("L3") or fields.get("L3 cache"),
        virtualization=fields.get("Virtualization"),
        flags_sample=interesting_flags,
    )


def parse_proc_cpuinfo(raw: str) -> CpuInfo:
    """Fallback CPU parser using /proc/cpuinfo when lscpu is unavailable."""
    blocks = [b for b in raw.strip().split("\n\n") if b.strip()]
    if not blocks:
        return CpuInfo()

    logical = len(blocks)
    first: dict[str, str] = {}
    core_ids: set[tuple[str, str]] = set()
    mhz_values: list[float] = []

    for block in blocks:
        kv: dict[str, str] = {}
        for line in block.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = v.strip()
        if not first:
            first = kv
        phys_id = kv.get("physical id", "0")
        core_id = kv.get("core id")
        if core_id is not None:
            core_ids.add((phys_id, core_id))
        mhz = _to_float(kv.get("cpu MHz"))
        if mhz:
            mhz_values.append(mhz)

    flags = first.get("flags", "").split()
    virt = "VT-x" if "vmx" in flags else ("AMD-V" if "svm" in flags else None)
    physical = len(core_ids) if core_ids else _to_int(first.get("cpu cores"))

    return CpuInfo(
        vendor=first.get("vendor_id"),
        model_name=first.get("model name") or first.get("Model"),
        physical_cores=physical,
        logical_threads=logical,
        base_mhz=round(sum(mhz_values) / len(mhz_values), 1) if mhz_values else None,
        virtualization=virt,
        flags_sample=[f for f in ("vmx", "svm", "avx2", "aes") if f in flags],
    )


def parse_proc_meminfo(raw: str) -> MemoryInfo:
    kb_map: dict[str, int] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        k, rest = line.split(":", 1)
        val = _to_int(rest)
        if val is not None:
            kb_map[k.strip()] = val

    def kb_to_gib(key: str) -> float | None:
        if key not in kb_map:
            return None
        return round(kb_map[key] / (1024.0 * 1024.0), 2)

    total_gib = kb_to_gib("MemTotal")
    avail_gib = kb_to_gib("MemAvailable")
    used_gib = (
        round(max(0.0, total_gib - avail_gib), 2)
        if total_gib is not None and avail_gib is not None
        else None
    )
    return MemoryInfo(
        total_gib=total_gib,
        available_gib=avail_gib,
        used_gib=used_gib,
        swap_total_gib=kb_to_gib("SwapTotal"),
        swap_free_gib=kb_to_gib("SwapFree"),
    )


def parse_free_bytes(raw: str) -> MemoryInfo:
    mem_total = mem_avail = mem_used = swap_total = swap_free = None
    for line in raw.splitlines():
        parts = line.split()
        if not parts:
            continue
        label = parts[0].rstrip(":").lower()
        if label == "mem" and len(parts) >= 4:
            mem_total = _to_int(parts[1])
            mem_used = _to_int(parts[2])
            mem_avail = _to_int(parts[-1])
        elif label == "swap" and len(parts) >= 4:
            swap_total = _to_int(parts[1])
            swap_free = _to_int(parts[3])

    def b_to_gib(val: int | None) -> float | None:
        return round(val / (1024.0**3), 2) if val is not None else None

    return MemoryInfo(
        total_gib=b_to_gib(mem_total),
        available_gib=b_to_gib(mem_avail),
        used_gib=b_to_gib(mem_used),
        swap_total_gib=b_to_gib(swap_total),
        swap_free_gib=b_to_gib(swap_free),
    )


def parse_dmidecode_memory(raw: str, base_mem: MemoryInfo | None = None) -> MemoryInfo:
    """Merge SMBIOS memory array and DIMM slot details onto base MemoryInfo."""
    info = base_mem.model_copy(deep=True) if base_mem else MemoryInfo()

    sections = re.split(r"\nHandle\s+0x[0-9A-Fa-f]+.*\n", "\n" + raw)
    dimms: list[MemoryDimm] = []
    max_cap_gb: float | None = None
    declared_slots: int | None = None

    for sec in sections:
        lines = [ln for ln in sec.splitlines() if ln.strip()]
        if not lines:
            continue
        header = lines[0].strip()
        kv: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                kv[k.strip()] = v.strip()

        if header == "Physical Memory Array":
            # Prefer System Memory array if multiple arrays exist
            loc = kv.get("Location", "").lower()
            use = kv.get("Use", "").lower()
            if not loc or "system" in loc or "system" in use:
                cap = _parse_size_to_gb(kv.get("Maximum Capacity"))
                if cap is not None:
                    max_cap_gb = cap
                num_dev = _to_int(kv.get("Number Of Devices"))
                if num_dev is not None:
                    declared_slots = num_dev

        elif header == "Memory Device":
            size_gb = _parse_size_to_gb(kv.get("Size"))
            populated = size_gb is not None and size_gb > 0
            locator = kv.get("Locator") or f"DIMM-{len(dimms)}"

            def _clean(v: str | None) -> str | None:
                if not v or v.lower() in {"unknown", "not specified", "none", "no dimm"}:
                    return None
                return v

            speed_m = _SPEED_RE.search(kv.get("Speed", ""))
            cfg_m = _SPEED_RE.search(kv.get("Configured Memory Speed", ""))
            dimms.append(
                MemoryDimm(
                    locator=locator,
                    bank_locator=_clean(kv.get("Bank Locator")),
                    size_gb=size_gb,
                    populated=populated,
                    mem_type=_clean(kv.get("Type")),
                    speed_mts=int(speed_m.group(1)) if speed_m else None,
                    configured_speed_mts=int(cfg_m.group(1)) if cfg_m else None,
                    form_factor=_clean(kv.get("Form Factor")),
                    manufacturer=_clean(kv.get("Manufacturer")),
                    serial_number=_clean(kv.get("Serial Number")),
                )
            )

    slots_total = len(dimms) if dimms else declared_slots
    slots_used = sum(1 for d in dimms if d.populated) if dimms else None
    slots_free = (
        max(0, slots_total - slots_used)
        if slots_total is not None and slots_used is not None
        else None
    )
    installed_gb = (
        round(sum(d.size_gb for d in dimms if d.populated and d.size_gb), 2)
        if dimms
        else None
    )

    per_slot_max: float | None = None
    if max_cap_gb is not None and slots_total and slots_total > 0:
        per_slot_max = round(max_cap_gb / slots_total, 2)

    headroom: float | None = None
    if max_cap_gb is not None:
        current = installed_gb if installed_gb is not None else info.total_gib
        if current is not None:
            headroom = round(max(0.0, max_cap_gb - current), 2)

    max_addable_stick: float | None = None
    if slots_free is not None:
        if slots_free == 0:
            max_addable_stick = 0.0
        elif headroom is not None and per_slot_max is not None:
            max_addable_stick = round(min(headroom, per_slot_max), 2)
        elif per_slot_max is not None:
            max_addable_stick = per_slot_max

    info.dimms = dimms
    info.installed_physical_gb = installed_gb
    info.slots_total = slots_total
    info.slots_used = slots_used
    info.slots_free = slots_free
    info.max_capacity_gb = max_cap_gb
    info.per_slot_max_gb = per_slot_max
    info.upgrade_headroom_gb = headroom
    info.max_addable_stick_gb = max_addable_stick
    return info


def _classify_drive_kind(
    name: str, transport: str | None, rotational: bool | None, removable: bool | None
) -> str:
    low_name = name.lower()
    tran = (transport or "").lower()
    if tran == "nvme" or low_name.startswith("nvme"):
        return "nvme_ssd"
    if tran == "mmc" or low_name.startswith("mmcblk"):
        return "emmc"
    if removable or tran == "usb":
        return "removable"
    if rotational is True:
        return "hdd"
    if rotational is False:
        return "sata_ssd" if tran in {"sata", "ata", ""} else f"{tran}_ssd"
    return "unknown"


def _extract_mountpoints(node: dict[str, Any]) -> list[str]:
    mps: list[str] = []
    if isinstance(node.get("mountpoints"), list):
        mps = [str(m) for m in node["mountpoints"] if m]
    elif node.get("mountpoint"):
        mps = [str(node["mountpoint"])]
    return mps


def parse_lsblk_json(raw: str, *, include_partitions: bool = True) -> StorageInfo:
    payload = json.loads(raw)
    devices: list[BlockDevice] = []
    total_gb = 0.0
    has_nvme = False

    for node in payload.get("blockdevices", []):
        dev_type = str(node.get("type", "")).lower()
        name = str(node.get("name", ""))
        if dev_type in {"loop", "rom"} or name.startswith("loop"):
            continue
        if dev_type and dev_type != "disk":
            continue

        size_bytes = _to_int(node.get("size"))
        size_gb = round(size_bytes / (1000**3), 2) if size_bytes is not None else None
        # Older util-linux returns "0"/"1" strings instead of booleans for rota/rm
        rotational = _to_bool(node.get("rota"))
        removable = _to_bool(node.get("rm"))
        transport = node.get("tran")
        if not transport and name.startswith("nvme"):
            transport = "nvme"
        elif not transport and name.startswith("mmcblk"):
            transport = "mmc"

        drive_kind = _classify_drive_kind(name, transport, rotational, removable)
        if drive_kind == "nvme_ssd":
            has_nvme = True
        if size_gb is not None and not removable:
            total_gb += size_gb

        partitions: list[PartitionInfo] = []
        if include_partitions:
            for child in node.get("children", []) or []:
                c_bytes = _to_int(child.get("size"))
                c_gb = round(c_bytes / (1000**3), 2) if c_bytes is not None else 0.0
                partitions.append(
                    PartitionInfo(
                        name=str(child.get("name", "")),
                        size_gb=c_gb,
                        fstype=child.get("fstype"),
                        mountpoints=_extract_mountpoints(child),
                    )
                )

        model_raw = node.get("model")
        devices.append(
            BlockDevice(
                name=name,
                model=str(model_raw).strip() if model_raw else None,
                size_bytes=size_bytes,
                size_gb=size_gb,
                transport=str(transport).lower() if transport else None,
                drive_kind=drive_kind,
                rotational=rotational,
                removable=removable,
                serial=str(node["serial"]).strip() if node.get("serial") else None,
                mountpoints=_extract_mountpoints(node),
                partitions=partitions,
            )
        )

    return StorageInfo(
        devices=devices,
        has_nvme=has_nvme,
        total_physical_gb=round(total_gb, 2),
    )


def parse_lspci_vmm(raw: str) -> GraphicsInfo:
    """Parse `lspci -vmm -nn -k` stanzas and extract graphics adapters."""
    gpus: list[GpuDevice] = []
    stanzas = [s for s in raw.strip().split("\n\n") if s.strip()]
    for stanza in stanzas:
        kv: dict[str, str] = {}
        for line in stanza.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = v.strip()

        cls_name = kv.get("Class", "").lower()
        if not any(tag in cls_name for tag in ("vga", "3d controller", "display")):
            continue

        vendor = kv.get("Vendor")
        device = kv.get("Device") or "Unknown GPU"
        driver = kv.get("Driver")
        slot = kv.get("Slot")
        low_dev = f"{vendor or ''} {device}".lower()
        is_integrated = any(
            hint in low_dev
            for hint in ("uhd graphics", "iris", "integrated", "radeon graphics", "apu")
        ) or ("intel" in low_dev and "arc" not in low_dev)
        if "nvidia" in low_dev or "geforce" in low_dev or "rtx" in low_dev or "gtx" in low_dev:
            is_integrated = False

        pci_id_match = re.findall(r"\[([0-9a-fA-F]{4})\]", f"{vendor or ''} {device}")
        pci_ids = ":".join(pci_id_match[-2:]) if len(pci_id_match) >= 2 else None

        gpus.append(
            GpuDevice(
                slot=slot,
                vendor=re.sub(r"\s*\[[0-9a-fA-F]{4}\]", "", vendor).strip() if vendor else None,
                name=re.sub(r"\s*\[[0-9a-fA-F]{4}\]", "", device).strip(),
                driver=driver,
                is_integrated=is_integrated,
                pci_ids=pci_ids,
            )
        )

    return GraphicsInfo(gpus=gpus)


def parse_nvidia_smi_csv(raw: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in raw.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        rows.append(
            {
                "name": parts[0],
                "vram_mb": _to_int(parts[1]),
                "driver": parts[2],
                "pci_bus_id": parts[3].lower(),
            }
        )
    return rows


def parse_sysfs_battery(bat_files: dict[str, dict[str, str]]) -> BatteryInfo:
    units: list[BatteryUnit] = []
    for bat_name, files in sorted(bat_files.items()):
        energy_full = _to_int(files.get("energy_full"))
        energy_design = _to_int(files.get("energy_full_design"))
        # Linux power_supply reports energy_* in microWatt-hours (uWh)
        full_wh = round(energy_full / 1_000_000, 2) if energy_full else None
        design_wh = round(energy_design / 1_000_000, 2) if energy_design else None
        health = (
            round(min(100.0, (energy_full / energy_design) * 100.0), 1)
            if energy_full and energy_design and energy_design > 0
            else None
        )
        units.append(
            BatteryUnit(
                name=bat_name,
                status=files.get("status", "").strip() or None,
                capacity_pct=_to_int(files.get("capacity")),
                cycle_count=_to_int(files.get("cycle_count")),
                technology=files.get("technology", "").strip() or None,
                manufacturer=files.get("manufacturer", "").strip() or None,
                energy_full_wh=full_wh,
                energy_full_design_wh=design_wh,
                health_pct=health,
            )
        )
    return BatteryInfo(present=bool(units), batteries=units)


def parse_os_release(raw: str) -> str | None:
    for line in raw.splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def parse_dmidecode_system(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    sections = re.split(r"\nHandle\s+0x[0-9A-Fa-f]+.*\n", "\n" + raw)
    for sec in sections:
        lines = [ln for ln in sec.splitlines() if ln.strip()]
        if not lines:
            continue
        header = lines[0].strip()
        kv: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                kv[k.strip()] = v.strip()
        if header == "System Information":
            if kv.get("Manufacturer"):
                out["sys_vendor"] = kv["Manufacturer"]
            if kv.get("Product Name"):
                out["product_name"] = kv["Product Name"]
            if kv.get("Version"):
                out["product_version"] = kv["Version"]
            if kv.get("Serial Number"):
                out["product_serial"] = kv["Serial Number"]
            if kv.get("UUID"):
                out["product_uuid"] = kv["UUID"]
        elif header == "Base Board Information":
            if kv.get("Manufacturer"):
                out["board_vendor"] = kv["Manufacturer"]
            if kv.get("Product Name"):
                out["board_name"] = kv["Product Name"]
        elif header == "BIOS Information":
            if kv.get("Version"):
                out["bios_version"] = kv["Version"]
            if kv.get("Release Date"):
                out["bios_date"] = kv["Release Date"]
    return out


def parse_sysfs_network(iface_files: dict[str, dict[str, str]]) -> list[NetworkInterface]:
    out: list[NetworkInterface] = []
    for name, files in sorted(iface_files.items()):
        if name == "lo":
            kind = "loopback"
        elif name.startswith(("wl", "wlan")):
            kind = "wifi"
        elif name.startswith(("en", "eth")):
            kind = "ethernet"
        elif name.startswith(("docker", "br-", "veth", "virbr", "tun", "wg")):
            kind = "virtual"
        else:
            kind = "unknown"

        driver = None
        uevent = files.get("device/uevent", "")
        for line in uevent.splitlines():
            if line.startswith("DRIVER="):
                driver = line.split("=", 1)[1].strip()
                break

        speed_raw = _to_int(files.get("speed"))
        speed = speed_raw if speed_raw and speed_raw > 0 else None
        out.append(
            NetworkInterface(
                name=name,
                kind=kind,
                operstate=files.get("operstate", "").strip() or None,
                speed_mbps=speed,
                driver=driver,
                mac_address=files.get("address", "").strip() or None,
            )
        )
    return out


def parse_sysfs_thermals(zones: dict[str, dict[str, str]]) -> list[ThermalSensor]:
    sensors: list[ThermalSensor] = []
    for zone, files in sorted(zones.items()):
        temp_milli = _to_int(files.get("temp"))
        temp_c = round(temp_milli / 1000.0, 1) if temp_milli is not None else None
        sensors.append(
            ThermalSensor(
                zone=zone,
                sensor_type=files.get("type", "").strip() or None,
                temp_c=temp_c,
            )
        )
    return sensors
