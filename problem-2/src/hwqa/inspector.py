from __future__ import annotations

from typing import Any

from hwqa.parsers import (
    parse_dmidecode_memory,
    parse_dmidecode_system,
    parse_free_bytes,
    parse_lsblk_json,
    parse_lscpu_json,
    parse_lscpu_text,
    parse_lspci_vmm,
    parse_nvidia_smi_csv,
    parse_os_release,
    parse_proc_cpuinfo,
    parse_proc_meminfo,
    parse_sysfs_battery,
    parse_sysfs_network,
    parse_sysfs_thermals,
)
from hwqa.safety import SafeSystemClient
from hwqa.schemas import (
    BlockDevice,
    GpuDevice,
    GraphicsInfo,
    MemoryInfo,
    PermissionGap,
    StorageInfo,
    SystemBoardInfo,
    ToolResult,
    ToolStatus,
)

# Common PCI vendor IDs for sysfs fallback when lspci is missing
PCI_VENDORS = {
    "0x8086": "Intel Corporation",
    "0x10de": "NVIDIA Corporation",
    "0x1002": "Advanced Micro Devices, Inc. [AMD/ATI]",
    "0x1022": "AMD",
}


class HardwareInspector:
    """Collects and normalizes Linux hardware telemetry with safe fallback chains."""

    def __init__(self, sys_client: SafeSystemClient) -> None:
        self.sys = sys_client

    def _finalize(
        self,
        tool_name: str,
        status: ToolStatus,
        model_data: dict[str, Any],
        sources: list[str],
        gaps: list[PermissionGap] | None = None,
        error: str | None = None,
    ) -> ToolResult:
        redacted_data, redacted_fields = self.sys.redact_dict(model_data)
        return ToolResult(
            tool_name=tool_name,
            status=status,
            data=redacted_data,
            sources=sources,
            gaps=gaps or [],
            redacted_fields=redacted_fields,
            error=error,
        )

    def inspect_cpu(self) -> ToolResult:
        sources: list[str] = []
        out_json = self.sys.run_command("lscpu_json", tool_name="inspect_cpu")
        if out_json.status == ToolStatus.OK and out_json.stdout.strip():
            try:
                cpu = parse_lscpu_json(out_json.stdout)
                sources.append("lscpu -J")
                return self._finalize("inspect_cpu", ToolStatus.OK, cpu.model_dump(), sources)
            except ValueError:
                pass

        out_text = self.sys.run_command("lscpu_text", tool_name="inspect_cpu")
        if out_text.status == ToolStatus.OK and out_text.stdout.strip():
            cpu = parse_lscpu_text(out_text.stdout)
            sources.append("lscpu")
            if cpu.model_name or cpu.logical_threads:
                return self._finalize("inspect_cpu", ToolStatus.OK, cpu.model_dump(), sources)

        st, raw_cpuinfo, err = self.sys.read_virtual_file("/proc/cpuinfo", tool_name="inspect_cpu")
        if st == ToolStatus.OK and raw_cpuinfo.strip():
            cpu = parse_proc_cpuinfo(raw_cpuinfo)
            sources.append("/proc/cpuinfo")
            return self._finalize("inspect_cpu", ToolStatus.OK, cpu.model_dump(), sources)

        final_status = out_json.status if out_json.status == ToolStatus.UNSUPPORTED_OS else ToolStatus.ERROR
        return self._finalize(
            "inspect_cpu",
            final_status,
            {},
            sources,
            error=err or out_json.error or "Could not read CPU information.",
        )

    def inspect_memory(self, *, include_dimm_details: bool = True) -> ToolResult:
        sources: list[str] = []
        gaps: list[PermissionGap] = []
        base_mem: MemoryInfo | None = None

        st, raw_meminfo, err = self.sys.read_virtual_file("/proc/meminfo", tool_name="inspect_memory")
        if st == ToolStatus.OK and raw_meminfo.strip():
            base_mem = parse_proc_meminfo(raw_meminfo)
            sources.append("/proc/meminfo")
        else:
            out_free = self.sys.run_command("free_bytes", tool_name="inspect_memory")
            if out_free.status == ToolStatus.OK and out_free.stdout.strip():
                base_mem = parse_free_bytes(out_free.stdout)
                sources.append("free -b")
            elif out_free.status == ToolStatus.UNSUPPORTED_OS or st == ToolStatus.UNSUPPORTED_OS:
                return self._finalize(
                    "inspect_memory",
                    ToolStatus.UNSUPPORTED_OS,
                    {},
                    sources,
                    error=err or out_free.error,
                )

        if base_mem is None:
            return self._finalize(
                "inspect_memory",
                ToolStatus.ERROR,
                {},
                sources,
                error=err or "Unable to read /proc/meminfo or free.",
            )

        if not include_dimm_details:
            return self._finalize("inspect_memory", ToolStatus.OK, base_mem.model_dump(), sources)

        dmi_out = self.sys.run_command("dmidecode_memory", tool_name="inspect_memory")
        if dmi_out.status == ToolStatus.OK and dmi_out.stdout.strip():
            merged = parse_dmidecode_memory(dmi_out.stdout, base_mem=base_mem)
            sources.append("dmidecode -t memory")
            return self._finalize("inspect_memory", ToolStatus.OK, merged.model_dump(), sources)

        if dmi_out.status == ToolStatus.PERMISSION_DENIED:
            gaps.append(
                PermissionGap(
                    resource="DIMM slot layout & motherboard max RAM capacity",
                    command="dmidecode -t memory",
                    reason="Reading SMBIOS tables via /dev/mem or /sys/firmware/dmi/tables requires root privileges.",
                    remediation=(
                        "Run with '--allow-sudo-prompt', or allow read-only dmidecode in /etc/sudoers.d/hwqa: "
                        "'<user> ALL=(root) NOPASSWD: /usr/sbin/dmidecode -t memory'"
                    ),
                )
            )
            return self._finalize(
                "inspect_memory",
                ToolStatus.PARTIAL,
                base_mem.model_dump(),
                sources,
                gaps=gaps,
            )

        if dmi_out.status == ToolStatus.TOOL_MISSING:
            gaps.append(
                PermissionGap(
                    resource="DIMM slot layout & motherboard max RAM capacity",
                    command="dmidecode -t memory",
                    reason="The 'dmidecode' utility is not installed (or SMBIOS is unavailable).",
                    remediation="Install 'dmidecode' via your distro package manager (e.g. apt install dmidecode).",
                )
            )
            return self._finalize(
                "inspect_memory",
                ToolStatus.PARTIAL,
                base_mem.model_dump(),
                sources,
                gaps=gaps,
            )

        return self._finalize(
            "inspect_memory",
            ToolStatus.PARTIAL,
            base_mem.model_dump(),
            sources,
            gaps=[
                PermissionGap(
                    resource="DIMM slot layout",
                    command="dmidecode -t memory",
                    reason=dmi_out.error or "dmidecode failed to return SMBIOS memory records.",
                    remediation="Verify SMBIOS support on this machine/VM.",
                )
            ],
        )

    def inspect_storage(self, *, include_partitions: bool = True) -> ToolResult:
        sources: list[str] = []
        for cmd_id, label in (
            ("lsblk_json", "lsblk -J -b"),
            ("lsblk_basic", "lsblk -J (basic)"),
        ):
            out = self.sys.run_command(cmd_id, tool_name="inspect_storage")
            if out.status == ToolStatus.OK and out.stdout.strip():
                try:
                    info = parse_lsblk_json(out.stdout, include_partitions=include_partitions)
                    sources.append(label)
                    return self._finalize("inspect_storage", ToolStatus.OK, info.model_dump(), sources)
                except ValueError:
                    continue
            if out.status == ToolStatus.UNSUPPORTED_OS:
                return self._finalize(
                    "inspect_storage", ToolStatus.UNSUPPORTED_OS, {}, sources, error=out.error
                )

        # Fallback: /sys/block/* when lsblk is missing or incompatible
        block_names = [
            n
            for n in self.sys.list_virtual_dir("/sys/block")
            if not n.startswith(("loop", "ram", "zram", "sr"))
        ]
        if not block_names:
            return self._finalize(
                "inspect_storage",
                ToolStatus.TOOL_MISSING,
                {},
                sources,
                error="lsblk is unavailable and /sys/block returned no physical disks.",
            )

        devices: list[BlockDevice] = []
        has_nvme = False
        total_gb = 0.0
        for name in block_names:
            _, size_raw, _ = self.sys.read_virtual_file(f"/sys/block/{name}/size", tool_name="inspect_storage")
            _, rota_raw, _ = self.sys.read_virtual_file(
                f"/sys/block/{name}/queue/rotational", tool_name="inspect_storage"
            )
            _, rm_raw, _ = self.sys.read_virtual_file(
                f"/sys/block/{name}/removable", tool_name="inspect_storage"
            )
            _, model_raw, _ = self.sys.read_virtual_file(
                f"/sys/block/{name}/device/model", tool_name="inspect_storage"
            )
            _, tran_raw, _ = self.sys.read_virtual_file(
                f"/sys/block/{name}/device/transport", tool_name="inspect_storage"
            )

            sectors = int(size_raw.strip()) if size_raw.strip().isdigit() else None
            size_bytes = sectors * 512 if sectors is not None else None
            size_gb = round(size_bytes / (1000**3), 2) if size_bytes is not None else None
            rotational = rota_raw.strip() == "1" if rota_raw.strip() in {"0", "1"} else None
            removable = rm_raw.strip() == "1" if rm_raw.strip() in {"0", "1"} else None
            tran = tran_raw.strip().lower() or ("nvme" if name.startswith("nvme") else None)

            if tran == "nvme" or name.startswith("nvme"):
                kind = "nvme_ssd"
                has_nvme = True
            elif name.startswith("mmcblk"):
                kind = "emmc"
            elif removable:
                kind = "removable"
            elif rotational is True:
                kind = "hdd"
            elif rotational is False:
                kind = "sata_ssd"
            else:
                kind = "unknown"

            if size_gb is not None and not removable:
                total_gb += size_gb

            devices.append(
                BlockDevice(
                    name=name,
                    model=model_raw.strip() or None,
                    size_bytes=size_bytes,
                    size_gb=size_gb,
                    transport=tran,
                    drive_kind=kind,
                    rotational=rotational,
                    removable=removable,
                )
            )

        sources.append("/sys/block/*")
        storage = StorageInfo(
            devices=devices,
            has_nvme=has_nvme,
            total_physical_gb=round(total_gb, 2),
        )
        return self._finalize("inspect_storage", ToolStatus.OK, storage.model_dump(), sources)

    def inspect_gpu(self) -> ToolResult:
        sources: list[str] = []
        gfx = GraphicsInfo()

        lspci_out = self.sys.run_command("lspci_vmm", tool_name="inspect_gpu")
        if lspci_out.status == ToolStatus.UNSUPPORTED_OS:
            return self._finalize(
                "inspect_gpu", ToolStatus.UNSUPPORTED_OS, {}, sources, error=lspci_out.error
            )

        if lspci_out.status == ToolStatus.OK and lspci_out.stdout.strip():
            gfx = parse_lspci_vmm(lspci_out.stdout)
            sources.append("lspci -vmm -nn -k")
        else:
            # Fallback to /sys/bus/pci/devices/* when lspci is missing
            pci_devs = self.sys.list_virtual_dir("/sys/bus/pci/devices")
            gpus: list[GpuDevice] = []
            for slot in pci_devs:
                _, cls_raw, _ = self.sys.read_virtual_file(
                    f"/sys/bus/pci/devices/{slot}/class", tool_name="inspect_gpu"
                )
                cls_clean = cls_raw.strip().lower()
                if not cls_clean.startswith("0x03"):
                    continue
                _, vendor_raw, _ = self.sys.read_virtual_file(
                    f"/sys/bus/pci/devices/{slot}/vendor", tool_name="inspect_gpu"
                )
                _, dev_raw, _ = self.sys.read_virtual_file(
                    f"/sys/bus/pci/devices/{slot}/device", tool_name="inspect_gpu"
                )
                _, uevent_raw, _ = self.sys.read_virtual_file(
                    f"/sys/bus/pci/devices/{slot}/uevent", tool_name="inspect_gpu"
                )
                driver = None
                pci_id = None
                for line in uevent_raw.splitlines():
                    if line.startswith("DRIVER="):
                        driver = line.split("=", 1)[1].strip()
                    elif line.startswith("PCI_ID="):
                        pci_id = line.split("=", 1)[1].strip()
                v_hex = vendor_raw.strip().lower()
                d_hex = dev_raw.strip().lower()
                vendor_name = PCI_VENDORS.get(v_hex, v_hex or None)
                is_igpu = v_hex == "0x8086"
                gpus.append(
                    GpuDevice(
                        slot=slot,
                        vendor=vendor_name,
                        name=f"{vendor_name or 'PCI'} Graphics ({pci_id or d_hex})",
                        driver=driver,
                        is_integrated=is_igpu,
                        pci_ids=pci_id,
                    )
                )
            if gpus:
                gfx = GraphicsInfo(gpus=gpus)
                sources.append("/sys/bus/pci/devices/*")

        # Enrich NVIDIA GPUs with VRAM if nvidia-smi is available
        has_nvidia = any(
            "nvidia" in f"{g.vendor or ''} {g.name} {g.driver or ''}".lower()
            for g in gfx.gpus
        )
        if has_nvidia or not gfx.gpus:
            nv_out = self.sys.run_command("nvidia_smi_query", tool_name="inspect_gpu")
            if nv_out.status == ToolStatus.OK and nv_out.stdout.strip():
                sources.append("nvidia-smi")
                nv_rows = parse_nvidia_smi_csv(nv_out.stdout)
                for row in nv_rows:
                    matched = False
                    for gpu in gfx.gpus:
                        if gpu.slot and gpu.slot.lower() in row["pci_bus_id"]:
                            gpu.vram_mb = row["vram_mb"]
                            gpu.name = row["name"]
                            if not gpu.driver:
                                gpu.driver = row["driver"]
                            matched = True
                    if not matched and not gfx.gpus:
                        gfx.gpus.append(
                            GpuDevice(
                                slot=row["pci_bus_id"],
                                vendor="NVIDIA Corporation",
                                name=row["name"],
                                driver=row["driver"],
                                is_integrated=False,
                                vram_mb=row["vram_mb"],
                            )
                        )

        if not gfx.gpus and not sources:
            return self._finalize(
                "inspect_gpu",
                ToolStatus.TOOL_MISSING,
                gfx.model_dump(),
                sources,
                error="Neither lspci nor /sys/bus/pci display devices could be read.",
            )

        return self._finalize("inspect_gpu", ToolStatus.OK, gfx.model_dump(), sources)

    def inspect_battery(self) -> ToolResult:
        sources: list[str] = []
        entries = [
            e for e in self.sys.list_virtual_dir("/sys/class/power_supply") if e.startswith("BAT")
        ]
        if not entries:
            return self._finalize(
                "inspect_battery",
                ToolStatus.OK,
                {"present": False, "batteries": []},
                ["/sys/class/power_supply"],
            )

        bat_files: dict[str, dict[str, str]] = {}
        fields = (
            "status",
            "capacity",
            "cycle_count",
            "technology",
            "manufacturer",
            "energy_full",
            "energy_full_design",
        )
        for bat in entries:
            data: dict[str, str] = {}
            for field in fields:
                st, content, _ = self.sys.read_virtual_file(
                    f"/sys/class/power_supply/{bat}/{field}", tool_name="inspect_battery"
                )
                if st == ToolStatus.OK:
                    data[field] = content
            bat_files[bat] = data

        sources.append("/sys/class/power_supply/BAT*")
        info = parse_sysfs_battery(bat_files)
        return self._finalize("inspect_battery", ToolStatus.OK, info.model_dump(), sources)

    def inspect_system_board(self) -> ToolResult:
        sources: list[str] = []
        dmi_fields = (
            "sys_vendor",
            "product_name",
            "product_version",
            "board_vendor",
            "board_name",
            "bios_version",
            "bios_date",
        )
        board_data: dict[str, Any] = {}
        for field in dmi_fields:
            st, content, _ = self.sys.read_virtual_file(
                f"/sys/class/dmi/id/{field}", tool_name="inspect_system_board"
            )
            if st == ToolStatus.OK and content.strip():
                board_data[field] = content.strip()
        if board_data:
            sources.append("/sys/class/dmi/id/*")

        st_os, raw_os, _ = self.sys.read_virtual_file("/etc/os-release", tool_name="inspect_system_board")
        if st_os == ToolStatus.OK and raw_os.strip():
            board_data["os_name"] = parse_os_release(raw_os)
            sources.append("/etc/os-release")

        uname_out = self.sys.run_command("uname_all", tool_name="inspect_system_board")
        if uname_out.status == ToolStatus.OK and uname_out.stdout.strip():
            parts = uname_out.stdout.strip().split()
            if len(parts) >= 3:
                board_data["kernel_release"] = parts[1]
                board_data["architecture"] = parts[2]
            sources.append("uname -s -r -m")

        # If sysfs DMI was missing/empty, fall back to dmidecode_system
        if not board_data.get("board_name") and not board_data.get("product_name"):
            dmi_sys = self.sys.run_command("dmidecode_system", tool_name="inspect_system_board")
            if dmi_sys.status == ToolStatus.OK and dmi_sys.stdout.strip():
                board_data.update(parse_dmidecode_system(dmi_sys.stdout))
                sources.append("dmidecode -t system,baseboard,bios")

        info = SystemBoardInfo(**board_data)
        status = ToolStatus.OK if sources else ToolStatus.ERROR
        return self._finalize("inspect_system_board", status, info.model_dump(), sources)

    def inspect_network(self) -> ToolResult:
        names = self.sys.list_virtual_dir("/sys/class/net")
        if not names:
            return self._finalize("inspect_network", ToolStatus.OK, {"interfaces": []}, [])

        iface_files: dict[str, dict[str, str]] = {}
        for name in names:
            if name == "lo":
                continue
            files: dict[str, str] = {}
            for key in ("operstate", "speed", "address", "device/uevent"):
                st, content, _ = self.sys.read_virtual_file(
                    f"/sys/class/net/{name}/{key}", tool_name="inspect_network"
                )
                if st == ToolStatus.OK:
                    files[key] = content
            iface_files[name] = files

        interfaces = parse_sysfs_network(iface_files)
        return self._finalize(
            "inspect_network",
            ToolStatus.OK,
            {"interfaces": [i.model_dump() for i in interfaces]},
            ["/sys/class/net/*"],
        )

    def inspect_thermals(self) -> ToolResult:
        zones = [
            z for z in self.sys.list_virtual_dir("/sys/class/thermal") if z.startswith("thermal_zone")
        ]
        if not zones:
            return self._finalize("inspect_thermals", ToolStatus.OK, {"sensors": []}, [])

        zone_files: dict[str, dict[str, str]] = {}
        for z in zones:
            files: dict[str, str] = {}
            for key in ("type", "temp"):
                st, content, _ = self.sys.read_virtual_file(
                    f"/sys/class/thermal/{z}/{key}", tool_name="inspect_thermals"
                )
                if st == ToolStatus.OK:
                    files[key] = content
            zone_files[z] = files

        sensors = parse_sysfs_thermals(zone_files)
        return self._finalize(
            "inspect_thermals",
            ToolStatus.OK,
            {"sensors": [s.model_dump() for s in sensors]},
            ["/sys/class/thermal/*"],
        )
