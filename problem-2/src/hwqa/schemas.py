from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ToolStatus(str, Enum):
    OK = "ok"
    PARTIAL = "partial"
    PERMISSION_DENIED = "permission_denied"
    TOOL_MISSING = "tool_missing"
    UNSUPPORTED_OS = "unsupported_os"
    ERROR = "error"


class PermissionGap(BaseModel):
    resource: str
    command: str
    reason: str
    remediation: str


class AuditEntry(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tool_name: str
    source_kind: str  # "command" | "sysfs" | "procfs" | "fixture"
    target: str
    status: ToolStatus
    duration_ms: float = 0.0
    redacted_fields: list[str] = Field(default_factory=list)
    note: str = ""


class CpuInfo(BaseModel):
    vendor: str | None = None
    model_name: str | None = None
    architecture: str | None = None
    physical_cores: int | None = None
    logical_threads: int | None = None
    sockets: int | None = None
    base_mhz: float | None = None
    max_mhz: float | None = None
    l1_cache: str | None = None
    l2_cache: str | None = None
    l3_cache: str | None = None
    virtualization: str | None = None
    flags_sample: list[str] = Field(default_factory=list)


class MemoryDimm(BaseModel):
    locator: str
    bank_locator: str | None = None
    size_gb: float | None = None
    populated: bool = False
    mem_type: str | None = None
    speed_mts: int | None = None
    configured_speed_mts: int | None = None
    form_factor: str | None = None
    manufacturer: str | None = None
    serial_number: str | None = None


class MemoryInfo(BaseModel):
    total_gib: float | None = None
    installed_physical_gb: float | None = None
    available_gib: float | None = None
    used_gib: float | None = None
    swap_total_gib: float | None = None
    swap_free_gib: float | None = None
    slots_total: int | None = None
    slots_used: int | None = None
    slots_free: int | None = None
    max_capacity_gb: float | None = None
    per_slot_max_gb: float | None = None
    upgrade_headroom_gb: float | None = None
    max_addable_stick_gb: float | None = None
    dimms: list[MemoryDimm] = Field(default_factory=list)


class PartitionInfo(BaseModel):
    name: str
    size_gb: float
    fstype: str | None = None
    mountpoints: list[str] = Field(default_factory=list)


class BlockDevice(BaseModel):
    name: str
    model: str | None = None
    size_bytes: int | None = None
    size_gb: float | None = None
    transport: str | None = None  # nvme | sata | usb | mmc | virtio | unknown
    drive_kind: str = "unknown"  # nvme_ssd | sata_ssd | hdd | emmc | removable | unknown
    rotational: bool | None = None
    removable: bool | None = None
    serial: str | None = None
    mountpoints: list[str] = Field(default_factory=list)
    partitions: list[PartitionInfo] = Field(default_factory=list)


class StorageInfo(BaseModel):
    devices: list[BlockDevice] = Field(default_factory=list)
    has_nvme: bool = False
    total_physical_gb: float = 0.0


class GpuDevice(BaseModel):
    slot: str | None = None
    vendor: str | None = None
    name: str
    driver: str | None = None
    is_integrated: bool | None = None
    vram_mb: int | None = None
    pci_ids: str | None = None


class GraphicsInfo(BaseModel):
    gpus: list[GpuDevice] = Field(default_factory=list)


class BatteryUnit(BaseModel):
    name: str
    status: str | None = None
    capacity_pct: int | None = None
    cycle_count: int | None = None
    technology: str | None = None
    manufacturer: str | None = None
    energy_full_wh: float | None = None
    energy_full_design_wh: float | None = None
    health_pct: float | None = None


class BatteryInfo(BaseModel):
    present: bool = False
    batteries: list[BatteryUnit] = Field(default_factory=list)


class NetworkInterface(BaseModel):
    name: str
    kind: str  # wifi | ethernet | loopback | virtual | unknown
    operstate: str | None = None
    speed_mbps: int | None = None
    driver: str | None = None
    mac_address: str | None = None


class NetworkInfo(BaseModel):
    interfaces: list[NetworkInterface] = Field(default_factory=list)


class ThermalSensor(BaseModel):
    zone: str
    sensor_type: str | None = None
    temp_c: float | None = None


class ThermalInfo(BaseModel):
    sensors: list[ThermalSensor] = Field(default_factory=list)


class SystemBoardInfo(BaseModel):
    sys_vendor: str | None = None
    product_name: str | None = None
    product_version: str | None = None
    board_vendor: str | None = None
    board_name: str | None = None
    bios_version: str | None = None
    bios_date: str | None = None
    product_serial: str | None = None
    product_uuid: str | None = None
    os_name: str | None = None
    kernel_release: str | None = None
    architecture: str | None = None


class ToolResult(BaseModel):
    tool_name: str
    status: ToolStatus
    data: dict[str, Any] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)
    gaps: list[PermissionGap] = Field(default_factory=list)
    redacted_fields: list[str] = Field(default_factory=list)
    error: str | None = None


class AssistantReply(BaseModel):
    answer: str
    tool_calls_made: list[str] = Field(default_factory=list)
    audit_trail: list[AuditEntry] = Field(default_factory=list)
    provider_used: str = "offline"
    privacy_note: str = ""
    unknowns: list[str] = Field(default_factory=list)
