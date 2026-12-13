from __future__ import annotations

from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hwqa.inspector import HardwareInspector
from hwqa.safety import SecurityViolationError
from hwqa.schemas import ToolResult, ToolStatus


class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MemoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_dimm_details: bool = Field(
        default=True,
        description="Include per-slot DIMM layout and board maximum capacity (may need root for dmidecode).",
    )


class StorageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_partitions: bool = Field(
        default=True,
        description="Include child partitions and mountpoints for each physical disk.",
    )


class ToolSpec:
    def __init__(
        self,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[BaseModel], ToolResult],
    ) -> None:
        self.name = name
        self.description = description
        self.args_model = args_model
        self.handler = handler

    def as_openai_tool(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolDispatcher:
    """Validated, allowlisted tool interface exposed to the LLM and offline planner."""

    def __init__(self, inspector: HardwareInspector) -> None:
        self.inspector = inspector
        self._cache: dict[tuple[str, str], ToolResult] = {}
        self._tools: dict[str, ToolSpec] = {
            "inspect_cpu": ToolSpec(
                name="inspect_cpu",
                description="Inspect CPU vendor, model, physical/logical core counts, clocks, caches, and virtualization flags.",
                args_model=EmptyArgs,
                handler=lambda _: self.inspector.inspect_cpu(),
            ),
            "inspect_memory": ToolSpec(
                name="inspect_memory",
                description="Inspect installed RAM, usable/available memory, swap, DIMM slot usage, and motherboard maximum supported RAM.",
                args_model=MemoryArgs,
                handler=lambda args: self.inspector.inspect_memory(
                    include_dimm_details=args.include_dimm_details  # type: ignore[attr-defined]
                ),
            ),
            "inspect_storage": ToolSpec(
                name="inspect_storage",
                description="Inspect physical disks (NVMe vs SATA SSD vs HDD), sizes, models, and partitions.",
                args_model=StorageArgs,
                handler=lambda args: self.inspector.inspect_storage(
                    include_partitions=args.include_partitions  # type: ignore[attr-defined]
                ),
            ),
            "inspect_gpu": ToolSpec(
                name="inspect_gpu",
                description="Inspect integrated and discrete GPUs, active kernel drivers, PCI IDs, and VRAM when available.",
                args_model=EmptyArgs,
                handler=lambda _: self.inspector.inspect_gpu(),
            ),
            "inspect_battery": ToolSpec(
                name="inspect_battery",
                description="Inspect laptop battery presence, charge level, cycle count, and design vs current full capacity.",
                args_model=EmptyArgs,
                handler=lambda _: self.inspector.inspect_battery(),
            ),
            "inspect_system_board": ToolSpec(
                name="inspect_system_board",
                description="Inspect laptop vendor/model, motherboard, BIOS version, OS distro, and Linux kernel release.",
                args_model=EmptyArgs,
                handler=lambda _: self.inspector.inspect_system_board(),
            ),
            "inspect_network": ToolSpec(
                name="inspect_network",
                description="Inspect network interfaces (Wi-Fi / Ethernet), link state, speed, and kernel driver.",
                args_model=EmptyArgs,
                handler=lambda _: self.inspector.inspect_network(),
            ),
            "inspect_thermals": ToolSpec(
                name="inspect_thermals",
                description="Inspect thermal zone temperatures in Celsius from Linux sysfs.",
                args_model=EmptyArgs,
                handler=lambda _: self.inspector.inspect_thermals(),
            ),
        }

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [spec.as_openai_tool() for spec in self._tools.values()]

    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def clear_cache(self) -> None:
        self._cache.clear()

    def call_tool(
        self,
        name: str,
        raw_args: dict[str, Any] | None = None,
        *,
        use_cache: bool = True,
    ) -> ToolResult:
        if name not in self._tools:
            raise SecurityViolationError(
                f"Blocked call to unknown tool '{name}'. Only allowlisted inspection tools are permitted."
            )

        spec = self._tools[name]
        try:
            validated = spec.args_model.model_validate(raw_args or {})
        except ValidationError as exc:
            return ToolResult(
                tool_name=name,
                status=ToolStatus.ERROR,
                error=f"Invalid tool arguments: {exc}",
            )

        cache_key = (name, validated.model_dump_json())
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        result = spec.handler(validated)
        # Never cache permission_denied forever if user changes sudo policy mid-session
        if use_cache and result.status in {ToolStatus.OK, ToolStatus.PARTIAL}:
            self._cache[cache_key] = result
        return result
