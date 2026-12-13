from __future__ import annotations

from hwqa.fixtures import FixtureLinuxBackend, build_demo_backend
from hwqa.inspector import HardwareInspector
from hwqa.safety import SafeSystemClient
from hwqa.schemas import ToolStatus


def test_minimal_distro_portability_fallbacks() -> None:
    # Alpine-like fixture: no lscpu -J, no lspci, no lsblk TRAN column, no dmidecode
    client = SafeSystemClient(backend=build_demo_backend("minimal_distro"))
    inspector = HardwareInspector(client)

    cpu = inspector.inspect_cpu()
    assert cpu.status == ToolStatus.OK
    assert cpu.data["model_name"] == "AMD Ryzen 5 5500U with Radeon Graphics"
    assert cpu.sources == ["lscpu"]

    storage = inspector.inspect_storage()
    assert storage.status == ToolStatus.OK
    assert storage.data["devices"][0]["drive_kind"] == "sata_ssd"
    assert storage.sources == ["lsblk -J (basic)"]

    gpu = inspector.inspect_gpu()
    assert gpu.status == ToolStatus.OK
    assert gpu.sources == ["/sys/bus/pci/devices/*"]
    assert gpu.data["gpus"][0]["driver"] == "i915"
    assert gpu.data["gpus"][0]["pci_ids"] == "8086:9A49"

    board = inspector.inspect_system_board()
    assert board.status == ToolStatus.OK
    assert board.data["os_name"] == "Alpine Linux v3.20"


def test_storage_falls_back_to_sys_block_when_lsblk_missing() -> None:
    backend = FixtureLinuxBackend(
        commands={},  # lsblk completely absent
        dirs={"/sys/block": ["loop0", "nvme0n1"]},
        files={
            "/sys/block/nvme0n1/size": "1000215216\n",
            "/sys/block/nvme0n1/queue/rotational": "0\n",
            "/sys/block/nvme0n1/removable": "0\n",
            "/sys/block/nvme0n1/device/model": "WD Blue SN580\n",
            "/sys/block/nvme0n1/device/transport": "nvme\n",
        },
    )
    inspector = HardwareInspector(SafeSystemClient(backend=backend))
    res = inspector.inspect_storage()
    assert res.status == ToolStatus.OK
    assert res.sources == ["/sys/block/*"]
    assert res.data["has_nvme"] is True
    assert res.data["devices"][0]["model"] == "WD Blue SN580"
    assert res.data["devices"][0]["drive_kind"] == "nvme_ssd"


def test_gpu_enriches_nvidia_vram_when_available() -> None:
    inspector = HardwareInspector(SafeSystemClient(backend=build_demo_backend("ubuntu_thinkpad")))
    res = inspector.inspect_gpu()
    assert res.status == ToolStatus.OK
    assert len(res.data["gpus"]) == 2
    rtx = [g for g in res.data["gpus"] if not g["is_integrated"]][0]
    assert rtx["vram_mb"] == 8188
    assert rtx["driver"] == "nvidia"
