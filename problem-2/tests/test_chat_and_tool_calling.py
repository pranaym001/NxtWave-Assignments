from __future__ import annotations

import json
from typing import Any

from hwqa.cli import build_assistant
from hwqa.config import Settings
from hwqa.fixtures import build_demo_backend
from hwqa.inspector import HardwareInspector
from hwqa.llm import HardwareAssistant
from hwqa.safety import SafeSystemClient
from hwqa.tools import ToolDispatcher


def test_ram_upgrade_and_followup_conversation() -> None:
    assistant, sys_client = build_assistant(demo_profile="ubuntu_thinkpad", provider="offline")

    r1 = assistant.ask("Can I add more RAM, and how much?")
    assert "inspect_memory" in r1.tool_calls_made
    assert "16 GB" in r1.answer
    assert "1 of 2 slots" in r1.answer
    assert "64 GB" in r1.answer
    assert "32 GB" in r1.answer

    r2 = assistant.ask("Is my SSD NVMe?")
    assert "inspect_storage" in r2.tool_calls_made
    assert "NVMe" in r2.answer
    assert "Samsung SSD 980 PRO 1TB" in r2.answer

    r3 = assistant.ask("and what about the GPU?")
    assert "inspect_gpu" in r3.tool_calls_made
    assert "RTX 4060" in r3.answer
    assert "8188 MB VRAM" in r3.answer

    # Follow-up without explicit subsystem keyword uses last_topic ("inspect_gpu")
    r4 = assistant.ask("what driver is it using?")
    assert "inspect_gpu" in r4.tool_calls_made
    assert "nvidia" in r4.answer.lower()

    assert len(sys_client.audit_log) >= 3


def test_permission_denied_avoids_hallucination() -> None:
    assistant, _ = build_assistant(demo_profile="restricted_root", provider="offline")
    reply = assistant.ask("Can I add more RAM, and how much?")

    assert "15.42 GiB" in reply.answer
    assert "don't know" in reply.answer.lower()
    assert "dmidecode -t memory" in reply.answer
    assert len(reply.unknowns) == 1


def test_out_of_scope_question_says_dont_know() -> None:
    assistant, _ = build_assistant(demo_profile="ubuntu_thinkpad", provider="offline")
    reply = assistant.ask("What is my laptop screen refresh rate in Hz?")

    assert reply.tool_calls_made == []
    assert "don't know" in reply.answer.lower()


def test_ollama_tool_calling_loop_with_mock_http(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    class FakeResp:
        def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError("http error")

        def json(self) -> dict[str, Any]:
            return self._payload

    def fake_get(url: str, **kwargs):
        return FakeResp({"models": [{"name": "qwen2.5:7b"}]})

    def fake_post(url: str, json: dict[str, Any], **kwargs):
        calls.append(json)
        if len(calls) == 1:
            return FakeResp(
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "inspect_memory",
                                    "arguments": {"include_dimm_details": True},
                                }
                            }
                        ],
                    }
                }
            )
        return FakeResp(
            {
                "message": {
                    "role": "assistant",
                    "content": "You have 16 GB in 1 of 2 slots, max 64 GB, so you can add up to 32 GB.",
                }
            }
        )

    monkeypatch.setattr("hwqa.llm.httpx.get", fake_get)
    monkeypatch.setattr("hwqa.llm.httpx.post", fake_post)

    client = SafeSystemClient(backend=build_demo_backend("ubuntu_thinkpad"))
    dispatcher = ToolDispatcher(HardwareInspector(client))
    assistant = HardwareAssistant(dispatcher, Settings(llm_provider="ollama"))

    reply = assistant.ask("Can I add more RAM, and how much?")
    assert reply.provider_used == "ollama"
    assert reply.tool_calls_made == ["inspect_memory"]
    assert "32 GB" in reply.answer
    # Verify the second request sent structured tool output back to the local model
    tool_msg = [m for m in calls[1]["messages"] if m.get("role") == "tool"][0]
    parsed = json.loads(tool_msg["content"])
    assert parsed["data"]["slots_total"] == 2
    assert parsed["data"]["max_addable_stick_gb"] == 32.0
