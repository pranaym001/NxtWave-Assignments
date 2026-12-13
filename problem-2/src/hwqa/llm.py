from __future__ import annotations

import json
import re
from typing import Any

import httpx

from hwqa.config import Settings
from hwqa.safety import SecurityViolationError
from hwqa.schemas import AssistantReply, ToolResult, ToolStatus
from hwqa.tools import ToolDispatcher

SYSTEM_PROMPT = """You are a local Linux Hardware Q&A Assistant.
Your job is to answer questions about the user's Linux laptop strictly from the read-only system inspection tools available to you.

Strict rules:
1. NEVER guess hardware specs from memory or laptop model names. Always call the relevant inspection tool(s) first.
2. Only state numbers, capacities, models, slots, speeds, and drivers that actually appear in tool outputs.
3. If a tool returns status "permission_denied", "partial", or "tool_missing", clearly state what you DO know and explicitly say "I don't know" for the missing parts, along with the remediation provided in `gaps`.
4. If the user asks about something no inspection tool measures (e.g. monitor refresh rate, physical color, warranty status), say you don't know and cannot inspect that from the system tools.
5. Handle follow-up questions in context (e.g. "and what about the GPU?", "how fast is it?", "can I upgrade it?").
6. Keep answers concise, clear, and in plain language."""


class HardwareAssistant:
    """Conversational hardware assistant supporting local Ollama, remote APIs, or offline mode."""

    def __init__(self, dispatcher: ToolDispatcher, settings: Settings | None = None) -> None:
        self.dispatcher = dispatcher
        self.settings = settings or Settings.from_env()
        self.history: list[dict[str, Any]] = []
        self.last_topic: str | None = None
        self.active_provider = self._resolve_provider()

    def _resolve_provider(self) -> str:
        req = (self.settings.llm_provider or "auto").lower().strip()
        if req in {"offline", "mock", "deterministic"}:
            return "offline"
        if req == "ollama":
            return "ollama"
        if req == "openai" and self.settings.openai_api_key:
            return "openai"
        if req == "gemini" and self.settings.gemini_api_key:
            return "gemini"
        if req == "auto":
            if self._ollama_is_reachable():
                return "ollama"
            if self.settings.openai_api_key:
                return "openai"
            if self.settings.gemini_api_key:
                return "gemini"
        return "offline"

    def _ollama_is_reachable(self) -> bool:
        try:
            resp = httpx.get(
                f"{self.settings.ollama_base_url.rstrip('/')}/api/tags",
                timeout=0.8,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def privacy_summary(self) -> str:
        if self.active_provider == "ollama":
            return f"Local LLM (Ollama: {self.settings.ollama_model}) - no hardware data leaves this machine."
        if self.active_provider == "offline":
            return "Offline deterministic planner - 100% local, zero network calls."
        return (
            f"Remote LLM ({self.active_provider}) - structured hardware summaries sent to external API; "
            f"identifier redaction={'ON' if self.settings.redact_identifiers else 'OFF'}."
        )

    def reset(self) -> None:
        self.history.clear()
        self.last_topic = None
        self.dispatcher.clear_cache()

    def ask(self, question: str, *, force_refresh: bool = False) -> AssistantReply:
        audit_start = len(self.dispatcher.inspector.sys.audit_log)
        q_clean = question.strip()
        if not q_clean:
            return AssistantReply(
                answer="Ask a hardware question such as 'How much RAM do I have?' or 'Is my SSD NVMe?'.",
                provider_used=self.active_provider,
                privacy_note=self.privacy_summary(),
            )

        self.history.append({"role": "user", "content": q_clean})

        if self.active_provider == "ollama":
            reply = self._run_ollama_loop(q_clean, force_refresh=force_refresh)
        elif self.active_provider == "openai":
            reply = self._run_openai_loop(q_clean, force_refresh=force_refresh)
        elif self.active_provider == "gemini":
            reply = self._run_gemini_loop(q_clean, force_refresh=force_refresh)
        else:
            reply = self._run_offline_planner(q_clean, force_refresh=force_refresh)

        self.history.append({"role": "assistant", "content": reply.answer})
        reply.audit_trail = self.dispatcher.inspector.sys.audit_log[audit_start:]
        reply.privacy_note = self.privacy_summary()
        return reply

    def _run_ollama_loop(self, question: str, *, force_refresh: bool) -> AssistantReply:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self.history[-10:],
        ]
        tools_called: list[str] = []
        collected_results: list[ToolResult] = []
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"

        try:
            for round_idx in range(self.settings.max_tool_rounds):
                resp = httpx.post(
                    url,
                    json={
                        "model": self.settings.ollama_model,
                        "messages": messages,
                        "tools": self.dispatcher.tool_definitions(),
                        "stream": False,
                        "options": {"temperature": 0.1},
                    },
                    timeout=30.0,
                )
                resp.raise_for_status()
                msg = resp.json().get("message", {})
                tool_calls = msg.get("tool_calls") or []

                if not tool_calls:
                    content = (msg.get("content") or "").strip()
                    # Some local models output raw JSON {"name": ..., "arguments": ...} instead of tool_calls
                    parsed_inline = self._try_extract_inline_tool_call(content)
                    if parsed_inline and round_idx < self.settings.max_tool_rounds - 1:
                        tool_calls = [{"function": parsed_inline}]
                    else:
                        if not tools_called and self._looks_like_hardware_query(question):
                            return self._run_offline_planner(question, force_refresh=force_refresh)
                        return AssistantReply(
                            answer=content or "I could not generate a response from the local model.",
                            tool_calls_made=tools_called,
                            provider_used="ollama",
                            unknowns=self._extract_unknowns(collected_results),
                        )

                messages.append(msg)
                for call in tool_calls:
                    fn = call.get("function", {})
                    name = str(fn.get("name", ""))
                    raw_args = fn.get("arguments") or {}
                    if isinstance(raw_args, str):
                        try:
                            raw_args = json.loads(raw_args)
                        except ValueError:
                            raw_args = {}
                    res = self._safe_dispatch(name, raw_args, use_cache=not force_refresh)
                    tools_called.append(name)
                    collected_results.append(res)
                    messages.append(
                        {
                            "role": "tool",
                            "name": name,
                            "content": res.model_dump_json(),
                        }
                    )
        except Exception:
            return self._run_offline_planner(question, force_refresh=force_refresh)

        return self._run_offline_planner(question, force_refresh=force_refresh)

    def _run_openai_loop(self, question: str, *, force_refresh: bool) -> AssistantReply:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self.history[-10:],
        ]
        tools_called: list[str] = []
        collected_results: list[ToolResult] = []
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }

        try:
            for _ in range(self.settings.max_tool_rounds):
                resp = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": self.settings.openai_model,
                        "messages": messages,
                        "tools": self.dispatcher.tool_definitions(),
                        "temperature": 0.1,
                    },
                    timeout=30.0,
                )
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    content = (msg.get("content") or "").strip()
                    if not tools_called and self._looks_like_hardware_query(question):
                        return self._run_offline_planner(question, force_refresh=force_refresh)
                    return AssistantReply(
                        answer=content,
                        tool_calls_made=tools_called,
                        provider_used="openai",
                        unknowns=self._extract_unknowns(collected_results),
                    )

                messages.append(msg)
                for call in tool_calls:
                    fn = call["function"]
                    name = fn["name"]
                    args = json.loads(fn.get("arguments") or "{}")
                    res = self._safe_dispatch(name, args, use_cache=not force_refresh)
                    tools_called.append(name)
                    collected_results.append(res)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": res.model_dump_json(),
                        }
                    )
        except Exception:
            return self._run_offline_planner(question, force_refresh=force_refresh)

        return self._run_offline_planner(question, force_refresh=force_refresh)

    def _run_gemini_loop(self, question: str, *, force_refresh: bool) -> AssistantReply:
        declarations = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "parameters": t["function"]["parameters"],
            }
            for t in self.dispatcher.tool_definitions()
        ]
        contents: list[dict[str, Any]] = []
        for item in self.history[-10:]:
            role = "user" if item["role"] == "user" else "model"
            contents.append({"role": role, "parts": [{"text": item["content"]}]})

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent?key={self.settings.gemini_api_key}"
        )
        tools_called: list[str] = []
        collected_results: list[ToolResult] = []

        try:
            for _ in range(self.settings.max_tool_rounds):
                resp = httpx.post(
                    url,
                    json={
                        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                        "contents": contents,
                        "tools": [{"functionDeclarations": declarations}],
                        "generationConfig": {"temperature": 0.1},
                    },
                    timeout=30.0,
                )
                resp.raise_for_status()
                candidate = resp.json()["candidates"][0]["content"]
                parts = candidate.get("parts", [])
                fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
                if not fn_calls:
                    text = "\n".join(p.get("text", "") for p in parts if "text" in p).strip()
                    if not tools_called and self._looks_like_hardware_query(question):
                        return self._run_offline_planner(question, force_refresh=force_refresh)
                    return AssistantReply(
                        answer=text,
                        tool_calls_made=tools_called,
                        provider_used="gemini",
                        unknowns=self._extract_unknowns(collected_results),
                    )

                contents.append(candidate)
                response_parts: list[dict[str, Any]] = []
                for fc in fn_calls:
                    name = fc["name"]
                    args = fc.get("args") or {}
                    res = self._safe_dispatch(name, args, use_cache=not force_refresh)
                    tools_called.append(name)
                    collected_results.append(res)
                    response_parts.append(
                        {
                            "functionResponse": {
                                "name": name,
                                "response": json.loads(res.model_dump_json()),
                            }
                        }
                    )
                contents.append({"role": "user", "parts": response_parts})
        except Exception:
            return self._run_offline_planner(question, force_refresh=force_refresh)

        return self._run_offline_planner(question, force_refresh=force_refresh)

    def _safe_dispatch(self, name: str, args: dict[str, Any], *, use_cache: bool) -> ToolResult:
        try:
            return self.dispatcher.call_tool(name, args, use_cache=use_cache)
        except SecurityViolationError as exc:
            return ToolResult(tool_name=name, status=ToolStatus.ERROR, error=str(exc))

    @staticmethod
    def _try_extract_inline_tool_call(text: str) -> dict[str, Any] | None:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except ValueError:
            return None
        if isinstance(obj, dict) and "name" in obj:
            return {"name": obj["name"], "arguments": obj.get("arguments", {})}
        return None

    @staticmethod
    def _looks_like_hardware_query(text: str) -> bool:
        low = text.lower()
        keywords = (
            "ram", "memory", "dimm", "slot", "cpu", "processor", "core", "thread",
            "ssd", "hdd", "nvme", "disk", "storage", "drive", "gpu", "graphics",
            "nvidia", "amd", "intel", "battery", "charge", "wifi", "ethernet",
            "network", "temp", "thermal", "bios", "motherboard", "board", "laptop",
            "distro", "kernel", "upgrade", "driver", "vram", "spec", "hardware",
        )
        return any(k in low for k in keywords)

    @staticmethod
    def _extract_unknowns(results: list[ToolResult]) -> list[str]:
        unknowns: list[str] = []
        for res in results:
            for gap in res.gaps:
                unknowns.append(f"{gap.resource}: {gap.reason}")
            if res.error:
                unknowns.append(f"{res.tool_name}: {res.error}")
        return unknowns

    @staticmethod
    def _has_any_term(text: str, terms: tuple[str, ...]) -> bool:
        return any(re.search(rf"\b{re.escape(t)}\b", text) for t in terms)

    def _plan_offline_tools(self, question: str) -> tuple[list[str], str | None]:
        low = question.lower()
        out_of_scope_hints = (
            "warranty", "price", "cost", "color", "colour", "weight",
            "refresh rate", "hz", "screen size", "webcam", "bluetooth version",
        )
        if self._has_any_term(low, out_of_scope_hints):
            return [], self.last_topic

        selected: list[str] = []

        if self._has_any_term(low, ("ram", "memory", "dimm", "ddr", "ddr4", "ddr5", "swap", "slot", "slots")):
            selected.append("inspect_memory")
        if self._has_any_term(low, ("ssd", "hdd", "nvme", "storage", "disk", "drive", "drives", "partition", "partitions", "space")):
            selected.append("inspect_storage")
        if self._has_any_term(low, ("gpu", "gpus", "graphics", "vram", "nvidia", "radeon", "geforce", "rtx", "display adapter")):
            selected.append("inspect_gpu")
        if self._has_any_term(low, ("cpu", "processor", "core", "cores", "thread", "threads", "clock", "cache", "virtualization", "vt-x", "svm")):
            selected.append("inspect_cpu")
        if self._has_any_term(low, ("battery", "charge", "cycle", "cycles", "health", "wh", "power")):
            selected.append("inspect_battery")
        if self._has_any_term(low, ("wifi", "wi-fi", "ethernet", "network", "nic", "lan")):
            selected.append("inspect_network")
        if self._has_any_term(low, ("temp", "temperature", "temperatures", "hot", "thermal", "thermals", "overheat")):
            selected.append("inspect_thermals")
        if self._has_any_term(low, ("laptop", "model", "board", "motherboard", "bios", "distro", "os", "kernel", "vendor")):
            selected.append("inspect_system_board")

        if self._has_any_term(low, ("overview", "summary", "everything", "all specs", "full spec")):
            selected = [
                "inspect_system_board",
                "inspect_cpu",
                "inspect_memory",
                "inspect_storage",
                "inspect_gpu",
                "inspect_battery",
            ]

        # Resolve short follow-ups ("and how fast is it?", "can I upgrade it?", "what driver?")
        if not selected and self.last_topic:
            if self._has_any_term(low, ("upgrade", "add more", "how much", "fast", "speed", "driver", "capacity", "more", "what about it")):
                selected = [self.last_topic]

        primary_topic = selected[0] if selected else self.last_topic
        return list(dict.fromkeys(selected)), primary_topic

    def _run_offline_planner(self, question: str, *, force_refresh: bool) -> AssistantReply:
        planned, primary_topic = self._plan_offline_tools(question)

        if not planned:
            return AssistantReply(
                answer=(
                    "I don't know — my allowlisted read-only Linux inspection tools cover CPU, "
                    "memory/RAM slots, storage drives, GPUs, battery, motherboard/BIOS/OS, network "
                    "interfaces, and thermal sensors, and cannot inspect external or unexposed details like that."
                ),
                tool_calls_made=[],
                provider_used="offline",
            )

        if primary_topic:
            self.last_topic = primary_topic

        results: dict[str, ToolResult] = {}
        for tool_name in planned:
            results[tool_name] = self._safe_dispatch(
                tool_name, {}, use_cache=not force_refresh
            )

        answer = self._synthesize_grounded_answer(question, results)
        return AssistantReply(
            answer=answer,
            tool_calls_made=list(results.keys()),
            provider_used="offline",
            unknowns=self._extract_unknowns(list(results.values())),
        )

    def _synthesize_grounded_answer(
        self, question: str, results: dict[str, ToolResult]
    ) -> str:
        low = question.lower()
        parts: list[str] = []

        for tool_name, res in results.items():
            if res.status == ToolStatus.UNSUPPORTED_OS:
                parts.append(
                    f"Cannot inspect live hardware here ({res.error}). "
                    "Run on a Linux laptop or pass '--demo' with a Linux snapshot."
                )
                continue
            if res.status == ToolStatus.ERROR and not res.data:
                parts.append(f"I couldn't read {tool_name}: {res.error}")
                continue

            if tool_name == "inspect_memory":
                parts.append(self._format_memory_answer(low, res))
            elif tool_name == "inspect_storage":
                parts.append(self._format_storage_answer(low, res))
            elif tool_name == "inspect_gpu":
                parts.append(self._format_gpu_answer(res))
            elif tool_name == "inspect_cpu":
                parts.append(self._format_cpu_answer(res))
            elif tool_name == "inspect_battery":
                parts.append(self._format_battery_answer(res))
            elif tool_name == "inspect_system_board":
                parts.append(self._format_system_answer(res))
            elif tool_name == "inspect_network":
                parts.append(self._format_network_answer(res))
            elif tool_name == "inspect_thermals":
                parts.append(self._format_thermals_answer(res))

        return "\n\n".join(p for p in parts if p)

    @staticmethod
    def _format_memory_answer(low: str, res: ToolResult) -> str:
        d = res.data
        total_gib = d.get("total_gib")
        avail_gib = d.get("available_gib")
        installed_gb = d.get("installed_physical_gb")
        slots_used = d.get("slots_used")
        slots_total = d.get("slots_total")
        slots_free = d.get("slots_free")
        max_cap = d.get("max_capacity_gb")
        per_slot = d.get("per_slot_max_gb")
        max_addable = d.get("max_addable_stick_gb")
        dimms = [m for m in d.get("dimms", []) if m.get("populated")]

        lines: list[str] = []
        if slots_used is not None and slots_total is not None and installed_gb is not None:
            installed_label = f"{int(installed_gb) if float(installed_gb).is_integer() else installed_gb} GB"
            base = f"You have {installed_label} installed in {slots_used} of {slots_total} slots"
            if total_gib is not None:
                base += f" ({total_gib} GiB usable by Linux"
                if avail_gib is not None:
                    base += f", {avail_gib} GiB currently available"
                base += ")"
            base += "."
            lines.append(base)
        elif total_gib is not None:
            line = f"You have {total_gib} GiB of RAM"
            if avail_gib is not None:
                line += f" ({avail_gib} GiB currently available)"
            line += "."
            lines.append(line)
        else:
            lines.append("I could not determine the installed RAM.")

        if dimms:
            dimm_desc = []
            for m in dimms:
                sz = m.get("size_gb")
                sz_txt = f"{int(sz) if sz and float(sz).is_integer() else sz} GB" if sz else "unknown size"
                mtype = m.get("mem_type") or "RAM"
                spd = m.get("configured_speed_mts") or m.get("speed_mts")
                spd_txt = f" @ {spd} MT/s" if spd else ""
                dimm_desc.append(f"{m.get('locator')}: {sz_txt} {mtype}{spd_txt}")
            lines.append("Installed modules: " + "; ".join(dimm_desc) + ".")

        if max_cap is not None and slots_total is not None:
            cap_txt = f"{int(max_cap) if float(max_cap).is_integer() else max_cap} GB"
            if slots_free == 0:
                lines.append(
                    f"The board supports up to {cap_txt}, and all {slots_total} slots are occupied "
                    "(upgrading would require replacing an existing module)."
                )
            elif max_addable is not None:
                add_txt = f"{int(max_addable) if float(max_addable).is_integer() else max_addable} GB"
                per_txt = (
                    f" ({int(per_slot) if float(per_slot).is_integer() else per_slot} GB per slot)"
                    if per_slot is not None
                    else ""
                )
                lines.append(
                    f"The board supports up to {cap_txt}{per_txt}, so you can add a stick of up to {add_txt}."
                )
        elif res.gaps:
            gap = res.gaps[0]
            if any(w in low for w in ("add", "upgrade", "slot", "max", "can i", "speed", "ddr")):
                lines.append(
                    f"I don't know the slot count, free slots, or board maximum capacity because '{gap.command}' "
                    f"could not run ({gap.reason}). {gap.remediation}"
                )
            else:
                lines.append(f"Note: DIMM slot details were skipped ({gap.reason}).")

        if "swap" in low and d.get("swap_total_gib") is not None:
            swap_total = d.get("swap_total_gib")
            swap_free = d.get("swap_free_gib")
            swap_txt = f"Swap: {swap_total} GiB total"
            if swap_free is not None:
                swap_txt += f" ({swap_free} GiB free)"
            lines.append(swap_txt + ".")

        return " ".join(lines)

    @staticmethod
    def _format_storage_answer(low: str, res: ToolResult) -> str:
        devices = res.data.get("devices", [])
        if not devices:
            return "No physical storage devices were detected."

        has_nvme = bool(res.data.get("has_nvme"))
        lines: list[str] = []
        if "nvme" in low:
            if has_nvme:
                nvmes = [d for d in devices if d.get("drive_kind") == "nvme_ssd"]
                names = ", ".join(
                    f"{d.get('name')} ({d.get('model') or 'NVMe drive'}, {d.get('size_gb')} GB)"
                    for d in nvmes
                )
                lines.append(f"Yes, you have an NVMe SSD: {names}.")
            else:
                lines.append("No, none of the detected physical drives use NVMe.")

        for dev in devices:
            kind_map = {
                "nvme_ssd": "NVMe SSD",
                "sata_ssd": "SATA SSD",
                "hdd": "HDD (spinning)",
                "emmc": "eMMC",
                "removable": "Removable",
            }
            kind = kind_map.get(dev.get("drive_kind", "unknown"), "Drive")
            model = dev.get("model") or "Unknown model"
            size_gb = dev.get("size_gb")
            size_txt = f"{size_gb} GB" if size_gb is not None else "unknown size"
            parts_txt = ""
            mps = []
            for p in dev.get("partitions", []):
                mps.extend(p.get("mountpoints", []))
            if mps:
                parts_txt = f" [mounted: {', '.join(mps)}]"
            lines.append(f"- /dev/{dev.get('name')}: {model} ({kind}, {size_txt}){parts_txt}")

        return "\n".join(lines)

    @staticmethod
    def _format_gpu_answer(res: ToolResult) -> str:
        gpus = res.data.get("gpus", [])
        if not gpus:
            return "No GPUs were detected from lspci or /sys/bus/pci."

        lines: list[str] = []
        for g in gpus:
            role = "integrated" if g.get("is_integrated") is True else (
                "discrete" if g.get("is_integrated") is False else "PCI"
            )
            vram = f", {g['vram_mb']} MB VRAM" if g.get("vram_mb") else ""
            drv = f", driver: {g['driver']}" if g.get("driver") else ""
            lines.append(f"- {g.get('name')} ({role}{vram}{drv})")
        return "Detected GPU(s):\n" + "\n".join(lines)

    @staticmethod
    def _format_cpu_answer(res: ToolResult) -> str:
        d = res.data
        model = d.get("model_name") or "Unknown CPU"
        cores = d.get("physical_cores")
        threads = d.get("logical_threads")
        arch = d.get("architecture")
        max_mhz = d.get("max_mhz") or d.get("base_mhz")
        virt = d.get("virtualization")

        details: list[str] = []
        if cores is not None and threads is not None:
            details.append(f"{cores} physical cores / {threads} threads")
        elif threads is not None:
            details.append(f"{threads} logical threads")
        if arch:
            details.append(str(arch))
        if max_mhz:
            details.append(f"up to {round(float(max_mhz) / 1000.0, 2)} GHz")
        if virt:
            details.append(f"virtualization: {virt}")
        if d.get("l3_cache"):
            details.append(f"L3 cache: {d['l3_cache']}")

        suffix = f" ({', '.join(details)})" if details else ""
        return f"CPU: {model}{suffix}."

    @staticmethod
    def _format_battery_answer(res: ToolResult) -> str:
        if not res.data.get("present"):
            return "No battery was found in /sys/class/power_supply."
        lines: list[str] = []
        for b in res.data.get("batteries", []):
            bits = [f"{b.get('name')}: {b.get('capacity_pct')}% ({b.get('status') or 'unknown'})"]
            if b.get("health_pct") is not None:
                bits.append(f"health {b['health_pct']}%")
            if b.get("energy_full_wh") is not None and b.get("energy_full_design_wh") is not None:
                bits.append(f"{b['energy_full_wh']} / {b['energy_full_design_wh']} Wh")
            if b.get("cycle_count") is not None:
                bits.append(f"{b['cycle_count']} cycles")
            lines.append(", ".join(bits))
        return "Battery: " + " | ".join(lines)

    @staticmethod
    def _format_system_answer(res: ToolResult) -> str:
        d = res.data
        machine = " ".join(x for x in (d.get("sys_vendor"), d.get("product_name")) if x) or "Unknown machine"
        board = " ".join(x for x in (d.get("board_vendor"), d.get("board_name")) if x)
        bits = [f"System: {machine}"]
        if board:
            bits.append(f"Board: {board}")
        if d.get("bios_version"):
            bits.append(f"BIOS: {d['bios_version']}")
        if d.get("os_name"):
            bits.append(f"OS: {d['os_name']}")
        if d.get("kernel_release"):
            bits.append(f"Kernel: {d['kernel_release']} ({d.get('architecture') or 'unknown'})")
        return " | ".join(bits)

    @staticmethod
    def _format_network_answer(res: ToolResult) -> str:
        ifaces = res.data.get("interfaces", [])
        if not ifaces:
            return "No non-loopback network interfaces found in /sys/class/net."
        lines = []
        for i in ifaces:
            drv = f", driver={i['driver']}" if i.get("driver") else ""
            spd = f", {i['speed_mbps']} Mbps" if i.get("speed_mbps") else ""
            lines.append(f"- {i['name']} ({i['kind']}, state={i.get('operstate') or 'unknown'}{spd}{drv})")
        return "Network interfaces:\n" + "\n".join(lines)

    @staticmethod
    def _format_thermals_answer(res: ToolResult) -> str:
        sensors = res.data.get("sensors", [])
        if not sensors:
            return "No thermal zone sensors found in /sys/class/thermal."
        lines = [
            f"- {s['zone']} ({s.get('sensor_type') or 'sensor'}): {s['temp_c']} C"
            for s in sensors
            if s.get("temp_c") is not None
        ]
        return "Thermal readings:\n" + ("\n".join(lines) if lines else "No numeric temperatures exposed.")
