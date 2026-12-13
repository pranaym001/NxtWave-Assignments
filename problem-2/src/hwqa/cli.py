from __future__ import annotations

import argparse
import sys

from hwqa.config import Settings, SudoPolicy
from hwqa.fixtures import DEMO_PROFILES, build_demo_backend
from hwqa.inspector import HardwareInspector
from hwqa.llm import HardwareAssistant
from hwqa.safety import LiveLinuxBackend, SafeSystemClient
from hwqa.tools import ToolDispatcher


def _cli_sudo_prompt(command_str: str) -> bool:
    try:
        answer = input(f"[permission] '{command_str}' requires root. Run once with sudo? [y/N]: ")
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}


def build_assistant(
    *,
    demo_profile: str | None = None,
    provider: str | None = None,
    allow_sudo_prompt: bool = False,
    include_identifiers: bool = False,
) -> tuple[HardwareAssistant, SafeSystemClient]:
    base = Settings.from_env()
    sudo_policy: SudoPolicy = "prompt" if allow_sudo_prompt else base.sudo_policy
    settings = Settings(
        llm_provider=provider or base.llm_provider,
        ollama_base_url=base.ollama_base_url,
        ollama_model=base.ollama_model,
        openai_api_key=base.openai_api_key,
        openai_model=base.openai_model,
        gemini_api_key=base.gemini_api_key,
        gemini_model=base.gemini_model,
        sudo_policy=sudo_policy,
        redact_identifiers=not include_identifiers,
        command_timeout_sec=base.command_timeout_sec,
        max_output_bytes=base.max_output_bytes,
        max_tool_rounds=base.max_tool_rounds,
    )
    backend = build_demo_backend(demo_profile) if demo_profile else LiveLinuxBackend()
    sys_client = SafeSystemClient(
        backend=backend,
        sudo_policy=settings.sudo_policy,
        redact_identifiers=settings.redact_identifiers,
        command_timeout_sec=settings.command_timeout_sec,
        max_output_bytes=settings.max_output_bytes,
        sudo_prompt_cb=_cli_sudo_prompt if allow_sudo_prompt else None,
    )
    inspector = HardwareInspector(sys_client)
    dispatcher = ToolDispatcher(inspector)
    return HardwareAssistant(dispatcher, settings), sys_client


def _print_audit(sys_client: SafeSystemClient) -> None:
    if not sys_client.audit_log:
        print("No system commands or virtual files have been accessed yet.")
        return
    print("\n--- Audit Log ---")
    for entry in sys_client.audit_log:
        note = f" ({entry.note})" if entry.note else ""
        print(
            f"[{entry.status.value}] {entry.tool_name} -> {entry.source_kind}: "
            f"{entry.target} [{entry.duration_ms}ms]{note}"
        )
    print("-----------------\n")


def run_chat(
    assistant: HardwareAssistant,
    sys_client: SafeSystemClient,
    *,
    show_tools: bool = False,
    demo_profile: str | None = None,
) -> int:
    source_label = f"Demo snapshot ({demo_profile})" if demo_profile else f"Live host ({sys.platform})"
    print("Linux Hardware Q&A Assistant (hwqa)")
    print(f"Target:   {source_label}")
    print(f"Privacy:  {assistant.privacy_summary()}")
    print("Commands: /summary, /audit, /privacy, /refresh, /clear, /help, /exit\n")

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"/exit", "/quit", "exit", "quit"}:
            return 0
        if cmd == "/help":
            print(
                "Commands:\n"
                "  /summary  - Show CPU, RAM, storage, GPU, and battery overview\n"
                "  /audit    - Print every allowlisted command & /proc|/sys read executed\n"
                "  /privacy  - Show active LLM provider and identifier redaction status\n"
                "  /refresh  - Clear cached tool results so the next query re-probes the OS\n"
                "  /clear    - Reset conversation history\n"
                "  /exit     - Quit\n"
            )
            continue
        if cmd == "/audit":
            _print_audit(sys_client)
            continue
        if cmd == "/privacy":
            print(assistant.privacy_summary())
            continue
        if cmd == "/refresh":
            assistant.dispatcher.clear_cache()
            print("Cleared tool cache; next question will re-inspect the system.")
            continue
        if cmd == "/clear":
            assistant.reset()
            print("Conversation history cleared.")
            continue

        query = "Give me a hardware overview summary" if cmd == "/summary" else user_input
        reply = assistant.ask(query)
        print(f"\nassistant> {reply.answer}")
        if show_tools and reply.tool_calls_made:
            print(f"[tools: {', '.join(reply.tool_calls_made)} | provider: {reply.provider_used}]")
        print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hwqa",
        description="Local-first Linux Hardware Q&A Assistant with read-only allowlisted tools.",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Ask a single question non-interactively and exit.",
    )
    parser.add_argument(
        "--demo",
        choices=DEMO_PROFILES,
        default=None,
        help="Run against a realistic Linux laptop fixture instead of the live host.",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "ollama", "openai", "gemini", "offline"),
        default=None,
        help="Select LLM backend (defaults to auto: local Ollama -> env API keys -> offline).",
    )
    parser.add_argument(
        "--allow-sudo-prompt",
        action="store_true",
        help="Prompt before running sudo for root-only read-only tools like dmidecode.",
    )
    parser.add_argument(
        "--include-identifiers",
        action="store_true",
        help="Disable default redaction of serial numbers, UUIDs, and MAC addresses.",
    )
    parser.add_argument(
        "--show-tools",
        action="store_true",
        help="Print which inspection tools were called after each reply.",
    )
    args = parser.parse_args(argv)

    assistant, sys_client = build_assistant(
        demo_profile=args.demo,
        provider=args.provider,
        allow_sudo_prompt=args.allow_sudo_prompt,
        include_identifiers=args.include_identifiers,
    )

    if args.ask:
        reply = assistant.ask(args.ask)
        print(reply.answer)
        if args.show_tools:
            print(f"\n[tools: {', '.join(reply.tool_calls_made)} | provider: {reply.provider_used}]")
            _print_audit(sys_client)
        return 0

    return run_chat(
        assistant,
        sys_client,
        show_tools=args.show_tools,
        demo_profile=args.demo,
    )


if __name__ == "__main__":
    raise SystemExit(main())
