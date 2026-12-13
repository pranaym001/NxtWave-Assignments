from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hwqa.cli import build_assistant


def run_dialogue(profile: str, questions: list[str]) -> None:
    print(f"=== Profile: {profile} ===")
    assistant, sys_client = build_assistant(demo_profile=profile, provider="offline")
    print(f"Privacy: {assistant.privacy_summary()}\n")

    for q in questions:
        print(f"User: {q}")
        reply = assistant.ask(q)
        print(f"Assistant: {reply.answer}")
        print(f"  [tools={reply.tool_calls_made}]\n")

    print("Audit trail summary:")
    for entry in sys_client.audit_log:
        print(f"  - {entry.tool_name} -> {entry.source_kind}:{entry.target} ({entry.status.value})")
    print()


def main() -> None:
    run_dialogue(
        "ubuntu_thinkpad",
        [
            "Can I add more RAM, and how much?",
            "Is my SSD NVMe?",
            "and what about the GPU?",
            "How is my battery health?",
            "What is my screen refresh rate?",
        ],
    )
    run_dialogue(
        "restricted_root",
        [
            "Can I add more RAM, and how much?",
        ],
    )
    run_dialogue(
        "minimal_distro",
        [
            "What CPU and GPU do I have?",
            "Is my SSD NVMe?",
        ],
    )


if __name__ == "__main__":
    main()
