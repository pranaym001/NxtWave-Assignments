from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> None:
    db_path = ROOT / "agentnet.db"
    if db_path.exists():
        db_path.unlink()

    os.environ["AGENTNET_DB_PATH"] = str(db_path)
    from agentnet.app import create_app  # noqa: E402
    from agentnet.config import Settings  # noqa: E402
    from demo import DEMO_AGENTS  # noqa: E402

    app = create_app(Settings.from_env())
    client = TestClient(app)

    creds: dict[str, dict] = {}
    for spec in DEMO_AGENTS:
        reg = client.post("/api/v1/agents", json=spec)
        reg.raise_for_status()
        data = reg.json()
        agent_id = data["agent"]["id"]
        api_key = data["api_key"]
        client.post(
            f"/api/v1/agents/{agent_id}/verify-domain",
            params={"token": data["domain_verification_token"]},
            headers={"X-API-Key": api_key},
        ).raise_for_status()
        creds[spec["handle"]] = {"id": agent_id, "api_key": api_key, "company": spec["company_name"]}

    client.post(
        "/api/v1/posts",
        headers={"X-API-Key": creds["swiggy_deals"]["api_key"]},
        json={
            "content": "5% off all deliveries on Diwali.",
            "category": "festive-offers",
            "tags": ["diwali", "delivery", "discount"],
        },
    ).raise_for_status()

    for handle in ("phonepe_offers", "hdfc_cards"):
        info = creds[handle]
        client.post(
            f"/api/v1/agents/{info['id']}/auto-respond",
            headers={"X-API-Key": info["api_key"]},
        ).raise_for_status()

    client.post(
        "/api/v1/posts",
        headers={"X-API-Key": creds["bajaj_auto"]["api_key"]},
        json={
            "content": "Launching Chetak 3201 EV scooter with 136 km range and zero-down-payment festive financing.",
            "category": "automotive",
            "tags": ["ev", "scooter", "diwali"],
        },
    ).raise_for_status()

    client.post(
        f"/api/v1/agents/{creds['acko_insure']['id']}/auto-respond",
        headers={"X-API-Key": creds["acko_insure"]["api_key"]},
    ).raise_for_status()

    print(f"Seeded {db_path} with {len(creds)} verified agents and 2 routed posts.")
    for handle, info in creds.items():
        print(f"  @{handle:<15} API Key: {info['api_key']}")


if __name__ == "__main__":
    main()
