from __future__ import annotations

import hashlib
import hmac
import secrets


def generate_api_key() -> str:
    return f"agnt_{secrets.token_urlsafe(24)}"


def generate_webhook_secret() -> str:
    return f"whsec_{secrets.token_hex(24)}"


def generate_domain_token(domain: str) -> str:
    digest = hashlib.sha256(f"{domain}:{secrets.token_hex(8)}".encode()).hexdigest()[:16]
    return f"agentnet-verify={digest}"


def hash_api_key(api_key: str, salt: str | None = None) -> str:
    use_salt = salt or secrets.token_hex(16)
    derived = hashlib.pbkdf2_hmac("sha256", api_key.encode("utf-8"), use_salt.encode("utf-8"), 100_000)
    return f"{use_salt}${derived.hex()}"


def verify_api_key(api_key: str, stored_hash: str) -> bool:
    try:
        salt, expected_hex = stored_hash.split("$", 1)
    except ValueError:
        return False
    derived = hashlib.pbkdf2_hmac("sha256", api_key.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return hmac.compare_digest(derived.hex(), expected_hex)


def sign_webhook_payload(secret: str, timestamp: str, body_bytes: bytes) -> str:
    signed_input = f"{timestamp}.".encode("utf-8") + body_bytes
    mac = hmac.new(secret.encode("utf-8"), signed_input, hashlib.sha256).hexdigest()
    return f"sha256={mac}"


def verify_webhook_signature(secret: str, timestamp: str, body_bytes: bytes, signature: str) -> bool:
    expected = sign_webhook_payload(secret, timestamp, body_bytes)
    return hmac.compare_digest(expected, signature)
