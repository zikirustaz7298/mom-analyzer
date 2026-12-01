"""Simple HMAC-signed cookie authentication for the MoM Web GUI."""

from __future__ import annotations

import hashlib
import hmac
import time
from typing import Optional

from fastapi import Request

SESSION_COOKIE_NAME = "mom_session"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days


def verify_credentials(username: str, password: str, expected_user: str, expected_pass: str) -> bool:
    user_ok = hmac.compare_digest(username.encode("utf-8"), expected_user.encode("utf-8"))
    pass_ok = hmac.compare_digest(password.encode("utf-8"), expected_pass.encode("utf-8"))
    return user_ok and pass_ok


def create_session_token(username: str, secret: str, now: Optional[int] = None) -> str:
    ts = int(now if now is not None else time.time())
    payload = f"{username}:{ts}"
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}:{sig}"


def verify_session_token(token: Optional[str], secret: str, expected_user: str, now: Optional[int] = None) -> bool:
    if not token:
        return False
    parts = token.split(":")
    if len(parts) != 3:
        return False
    username, ts_str, sig = parts
    if not hmac.compare_digest(username.encode("utf-8"), expected_user.encode("utf-8")):
        return False
    try:
        ts = int(ts_str)
    except ValueError:
        return False

    current_time = int(now if now is not None else time.time())
    if current_time - ts > SESSION_TTL_SECONDS or ts > current_time + 60:
        return False

    payload = f"{username}:{ts}"
    expected_sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected_sig)


def is_authenticated(request: Request, secret: str, expected_user: str) -> bool:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return verify_session_token(token, secret, expected_user)
