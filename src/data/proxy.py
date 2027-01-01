"""Auto-detect system proxy (env vars -> Windows registry -> direct)."""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional


def _normalize_proxy_url(raw: str) -> str:
    raw = raw.strip()
    if not raw:
        return ""
    if "://" in raw:
        return raw
    # Handle Windows registry multi-protocol format like "http=127.0.0.1:7897;https=127.0.0.1:7897"
    if "=" in raw:
        parts = {}
        for item in raw.split(";"):
            if "=" in item:
                k, v = item.split("=", 1)
                parts[k.strip().lower()] = v.strip()
        chosen = parts.get("https") or parts.get("http") or next(iter(parts.values()), "")
        if chosen and "://" not in chosen:
            return f"http://{chosen}"
        return chosen
    return f"http://{raw}"


def get_proxy_url() -> Optional[str]:
    """Return proxy URL string if detected, else None."""
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        val = os.environ.get(var)
        if val and val.strip():
            return _normalize_proxy_url(val)

    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
            ) as key:
                enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
                if enabled:
                    server, _ = winreg.QueryValueEx(key, "ProxyServer")
                    url = _normalize_proxy_url(str(server))
                    if url:
                        return url
        except OSError:
            pass

    return None


def get_requests_proxies() -> Optional[Dict[str, str]]:
    """Return requests-compatible proxies dict, or None for direct connection."""
    url = get_proxy_url()
    if not url:
        return None
    return {"http": url, "https": url}
