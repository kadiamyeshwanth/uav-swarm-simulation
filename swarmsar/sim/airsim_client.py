"""Single place that imports and connects to AirSim.

Importing ``airsim`` on Windows needs the selector event-loop policy set
first, and the RPC library it uses needs a msgpack compatibility shim (below).
Doing this once here keeps the rest of the code free of import-order tricks.
"""

from __future__ import annotations

import asyncio
import sys

import msgpack

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


# ── msgpack 1.x shim for msgpack-rpc-python ───────────────────────────────────
# The AirSim client talks to Unreal through msgpack-rpc-python (last released
# 2016), which builds its packer/unpacker with the pre-1.0 ``encoding=`` keyword.
# msgpack 1.x removed it. airsim always passes encoding="utf-8" for both, which
# in the old API meant:
#   Packer(encoding="utf-8")   → str packed as raw/str type, no bin type
#   Unpacker(encoding="utf-8") → str type decoded to Python str, maps with any key type
# The factories below give exactly that behaviour with the msgpack 1.x API.
def _is_old_api_call(kwargs) -> bool:
    return "encoding" in kwargs


if not getattr(msgpack, "_swarmsar_shim", False):
    _Packer, _Unpacker = msgpack.Packer, msgpack.Unpacker

    def _packer(*args, **kwargs):
        if _is_old_api_call(kwargs):
            enc = kwargs.pop("encoding")
            if enc not in (None, "utf-8", "utf8"):
                raise ValueError(f"unsupported msgpack encoding {enc!r}")
            kwargs.setdefault("use_bin_type", False)
        return _Packer(*args, **kwargs)

    def _unpacker(*args, **kwargs):
        if _is_old_api_call(kwargs):
            enc = kwargs.pop("encoding")
            kwargs.setdefault("raw", enc is None)
            kwargs.setdefault("strict_map_key", False)
        return _Unpacker(*args, **kwargs)

    msgpack.Packer, msgpack.Unpacker = _packer, _unpacker
    msgpack._swarmsar_shim = True

import airsim  # noqa: E402  (must come after the shim above)

__all__ = ["airsim", "connect"]


def connect(ip: str = "127.0.0.1", port: int = 41451, timeout_s: float = 60.0) -> "airsim.MultirotorClient":
    """Connect to a running AirSim instance.

    ``timeout_s`` is the per-RPC timeout. It must be longer than the slowest
    blocking command (e.g. ``moveToPositionAsync(...).join()`` climbing 25 m at
    3 m/s): on timeout msgpack-rpc returns silently, so a short value makes
    ``join()`` come back before the manoeuvre has finished. A simulator that is
    not running still fails immediately (connection refused).

    Raises ``ConnectionError`` with a clear message instead of exiting the
    process, so callers (tests, UIs) can decide what to do.
    """
    try:
        client = airsim.MultirotorClient(ip=ip, port=port, timeout_value=timeout_s)
        client.confirmConnection()
    except Exception as exc:  # msgpackrpc raises a variety of transport errors
        raise ConnectionError(
            f"Could not connect to AirSim at {ip}:{port}. "
            "Start the Unreal/AirSim map (in Play mode) and try again."
        ) from exc
    return client
