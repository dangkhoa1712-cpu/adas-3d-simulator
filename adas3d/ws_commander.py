"""WebSocket command channel to the ESP32 (ws://192.168.4.1:81).

Deliberately knows NOTHING about the virtual vehicle or the 3D scene: it only sends the
operator/test commands it is given. KEEP is produced by its own timer inside this thread's
asyncio loop, never by the render loop, and only while forward is actually held.

Allowed commands are a whitelist taken from the real firmware (processCommand).
"""
from __future__ import annotations

import asyncio
import queue
import secrets
import threading
from typing import Callable

from . import clock

ALLOWED = ("DEMO", "MODE", "DRIVE", "SPEED", "STEER", "STOP", "GET_STATE", "PING")


def validate_command(cmd: str) -> str:
    cmd = cmd.strip()
    name = cmd.split(",", 1)[0].upper()
    if name == "KEEP":
        raise ValueError("KEEP is generated internally while forward is held")
    if name not in ALLOWED:
        raise ValueError(f"command {name!r} not allowed from the test laptop")
    if "\n" in cmd or "\r" in cmd or len(cmd) > 64:
        raise ValueError("bad command")
    return cmd


class WsCommander:
    def __init__(self, url: str, keep_interval_ms: int = 200, connect_timeout_s: float = 3.0,
                 on_event: Callable[[dict], None] | None = None, log=None):
        self.url = url
        self.keep_interval = keep_interval_ms / 1000.0
        self.connect_timeout = connect_timeout_s
        self.on_event = on_event or (lambda e: None)
        self.status = "closed"           # closed | connecting | open | error: <msg>
        self._q: "queue.Queue[str]" = queue.Queue()
        self._hold = threading.Event()   # set only while forward is really held
        self._want_open = threading.Event()
        self._drop = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.sent_log: list[tuple[float, str]] = []
        self.keep_count = 0
        self.log = log                   # optional ControlLog: every frame with time, session id, seq
        self.session: str | None = None  # new random id on every connection
        self.epoch = 0                   # +1 per connection: the app clears driver inputs when it changes
        self.seq = 0

    # ---- public API (thread-safe) ---------------------------------
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._thread_main, name="ws-commander", daemon=True)
        self._thread.start()

    def connect(self):
        self._drop.clear()
        self._want_open.set()
        self.start()

    def disconnect(self):
        """Stop KEEP and close the socket (also used by case M8)."""
        self._hold.clear()
        self._want_open.clear()
        self._drop.set()

    def pause_keep(self):
        """Stop sending KEEP but keep the socket open (case M8: manual timeout)."""
        self._hold.clear()

    def shutdown(self):
        self.disconnect()
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    @property
    def connected(self) -> bool:
        return self.status == "open"

    @property
    def holding(self) -> bool:
        return self._hold.is_set()

    def send(self, cmd: str) -> float:
        """Queue a command; returns laptop monotonic time of queueing."""
        cmd = validate_command(cmd)
        name = cmd.split(",", 1)[0].upper()
        if name == "DRIVE":
            arg = cmd.split(",")[1].strip().upper() if "," in cmd else ""
            if arg == "F":
                self._hold.set()          # forward is now actively requested
            else:
                self._hold.clear()
        elif name in ("STOP", "DEMO"):
            self._hold.clear()
        t = clock.now()
        self._q.put(cmd)
        return t

    # ---- internals -------------------------------------------------
    def _thread_main(self):
        try:
            asyncio.run(self._main())
        except Exception as exc:  # noqa: BLE001
            self.status = f"error: {exc}"

    async def _main(self):
        import websockets
        while not self._stop.is_set():
            if not self._want_open.is_set():
                self.status = "closed"
                await asyncio.sleep(0.05)
                continue
            self.status = "connecting"
            try:
                async with websockets.connect(self.url, open_timeout=self.connect_timeout,
                                              ping_interval=None, max_size=65536) as ws:
                    self._fresh_session()
                    self.status = "open"
                    self.on_event({"ev": "ws_open", "t": clock.now()})
                    await self._session(ws)
            except Exception as exc:  # noqa: BLE001
                self.status = f"error: {exc}"
                self._hold.clear()
                self.on_event({"ev": "ws_error", "t": clock.now(), "msg": str(exc)})
                await asyncio.sleep(1.0)
                continue
            self._hold.clear()
            self.on_event({"ev": "ws_closed", "t": clock.now()})
            if not self._want_open.is_set():
                self.status = "closed"

    def _fresh_session(self):
        """A new connection never inherits queued commands or a held forward from the previous one."""
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._hold.clear()
        self.session = secrets.token_hex(4)
        self.seq = 0
        self.epoch += 1
        if self.log:
            self.log.write({"dir": "ev", "ev": "open", "sid": self.session, "url": self.url})

    def _log_tx(self, cmd: str):
        self.seq += 1
        if self.log:
            self.log.write({"dir": "tx", "sid": self.session, "seq": self.seq, "cmd": cmd})

    async def _session(self, ws):
        async def drain():
            try:
                async for _ in ws:      # keeps ping/pong alive; content unused (USB is truth)
                    pass
            except Exception:  # noqa: BLE001
                pass

        reader = asyncio.create_task(drain())
        next_keep = clock.now() + self.keep_interval
        try:
            while not self._stop.is_set() and not self._drop.is_set() and not reader.done():
                try:
                    cmd = self._q.get_nowait()
                except queue.Empty:
                    cmd = None
                if cmd is not None:
                    await ws.send(cmd)
                    self._log_tx(cmd)
                    t = clock.now()
                    self.sent_log.append((t, cmd))
                    self.on_event({"ev": "cmd", "t": t, "cmd": cmd})
                    continue
                now = clock.now()
                if now >= next_keep:
                    next_keep = now + self.keep_interval
                    if self._hold.is_set():
                        await ws.send("KEEP")
                        self._log_tx("KEEP")
                        self.keep_count += 1
                await asyncio.sleep(0.005)
        finally:
            reader.cancel()
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
