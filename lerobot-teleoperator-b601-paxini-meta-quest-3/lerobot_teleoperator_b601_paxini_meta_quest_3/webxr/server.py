"""Background HTTPS/HTTP + WebSocket server for Meta Quest 3 WebXR streaming."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import ssl
import threading
import time
from pathlib import Path
from typing import Any

from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response

from ..kinematics.mapping import ControllerState
from .certs import ensure_self_signed_cert, get_local_lan_ips

logger = logging.getLogger(__name__)


class WebXRServer:
    """Thread-safe background WebXR HTTP(S) + WebSocket server."""

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = 8443,
        use_ssl: bool = True,
        cert_dir: str | Path | None = None,
        handedness: str = "right",
    ) -> None:
        self.host = host
        self.port = int(port)
        self.use_ssl = use_ssl
        self.cert_dir = cert_dir
        self.handedness = handedness

        self._html_bytes = (Path(__file__).resolve().parent / "index.html").read_bytes()
        self._lock = threading.Lock()
        self._state = ControllerState(handedness=handedness)
        self._status_payload: dict[str, Any] = {}
        self._status_seq = 0

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._ready_event = threading.Event()
        self._startup_error: BaseException | None = None
        self._active_clients: set[ServerConnection] = set()
        self._bound_port: int = self.port

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def scheme(self) -> str:
        return "https" if self.use_ssl else "http"

    @property
    def has_ws_client(self) -> bool:
        """True while at least one browser client has an open WebSocket connection."""
        with self._lock:
            return len(self._active_clients) > 0

    def connection_urls(self) -> list[str]:
        """Return WebXR URLs with Wi-Fi LAN IP addresses first, then localhost (USB adb)."""
        urls = [
            f"{self.scheme}://{ip}:{self._bound_port}/?hand={self.handedness}"
            for ip in get_local_lan_ips()
        ]
        urls.append(f"{self.scheme}://localhost:{self._bound_port}/?hand={self.handedness}")
        return urls

    def start(self, timeout: float = 5.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        # Prevent noisy per-handshake INFO logs from pushing the Quest 3 IP banner off-screen.
        ws_logger = logging.getLogger("websockets.server")
        if ws_logger.level == logging.NOTSET or ws_logger.level > logging.DEBUG:
            ws_logger.setLevel(logging.WARNING)
        self._ready_event.clear()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._run_thread,
            name="b601-paxini-webxr-server",
            daemon=True,
        )
        self._thread.start()
        if not self._ready_event.wait(timeout=timeout):
            raise TimeoutError("Timed out waiting for WebXR server to start.")
        if self._startup_error is not None:
            raise RuntimeError("WebXR server failed to start.") from self._startup_error

    def stop(self, timeout: float = 3.0) -> None:
        if self._loop is not None and self._stop_event is not None:
            try:
                self._loop.call_soon_threadsafe(self._stop_event.set)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        self._loop = None
        self._stop_event = None
        with self._lock:
            self._state.connected = False

    def get_state(self) -> ControllerState:
        with self._lock:
            s = self._state
            return ControllerState(
                connected=s.connected,
                timestamp=s.timestamp,
                handedness=s.handedness,
                pos=s.pos,
                quat_xyzw=s.quat_xyzw,
                ray_quat_xyzw=s.ray_quat_xyzw,
                head_pos=s.head_pos,
                head_quat_xyzw=s.head_quat_xyzw,
                grip=s.grip,
                trigger=s.trigger,
                thumbstick=s.thumbstick,
                button_a=s.button_a,
                button_b=s.button_b,
                button_stick=s.button_stick,
            )

    def inject_state(self, state: ControllerState) -> None:
        with self._lock:
            self._state = state

    def publish_status(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._status_payload = dict(payload)
            self._status_seq += 1

    def _build_ssl_context(self) -> ssl.SSLContext | None:
        if not self.use_ssl:
            return None
        cert_path, key_path = ensure_self_signed_cert(self.cert_dir)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
        return ctx

    def _process_request(self, connection: ServerConnection, request: Any) -> Response | None:
        path = request.path.split("?", 1)[0]
        if path == "/ws":
            return None

        if path in ("/", "/index.html"):
            headers = Headers(
                [
                    ("Content-Type", "text/html; charset=utf-8"),
                    ("Cache-Control", "no-store"),
                ]
            )
            return Response(200, "OK", headers, self._html_bytes)

        if path == "/health":
            state = self.get_state()
            body = json.dumps(
                {
                    "status": "ok",
                    "client_connected": state.connected,
                    "handedness": self.handedness,
                }
            ).encode("utf-8")
            return Response(200, "OK", Headers([("Content-Type", "application/json")]), body)

        return Response(
            404,
            "Not Found",
            Headers([("Content-Type", "text/plain; charset=utf-8")]),
            b"Not Found",
        )

    async def _status_sender_loop(self, websocket: ServerConnection) -> None:
        last_sent_seq = -1
        while True:
            await asyncio.sleep(1.0 / 15.0)
            with self._lock:
                seq = self._status_seq
                payload = self._status_payload
            if seq != last_sent_seq and payload:
                last_sent_seq = seq
                await websocket.send(json.dumps(payload))

    async def _ws_handler(self, websocket: ServerConnection) -> None:
        with self._lock:
            self._active_clients.add(websocket)
        logger.debug("Meta Quest 3 WebXR client connected from %s", websocket.remote_address)
        sender_task = asyncio.create_task(self._status_sender_loop(websocket))
        try:
            async for message in websocket:
                if not isinstance(message, str):
                    continue
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    continue

                if not isinstance(data, dict) or data.get("type") != "controller":
                    continue

                try:
                    pos = data.get("pos") or [0.0, 0.0, 0.0]
                    quat = data.get("quat") or [0.0, 0.0, 0.0, 1.0]
                    ray_quat = data.get("ray_quat")
                    head_pos = data.get("head_pos") or [0.0, 0.0, 0.0]
                    head_quat = data.get("head_quat") or [0.0, 0.0, 0.0, 1.0]
                    thumb = data.get("thumbstick") or [0.0, 0.0]

                    pos_t = (float(pos[0]), float(pos[1]), float(pos[2]))
                    quat_t = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
                    ray_t = (
                        (
                            float(ray_quat[0]),
                            float(ray_quat[1]),
                            float(ray_quat[2]),
                            float(ray_quat[3]),
                        )
                        if ray_quat is not None
                        else None
                    )
                    head_pos_t = (float(head_pos[0]), float(head_pos[1]), float(head_pos[2]))
                    head_quat_t = (
                        float(head_quat[0]),
                        float(head_quat[1]),
                        float(head_quat[2]),
                        float(head_quat[3]),
                    )
                    thumb_t = (float(thumb[0]), float(thumb[1]))
                    grip_v = float(data.get("grip", 0.0))
                    trig_v = float(data.get("trigger", 0.0))
                except (IndexError, TypeError, ValueError):
                    continue

                nums = (*pos_t, *quat_t, *head_pos_t, *head_quat_t, *thumb_t, grip_v, trig_v)
                if not all(math.isfinite(v) for v in nums) or (
                    ray_t is not None and not all(math.isfinite(v) for v in ray_t)
                ):
                    continue

                with self._lock:
                    self._state = ControllerState(
                        connected=True,
                        timestamp=time.monotonic(),
                        handedness=str(data.get("hand", self.handedness)),
                        pos=pos_t,
                        quat_xyzw=quat_t,
                        ray_quat_xyzw=ray_t,
                        head_pos=head_pos_t,
                        head_quat_xyzw=head_quat_t,
                        grip=grip_v,
                        trigger=trig_v,
                        thumbstick=thumb_t,
                        button_a=bool(data.get("button_a", False)),
                        button_b=bool(data.get("button_b", False)),
                        button_stick=bool(data.get("button_stick", False)),
                    )
        except ConnectionClosed:
            pass
        finally:
            sender_task.cancel()
            try:
                await sender_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
            with self._lock:
                self._active_clients.discard(websocket)
                if not self._active_clients:
                    self._state.connected = False
            logger.debug("Meta Quest 3 WebXR client disconnected.")

    async def _serve_forever(self) -> None:
        self._stop_event = asyncio.Event()
        ssl_ctx = self._build_ssl_context()
        async with serve(
            self._ws_handler,
            self.host,
            self.port,
            ssl=ssl_ctx,
            process_request=self._process_request,
            ping_interval=10,
            ping_timeout=10,
        ) as server:
            sockets = server.sockets
            if sockets:
                self._bound_port = sockets[0].getsockname()[1]
            self._ready_event.set()
            await self._stop_event.wait()

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve_forever())
        except BaseException as exc:
            self._startup_error = exc
            self._ready_event.set()
        finally:
            try:
                loop.close()
            except Exception:
                pass
