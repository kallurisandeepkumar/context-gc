"""Drop-in OpenAI & Anthropic HTTP Reverse Proxy with Generational Context GC.

Zero external dependencies (pure stdlib ThreadingHTTPServer + urllib.request).

Supported Endpoints:
  POST /v1/chat/completions   -> OpenAI Chat Completions (with automatic GC)
  POST /v1/messages           -> Anthropic Messages API (with automatic GC)
  GET  /_gc/health            -> Liveness check
  GET  /_gc/stats             -> Aggregate & per-session GC + KV-cache metrics
  GET  /_gc/heap?session_id=X -> Live Gen0 / Gen1 / Gen2 heap inspection
  GET  /_gc/recall/<ref_id>   -> Page-fault an evicted payload from Cold Store
"""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

from .cost_model import get_pricing_model
from .sdk import ContextGC
from .store import ColdStore
from .types import GCConfig, GCEvent


def _derive_session_id(headers: Dict[str, str], payload: Dict[str, Any]) -> str:
    """Resolve session ID from header or deterministically from leading conversation prefix."""
    explicit = headers.get("x-context-gc-session") or headers.get("x-session-id")
    if explicit:
        return explicit.strip()

    h = hashlib.sha256()
    if payload.get("system"):
        h.update(str(payload["system"]).encode("utf-8"))
    msgs = payload.get("messages", [])
    if isinstance(msgs, list):
        for m in msgs[:2]:
            if isinstance(m, dict):
                h.update(str(m.get("role", "")).encode("utf-8"))
                h.update(str(m.get("content", ""))[:256].encode("utf-8"))
    return f"auto_{h.hexdigest()[:12]}"


class ProxySessionManager:
    """Thread-safe registry of per-session ContextGC instances backed by a shared ColdStore."""

    def __init__(
        self,
        config: Optional[GCConfig] = None,
        db_path: str = ":memory:",
        upstream_openai: str = "https://api.openai.com",
        upstream_anthropic: str = "https://api.anthropic.com",
        dry_run: bool = False,
    ) -> None:
        self.config = config or GCConfig()
        self.pricing = get_pricing_model(self.config.pricing_preset)
        self.store = ColdStore(db_path)
        self.upstream_openai = upstream_openai.rstrip("/")
        self.upstream_anthropic = upstream_anthropic.rstrip("/")
        self.dry_run = dry_run
        self._lock = threading.RLock()
        self._sessions: Dict[str, ContextGC] = {}

    def get_or_create(self, session_id: str) -> ContextGC:
        with self._lock:
            gc = self._sessions.get(session_id)
            if gc is None:
                gc = ContextGC(
                    session_id=session_id,
                    config=self.config,
                    store=self.store,
                    pricing=self.pricing,
                )
                self._sessions[session_id] = gc
            return gc

    def get_session(self, session_id: str) -> Optional[ContextGC]:
        with self._lock:
            return self._sessions.get(session_id)

    def all_stats(self) -> Dict[str, Any]:
        with self._lock:
            per_session = {sid: gc.stats() for sid, gc in self._sessions.items()}
            total_reclaimed = sum(s["gc"]["total_tokens_reclaimed"] for s in per_session.values())
            total_input = sum(s["cache"]["total_input_tokens"] for s in per_session.values())
            total_cached = sum(s["cache"]["total_cached_tokens"] for s in per_session.values())
            return {
                "active_sessions": len(per_session),
                "pricing_preset": self.pricing.name,
                "dry_run": self.dry_run,
                "aggregate": {
                    "total_input_tokens": total_input,
                    "total_cached_tokens": total_cached,
                    "overall_cache_hit_ratio": round(
                        (total_cached / total_input) if total_input > 0 else 0.0, 4
                    ),
                    "total_tokens_reclaimed": total_reclaimed,
                    "cold_store": self.store.stats(),
                },
                "sessions": per_session,
            }

    def close(self) -> None:
        self.store.close()


def _format_events_header(events: List[GCEvent]) -> str:
    if not events:
        return "none"
    return ",".join(
        f"{e.phase.value}:evicted={e.objects_evicted}:promoted={e.objects_promoted}"
        for e in events
    )


class ProxyRouter:
    """Transport-agnostic HTTP router for context-gc (used by HTTPServer and in-process tests)."""

    def __init__(self, manager: ProxySessionManager) -> None:
        self.manager = manager

    def _forward_json(
        self,
        url: str,
        payload: Dict[str, Any],
        forward_headers: Dict[str, str],
    ) -> Tuple[int, Dict[str, str], bytes]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        for k, v in forward_headers.items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                resp_body = resp.read()
                resp_headers = {
                    "Content-Type": resp.headers.get("Content-Type", "application/json")
                }
                return resp.status, resp_headers, resp_body
        except urllib.error.HTTPError as err:
            return err.code, {"Content-Type": "application/json"}, err.read()
        except Exception as exc:
            err_body = json.dumps({"error": f"Upstream proxy error: {exc}"}).encode("utf-8")
            return 502, {"Content-Type": "application/json"}, err_body

    @staticmethod
    def _json_response(
        status: int,
        body: Dict[str, Any],
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdrs = {"Content-Type": "application/json"}
        if extra_headers:
            hdrs.update(extra_headers)
        return status, hdrs, raw

    def handle_request(
        self,
        method: str,
        raw_path: str,
        headers: Optional[Dict[str, str]] = None,
        body: bytes = b"",
    ) -> Tuple[int, Dict[str, str], bytes]:
        """Dispatch a single HTTP request and return (status, headers, body_bytes)."""
        parsed = urllib.parse.urlparse(raw_path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        lower_headers = {k.lower(): v for k, v in (headers or {}).items()}
        verb = method.upper()

        if verb == "GET":
            if path == "/_gc/health":
                return self._json_response(200, {"status": "ok", "service": "context-gc-proxy"})

            if path == "/_gc/stats":
                return self._json_response(200, self.manager.all_stats())

            if path == "/_gc/heap":
                sid = (qs.get("session_id") or [""])[0]
                gc = self.manager.get_session(sid) if sid else None
                if gc is None:
                    return self._json_response(
                        404,
                        {
                            "error": f"Session '{sid}' not found",
                            "available_sessions": list(self.manager.all_stats()["sessions"].keys()),
                        },
                    )
                return self._json_response(
                    200,
                    {
                        "session_id": sid,
                        "stats": gc.stats(),
                        "objects": [o.summary_dict() for o in gc.heap.objects],
                    },
                )

            if path.startswith("/_gc/recall/"):
                ref_id = urllib.parse.unquote(path[len("/_gc/recall/"):])
                if not ref_id.startswith("mem://"):
                    ref_id = f"mem://{ref_id}"
                rec = self.manager.store.recall(ref_id)
                if rec is None:
                    return self._json_response(404, {"error": f"Cold object '{ref_id}' not found"})
                return self._json_response(200, rec.to_dict(include_content=True))

            return self._json_response(404, {"error": f"Unknown path: {path}"})

        if verb == "POST":
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
                if not isinstance(payload, dict):
                    return self._json_response(400, {"error": "JSON body must be an object"})
            except Exception as exc:
                return self._json_response(400, {"error": f"Invalid JSON: {exc}"})

            session_id = _derive_session_id(lower_headers, payload)
            gc = self.manager.get_or_create(session_id)

            if path == "/v1/chat/completions":
                raw_msgs = payload.get("messages", [])
                if not isinstance(raw_msgs, list):
                    return self._json_response(400, {"error": "'messages' must be a list"})

                tokens_before = gc.heap.token_counter.count_messages(raw_msgs)
                opt_msgs, opt_tools, events, cost = gc.optimize_openai_messages(
                    raw_msgs,
                    tools=payload.get("tools"),
                )
                out_payload = dict(payload)
                out_payload["messages"] = opt_msgs
                if opt_tools is not None:
                    out_payload["tools"] = opt_tools

                gc_headers = {
                    "X-Context-GC-Session": session_id,
                    "X-Context-GC-Events": _format_events_header(events),
                    "X-Context-GC-Tokens-Before": str(tokens_before),
                    "X-Context-GC-Tokens-After": str(cost.total_input_tokens),
                    "X-Context-GC-Cache-Hit-Ratio": f"{cost.cache_hit_ratio:.3f}",
                }

                if self.manager.dry_run:
                    mock_resp = {
                        "id": f"chatcmpl-gc-{session_id}",
                        "object": "chat.completion",
                        "model": payload.get("model", "dry-run"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": (
                                        f"[context-gc dry-run] Optimized {tokens_before} -> "
                                        f"{cost.total_input_tokens} tokens "
                                        f"(cache hit {cost.cache_hit_ratio * 100:.1f}%)."
                                    ),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": cost.total_input_tokens,
                            "completion_tokens": 32,
                            "total_tokens": cost.total_input_tokens + 32,
                        },
                        "context_gc": {
                            "session_id": session_id,
                            "optimized_messages": opt_msgs,
                            "events": [e.phase.value for e in events],
                            "stats": gc.stats(),
                        },
                    }
                    return self._json_response(200, mock_resp, extra_headers=gc_headers)

                fwd_headers: Dict[str, str] = {}
                for h_name in ("authorization", "openai-organization", "openai-project"):
                    if h_name in lower_headers:
                        fwd_headers[h_name] = lower_headers[h_name]

                status, resp_hdrs, resp_bytes = self._forward_json(
                    f"{self.manager.upstream_openai}/v1/chat/completions",
                    out_payload,
                    fwd_headers,
                )
                merged_hdrs = dict(resp_hdrs)
                merged_hdrs.update(gc_headers)
                return status, merged_hdrs, resp_bytes

            if path == "/v1/messages":
                out_payload, events, cost = gc.optimize_anthropic_payload(payload)
                gc_headers = {
                    "X-Context-GC-Session": session_id,
                    "X-Context-GC-Events": _format_events_header(events),
                    "X-Context-GC-Tokens-After": str(cost.total_input_tokens),
                    "X-Context-GC-Cache-Hit-Ratio": f"{cost.cache_hit_ratio:.3f}",
                }

                if self.manager.dry_run:
                    mock_resp = {
                        "id": f"msg-gc-{session_id}",
                        "type": "message",
                        "role": "assistant",
                        "model": payload.get("model", "dry-run"),
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    f"[context-gc dry-run] Anthropic payload optimized to "
                                    f"{cost.total_input_tokens} tokens "
                                    f"(cache hit {cost.cache_hit_ratio * 100:.1f}%)."
                                ),
                            }
                        ],
                        "usage": {
                            "input_tokens": cost.total_input_tokens,
                            "output_tokens": 32,
                        },
                        "context_gc": {
                            "session_id": session_id,
                            "optimized_messages": out_payload.get("messages", []),
                            "events": [e.phase.value for e in events],
                        },
                    }
                    return self._json_response(200, mock_resp, extra_headers=gc_headers)

                fwd_headers = {}
                for h_name in ("x-api-key", "anthropic-version", "anthropic-beta"):
                    if h_name in lower_headers:
                        fwd_headers[h_name] = lower_headers[h_name]

                status, resp_hdrs, resp_bytes = self._forward_json(
                    f"{self.manager.upstream_anthropic}/v1/messages",
                    out_payload,
                    fwd_headers,
                )
                merged_hdrs = dict(resp_hdrs)
                merged_hdrs.update(gc_headers)
                return status, merged_hdrs, resp_bytes

            return self._json_response(404, {"error": f"Unsupported POST path: {path}"})

        return self._json_response(405, {"error": f"Method not allowed: {verb}"})


def _build_handler(router: ProxyRouter):
    class ContextGCProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _dispatch(self, method: str) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            body = self.rfile.read(length) if length > 0 else b""
            status, resp_hdrs, resp_bytes = router.handle_request(
                method=method,
                raw_path=self.path,
                headers=dict(self.headers.items()),
                body=body,
            )
            self.send_response(status)
            for k, v in resp_hdrs.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

    return ContextGCProxyHandler


class ContextGCProxyServer:
    """Lifecycle wrapper around ThreadingHTTPServer for CLI and live deployments."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8787,
        manager: Optional[ProxySessionManager] = None,
    ) -> None:
        self.manager = manager or ProxySessionManager()
        self.router = ProxyRouter(self.manager)
        handler_cls = _build_handler(self.router)
        self.httpd = ThreadingHTTPServer((host, port), handler_cls)
        self.host, self.port = self.httpd.server_address[:2]

    def serve_forever(self) -> None:
        try:
            self.httpd.serve_forever()
        finally:
            self.close()

    def start_background(self) -> threading.Thread:
        t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        t.start()
        return t

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.manager.close()
