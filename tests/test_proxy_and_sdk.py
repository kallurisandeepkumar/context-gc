"""End-to-end tests for ContextGC SDK and the drop-in OpenAI/Anthropic HTTP proxy router."""

from __future__ import annotations

import json
import unittest

from context_gc import (
    GCConfig,
    ProxyRouter,
    ProxySessionManager,
)


class TestProxyAndSDK(unittest.TestCase):
    def setUp(self) -> None:
        cfg = GCConfig(
            pricing_preset="anthropic_sonnet",
            protect_recent_turns=1,
            young_age_evict_turns=1,
            young_gen_max_tokens=1_200,
            ephemeral_min_tokens=80,
        )
        self.manager = ProxySessionManager(config=cfg, db_path=":memory:", dry_run=True)
        self.router = ProxyRouter(self.manager)

    def tearDown(self) -> None:
        self.manager.close()

    def _req(self, method: str, path: str, payload=None, headers=None):
        body = json.dumps(payload).encode("utf-8") if payload is not None else b""
        status, resp_hdrs, resp_bytes = self.router.handle_request(
            method=method,
            raw_path=path,
            headers=headers or {},
            body=body,
        )
        return status, json.loads(resp_bytes.decode("utf-8")), resp_hdrs

    def test_openai_proxy_multi_turn_gc_and_recall_endpoint(self) -> None:
        status, health, _ = self._req("GET", "/_gc/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        headers = {"X-Context-GC-Session": "proxy_test_1"}
        messages = [
            {"role": "system", "content": "You are an engineer.\n" * 180},
            {"role": "user", "content": "Inspect app.py and fix bug."},
            {
                "role": "assistant",
                "content": "Reading app.py",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": "app.py"})},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "read_file",
                "content": "OLD_APP_V1_BODY\n" * 200,
            },
        ]

        # Turn 1
        s1, _, h1 = self._req(
            "POST",
            "/v1/chat/completions",
            payload={"model": "gpt-4o", "messages": messages},
            headers=headers,
        )
        self.assertEqual(s1, 200)
        self.assertEqual(h1.get("X-Context-GC-Session"), "proxy_test_1")

        # Turn 2: re-read app.py -> Turn 1 read_file is superseded and offloaded!
        messages = messages + [
            {
                "role": "assistant",
                "content": "Re-reading app.py after edit.",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": "app.py"})},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_2",
                "name": "read_file",
                "content": "NEW_APP_V2_BODY\n" * 180,
            },
        ]
        s2, body2, _ = self._req(
            "POST",
            "/v1/chat/completions",
            payload={"model": "gpt-4o", "messages": messages},
            headers=headers,
        )
        self.assertEqual(s2, 200)
        opt_msgs = body2["context_gc"]["optimized_messages"]
        self.assertTrue(any("[GC: offloaded" in m["content"] for m in opt_msgs))
        self.assertTrue(any("NEW_APP_V2_BODY" in m["content"] for m in opt_msgs))

        # Inspect heap via /_gc/heap
        sh, heap_json, _ = self._req("GET", "/_gc/heap?session_id=proxy_test_1")
        self.assertEqual(sh, 200)
        evicted_objs = [o for o in heap_json["objects"] if o["cold_ref_id"]]
        self.assertGreaterEqual(len(evicted_objs), 1)
        ref_id = evicted_objs[0]["cold_ref_id"]

        # Page-fault recall via HTTP /_gc/recall/<ref_id>
        short_id = ref_id.replace("mem://", "")
        sr, recall_json, _ = self._req("GET", f"/_gc/recall/{short_id}")
        self.assertEqual(sr, 200)
        self.assertIn("OLD_APP_V1_BODY", recall_json["content"])

        # Check aggregate /_gc/stats
        ss, stats_json, _ = self._req("GET", "/_gc/stats")
        self.assertEqual(ss, 200)
        self.assertEqual(stats_json["active_sessions"], 1)
        self.assertGreater(stats_json["aggregate"]["total_tokens_reclaimed"], 200)

    def test_anthropic_proxy_endpoint(self) -> None:
        headers = {"X-Context-GC-Session": "anth_test_1"}
        payload = {
            "model": "claude-sonnet-4",
            "system": "System instructions.",
            "messages": [{"role": "user", "content": "Hello Claude."}],
        }
        status, body, resp_hdrs = self._req("POST", "/v1/messages", payload=payload, headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(body["type"], "message")
        self.assertEqual(resp_hdrs.get("X-Context-GC-Session"), "anth_test_1")


if __name__ == "__main__":
    unittest.main()
