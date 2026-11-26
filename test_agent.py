import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from memory import Memory
from agent import parse_sse, consume

IST = ZoneInfo("Asia/Kolkata")


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "m.db")
        self.m = Memory(self.path)
        self.now = datetime(2026, 11, 26, 20, 52, tzinfo=IST)
        self.m.add("user", "What is the population of Iceland?", self.now - timedelta(days=1, hours=2))
        self.m.add("assistant", "About 390,000 people.", self.now - timedelta(days=1, hours=2))
        self.m.add("user", "Who won the cricket match?", self.now - timedelta(days=5))
        self.m.add("user", "Best pasta recipe?", self.now - timedelta(minutes=10))

    def test_yesterday(self):
        rows = self.m.recall("what did I ask yesterday?", now=self.now)
        self.assertEqual(len(rows), 2)
        self.assertIn("Iceland", rows[0][3])

    def test_keyword_across_time(self):
        rows = self.m.recall("what did I ask about cricket", now=self.now)
        self.assertEqual(len(rows), 1)
        self.assertIn("cricket", rows[0][3])

    def test_minutes_ago(self):
        rows = self.m.recall("what was that thing 10 minutes ago", now=self.now)
        self.assertTrue(any("pasta" in r[3] for r in rows))

    def test_recent_starts_with_user(self):
        self.assertEqual(self.m.recent(3)[0][1], "user")

    def test_timestamp_local(self):
        rows = self.m.recall("Iceland", now=self.now)
        self.assertIn("25 Nov 2026", self.m.format_recall(rows))

    def test_persists(self):
        self.assertEqual(len(Memory(self.path).recent(10)), 4)  # reopened DB still has every turn


class StreamTests(unittest.TestCase):
    def test_consume_text_and_sources(self):
        lines = [
            'data: {"candidates":[{"content":{"parts":[{"text":"Hel"}]}}]}',
            'data: {"candidates":[{"content":{"parts":[{"text":"lo"}]},"finishReason":"STOP",'
            '"groundingMetadata":{"groundingChunks":[{"web":{"uri":"https://a.com","title":"A"}},'
            '{"web":{"uri":"https://a.com","title":"A"}}]}}]}',
        ]
        seen = []
        text, sources, finish = consume(parse_sse(lines), seen.append)
        self.assertEqual((text, seen, finish), ("Hello", ["Hel", "lo"], "STOP"))
        self.assertEqual(sources, [("A", "https://a.com")])

    def test_thought_parts_hidden(self):
        lines = ['data: {"candidates":[{"content":{"parts":[{"text":"hmm","thought":true},{"text":"Hi"}]}}]}']
        self.assertEqual(consume(parse_sse(lines))[0], "Hi")

    def test_error_raises(self):
        with self.assertRaises(RuntimeError):
            consume(parse_sse(['data: {"error":{"message":"bad key"}}']))

    def test_answer_end_to_end(self):
        import io, agent
        class R(list):
            def __enter__(s): return s
            def __exit__(s, *a): pass
        sent = []
        def fake(payload, key):
            sent.append(payload)
            return R(['data: {"candidates":[{"content":{"parts":[{"text":"Paris."}]}}]}'])
        agent.open_stream = fake
        m = Memory(os.path.join(tempfile.mkdtemp(), "e.db"))
        out = io.StringIO()
        agent.answer("Capital of France?", m, "k", out)
        agent.answer("What did I ask a minute ago?", m, "k", out)
        self.assertEqual(len(sent[1]["contents"]), 3)  # user, model, new user
        self.assertEqual(sent[1]["tools"], [{"google_search": {}}])
        self.assertEqual(sent[1]["contents"][1]["role"], "model")


if __name__ == "__main__":
    unittest.main()
