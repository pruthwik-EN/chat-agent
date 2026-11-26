"""Free chat agent: Gemini (free tier) + Google Search as the ONE tool + timestamped memory.
Standard library only.

Run:  python agent.py
Env:  GEMINI_API_KEY (free from https://aistudio.google.com/apikey, no card needed)
      MODEL (default gemini-2.5-flash), FALLBACK_MODEL (default gemini-2.5-flash-lite), TZ_NAME
Commands inside the chat: /history [n]  show your last questions with times,  /help,  exit
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

from memory import Memory

BASE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
MODELS = [m for m in (os.environ.get("MODEL", "gemini-2.5-flash"),
                      os.environ.get("FALLBACK_MODEL", "gemini-2.5-flash-lite")) if m]
TZ_NAME = os.environ.get("TZ_NAME", "Asia/Kolkata")
HISTORY_TURNS = 8
RETRY_CODES = {429, 500, 502, 503, 504}

# The ONLY tool: Google Search grounding, run server-side by Google in the same request.
TOOLS = [{"google_search": {}}]

SYSTEM = """You are a fast, careful chat assistant. Your one tool is Google Search.

Current date/time: {now}.

Rules:
1. Answer directly for stable facts, math, writing and chit-chat. Do not search for those.
2. Search for anything that may have changed (news, prices, people in roles, versions, scores, laws, "latest", "current") or that you are unsure of.
3. Never guess. If sources conflict or you cannot verify, say so plainly and give what is known.
4. Lead with the answer, keep it short, and name the source for facts that came from search.
5. Questions about what the user asked before, or when, are answered ONLY from the chat history and the memory below. Quote the timestamp. If it is not there, say you have no record of it. Never search the web for these.

{recall}"""


def parse_sse(lines):
    """Yield the JSON payload of each `data:` line in an SSE stream."""
    for raw in lines:
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        line = line.strip()
        if line.startswith("data:"):
            try:
                yield json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue


def consume(events, on_text=None):
    """Fold Gemini stream chunks into (text, sources[(title, url)], finish_reason)."""
    text, sources, seen, finish = [], [], set(), None
    for d in events:
        if "error" in d:
            raise RuntimeError(d["error"].get("message", "stream error"))
        for cand in d.get("candidates", []):
            for part in cand.get("content", {}).get("parts", []):
                if part.get("text") and not part.get("thought"):
                    text.append(part["text"])
                    if on_text:
                        on_text(part["text"])
            for ch in cand.get("groundingMetadata", {}).get("groundingChunks", []):
                web = ch.get("web", {})
                if web.get("uri") and web["uri"] not in seen:
                    seen.add(web["uri"])
                    sources.append((web.get("title", web["uri"]), web["uri"]))
            finish = cand.get("finishReason", finish)
    return "".join(text), sources, finish


def open_stream(payload, api_key):
    """Open a streaming request, retrying once per model and falling back to a lighter model."""
    last = None
    for model in MODELS:
        req = urllib.request.Request(
            BASE.format(model=model), data=json.dumps(payload).encode(),
            headers={"content-type": "application/json", "x-goog-api-key": api_key})
        for attempt in range(2):
            try:
                return urllib.request.urlopen(req, timeout=60)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:300]
                last = RuntimeError(f"{model}: HTTP {e.code} {body}")
                if e.code not in RETRY_CODES:
                    raise last
                time.sleep(1.5 * (attempt + 1))
            except urllib.error.URLError as e:
                last = RuntimeError(f"network error: {e.reason}")
                time.sleep(1)
    raise last or RuntimeError("no model available")


def answer(question, mem, api_key, out=sys.stdout):
    """One user turn: stream the reply, print sources, store both sides in memory."""
    recent = mem.recent(HISTORY_TURNS)
    recalled = mem.recall(question, exclude_ids=[r[0] for r in recent])
    recall_txt = ("Relevant earlier turns from long-term memory (local time):\n"
                  + mem.format_recall(recalled)) if recalled else ""
    system = SYSTEM.format(now=datetime.now(ZoneInfo(TZ_NAME)).strftime("%A %d %B %Y, %H:%M %Z"),
                           recall=recall_txt)
    contents = [{"role": "user" if r == "user" else "model", "parts": [{"text": c}]}
                for _, r, c in recent]
    contents.append({"role": "user", "parts": [{"text": question}]})
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": contents, "tools": TOOLS,
        "generationConfig": {"maxOutputTokens": 1500, "temperature": 0.3},
    }

    def emit(s):
        out.write(s)
        out.flush()

    with open_stream(payload, api_key) as resp:
        reply, sources, _ = consume(parse_sse(resp), emit)
    reply = reply.strip()
    if sources:
        emit("\n\nSources:\n" + "\n".join(f"  - {t}: {u}" for t, u in sources[:5]))
    mem.add("user", question)
    if reply:
        mem.add("assistant", reply)
    return reply


def show_history(mem, n=10):
    rows = mem.db.execute("SELECT ts, content FROM turns WHERE role='user' ORDER BY id DESC LIMIT ?",
                          (n,)).fetchall()
    if not rows:
        print("No questions recorded yet.")
    for ts, content in reversed(rows):
        print(f"  [{mem.fmt_ts(ts)}] {content[:100]}")


def main():
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey). See README.md.")
    mem = Memory(os.environ.get("MEMORY_DB", "memory.db"), TZ_NAME)
    print(f"Chat agent ({MODELS[0]}). Commands: /history, /help, exit\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        if q.startswith("/history"):
            parts = q.split()
            show_history(mem, int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 10)
            print()
            continue
        if q == "/help":
            print("Ask anything. It searches the web when needed and remembers what you asked and when.\n"
                  "/history [n] lists your last questions with times. exit quits.\n")
            continue
        print("bot> ", end="")
        try:
            answer(q, mem, key)
        except Exception as e:  # keep the session alive on network/API errors
            print(f"[error] {e}", end="")
        print("\n")


if __name__ == "__main__":
    main()
