# Design

A terminal chat agent that runs **completely free**: Google's Gemini free tier with **Google Search as the one and only tool**, plus a timestamped memory of everything you asked. ~280 lines of Python, standard library only: nothing to install, no credit card.

## Goals and how each is met

| Goal | Decision |
|---|---|
| **Answer fast** | Default model `gemini-2.5-flash` (fast tier). Replies are **streamed** over SSE so words appear immediately. Google Search runs server-side inside the same request, so there is no extra client round-trip. If the model is rate-limited or overloaded (HTTP 429/5xx), the agent retries once and then falls back to the lighter `gemini-2.5-flash-lite` automatically, so free-tier limits do not break the chat. |
| **Get things right** | The prompt carries the current local date/time and tells the model when it must search (anything that may have changed, or that it is unsure of) and when it must not (stable facts, memory questions). It must never guess, must flag conflicting or unverifiable sources, and must name its sources. The sources Google actually grounded the answer on are also printed under the reply (`Sources:`), taken from the response metadata rather than from model text, so links cannot be invented. |
| **Remember what you asked, and when** | Every turn is stored in SQLite with a UTC timestamp. See below. `/history` prints your last questions with local times, without calling the model. |
| **One tool only** | Google Search is the only tool. Memory is deliberately *not* a tool: it is injected into the prompt before the model call, which saves a model round-trip and makes recall deterministic. |

## Architecture

```
you> question
   |
   v
Memory.recent(8)  ---- last 8 turns replayed as chat messages
Memory.recall(q)  ---- older turns matched by keyword and/or time phrase
   |
   v
systemInstruction = rules + current local time + recalled turns (with timestamps)
   |
   v
Gemini streamGenerateContent (tools = [google_search]) --> tokens printed as they arrive
   |                                                         + grounded sources listed
   v
Memory.add(user), Memory.add(assistant)
```

- `agent.py`: chat loop, SSE parser, streaming call with retry and model fallback, `/history`.
- `memory.py`: SQLite storage, time-phrase parsing, keyword retrieval.
- `test_agent.py`: offline tests for memory, stream parsing, sources, and a full fake-API turn (`python -m unittest`).

## Memory

- **Storage:** one table `turns(id, ts, role, content)`, `ts` in UTC ISO-8601, persisted in `memory.db`.
- **Two retrieval paths:**
  1. *Recent window:* last 8 messages verbatim, so follow-ups ("and in euros?") just work.
  2. *Recall:* older turns the new question points at. Understands `yesterday`, `today`, `last week`, `last month`, `N minutes/hours/days/weeks ago`, and ranks by keyword overlap. Both combine: "what did I ask about cricket yesterday" filters by day, then ranks by "cricket".
- **Timestamps shown to the model are local time** (`TZ_NAME`, default Asia/Kolkata).
- **Memory questions are answered from memory only.** The prompt forbids web search for them and requires "I have no record of that" when nothing matches.

## Trade-offs

- **Free tier over a bigger model.** Gemini Flash is fast and free; it is less strong at hard reasoning than paid frontier models. Set `MODEL` to change it.
- **Keyword recall, not embeddings.** Embeddings need another API call and latency. Keyword plus time filtering is instant, offline and predictable; paraphrases with no shared word can miss.
- **Only user text and final answers are stored**, not search results, keeping the database small and prompts short.
- **Hand-written streaming client** instead of an SDK, so the repo has zero dependencies and is easy to audit.

## Known limits

- The free tier has rate limits and daily quotas; heavy use may hit them (the fallback model softens this). Free-tier prompts may be used by Google to improve its products, so do not type secrets.
- Time phrases are English only; "last week" means the previous 7 days.
- Single user, single local database file.
- Answer quality is bounded by what search finds; that is why uncertainty must be flagged.
- Long histories are not summarized: the recent window plus up to 6 recalled turns are sent.
