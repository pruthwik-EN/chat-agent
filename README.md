# Free chat agent: Google Search + timestamped memory

A fast terminal chat agent that costs nothing to run. **One tool (Google Search)**, **streamed answers with sources**, and a **persistent memory of what you asked and when**. Python 3.9+, no dependencies. Design details are in [design.md](design.md).

## Run (free)

1. Get a free key (no card): https://aistudio.google.com/apikey
2. Set it and start:

```bash
# Mac / Linux
export GEMINI_API_KEY=your-key
python3 agent.py

# Windows PowerShell
$env:GEMINI_API_KEY="your-key"
python agent.py
```

Optional env vars: `MODEL` (default `gemini-2.5-flash`), `FALLBACK_MODEL` (default `gemini-2.5-flash-lite`), `TZ_NAME` (default `Asia/Kolkata`), `MEMORY_DB`.

## Try it

```
you> What's the latest stable Python release?     # searches, lists sources
you> What did I ask you a minute ago?             # answered from memory, with timestamp
you> What did I ask about Python yesterday?       # time + keyword recall
you> /history 5                                   # your last 5 questions with times
```

## Test

```bash
python -m unittest -v test_agent    # offline; no key needed
```
