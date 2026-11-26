"""Timestamped conversation memory backed by SQLite (standard library only).

Every turn is stored with a UTC timestamp. Two retrieval paths feed the model:
  1. recent(): the last N turns, replayed as normal chat messages.
  2. recall(): older turns relevant to the new question, matched by keywords
     and by time phrases such as "yesterday" or "last week".
"""
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

STOPWORDS = set(
    "a an the and or but if of to in on at for with about what when where who how why "
    "did do does i me my you your we it is are was were be been am this that these those "
    "ask asked tell told say said earlier before again please can could would should "
    "yesterday today last week month ago remember".split()
)


class Memory:
    def __init__(self, path="memory.db", tz="Asia/Kolkata"):
        self.tz = ZoneInfo(tz)
        self.db = sqlite3.connect(path)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS turns ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, "
            "role TEXT NOT NULL, content TEXT NOT NULL)"
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_turns_ts ON turns(ts)")
        self.db.commit()

    # ---- writing -------------------------------------------------------
    def add(self, role, content, ts=None):
        ts = (ts or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
        self.db.execute("INSERT INTO turns(ts, role, content) VALUES (?,?,?)", (ts, role, content))
        self.db.commit()

    # ---- reading -------------------------------------------------------
    def recent(self, n=8):
        rows = self.db.execute(
            "SELECT id, role, content FROM turns ORDER BY id DESC LIMIT ?", (n,)
        ).fetchall()
        rows.reverse()
        # The API needs the list to start with a user turn.
        while rows and rows[0][1] != "user":
            rows.pop(0)
        return rows  # (id, role, content)

    def fmt_ts(self, iso):
        return datetime.fromisoformat(iso).astimezone(self.tz).strftime("%a %d %b %Y, %H:%M")

    def time_window(self, text, now=None):
        """Return (start_utc, end_utc) if the text names a period, else None."""
        now = (now or datetime.now(self.tz)).astimezone(self.tz)
        t = text.lower()
        sod = now.replace(hour=0, minute=0, second=0, microsecond=0)
        if "yesterday" in t:
            start, end = sod - timedelta(days=1), sod
        elif "today" in t or "earlier today" in t:
            start, end = sod, sod + timedelta(days=1)
        elif "last week" in t:
            start, end = sod - timedelta(days=7), sod + timedelta(days=1)
        elif "last month" in t:
            start, end = sod - timedelta(days=30), sod + timedelta(days=1)
        else:
            m = re.search(r"(\d+)\s*(minute|hour|day|week)s?\s+ago", t)
            if not m:
                return None
            k, unit = int(m.group(1)), m.group(2)
            delta = {"minute": timedelta(minutes=k), "hour": timedelta(hours=k),
                     "day": timedelta(days=k), "week": timedelta(weeks=k)}[unit]
            start, end = now - delta - delta * 0.5, now - delta + delta * 0.5 + timedelta(minutes=1)
        return start.astimezone(timezone.utc).isoformat(), end.astimezone(timezone.utc).isoformat()

    @staticmethod
    def keywords(text):
        words = re.findall(r"[a-zA-Z0-9']{3,}", text.lower())
        return [w for w in words if w not in STOPWORDS]

    def recall(self, query, exclude_ids=(), limit=6, now=None):
        """Older turns relevant to `query`, as (id, ts, role, content)."""
        window = self.time_window(query, now)
        kws = self.keywords(query)
        sql, params = "SELECT id, ts, role, content FROM turns WHERE 1=1", []
        if window:
            sql += " AND ts >= ? AND ts < ?"
            params += list(window)
        rows = self.db.execute(sql + " ORDER BY id", params).fetchall()
        rows = [r for r in rows if r[0] not in set(exclude_ids)]

        def score(r):
            body = r[3].lower()
            return sum(body.count(k) for k in kws)

        if kws:
            scored = sorted(((score(r), r) for r in rows), key=lambda x: (-x[0], -x[1][0]))
            hits = [r for s, r in scored if s > 0]
            if not hits and window:  # time phrase but no keyword hit: show the period
                hits = rows
        else:
            hits = rows if window else []
        return sorted(hits[:limit], key=lambda r: r[0])

    def format_recall(self, rows, max_chars=500):
        out = []
        for _id, ts, role, content in rows:
            c = content if len(content) <= max_chars else content[:max_chars] + "..."
            out.append(f"[{self.fmt_ts(ts)}] {role}: {c}")
        return "\n".join(out)
