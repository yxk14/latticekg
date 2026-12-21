"""Step 3 shared helpers: paths, config, dates, and an OpenAI-compatible LLM client with a resumable cache.

Step 3 reads the data that step 2 built (step2/data/processed/*.pkl) and writes to step3/results/.
Set LKG3_SMOKE=1 to read step2's smoke data instead (no GPU or real data needed).
"""
import json, os, re, time, hashlib, sqlite3, threading, datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SMOKE = os.environ.get("LKG3_SMOKE") == "1"
CFG = json.load(open(ROOT / ("config_smoke.json" if SMOKE else "config.json")))
STEP2 = ROOT.parent / "step2"
PROC = STEP2 / ("data_smoke" if SMOKE else "data") / "processed"
EXPORT = STEP2 / ("data_smoke" if SMOKE else "data") / "export"
RES = ROOT / ("results_smoke" if SMOKE else "results")
WORK = ROOT / ("work_smoke" if SMOKE else "work")
for p in (RES, WORK):
    p.mkdir(parents=True, exist_ok=True)

DAY0 = dt.date(2000, 1, 1)


def to_date(n) -> str:
    return (DAY0 + dt.timedelta(days=int(n))).isoformat()


def month_name(n) -> str:
    return (DAY0 + dt.timedelta(days=int(n))).strftime("%B %Y")


def log(*a):
    print("[step3]", *a, flush=True)


def save_json(obj, name):
    json.dump(obj, open(RES / name, "w"), indent=1, default=str)


# ---------------------------------------------------------------- LLM client
ANSWER_RE = re.compile(r"\{[^{}]*\"answer\"[^{}]*\}", re.S)


def parse_answer(text: str):
    """Return (answer in {'yes','no','possible'} or None, probability or None)."""
    if not text:
        return None, None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for m in reversed(ANSWER_RE.findall(text)):
        try:
            d = json.loads(m)
            a = str(d.get("answer", "")).strip().lower()
            p = d.get("probability", d.get("p"))
            p = None if p is None else min(max(float(p), 0.0), 1.0)
            if a in ("yes", "no", "possible"):
                return a, reconcile(a, p)
        except Exception:
            continue
    m = re.search(r"answer\W+(yes|no|possible)", text, re.I)
    return (m.group(1).lower(), None) if m else (None, None)


def reconcile(a, p):
    """The prompt asks for P(true answer is yes), but models often report their confidence in the answer they gave
    (e.g. answer "no", probability 0.99). The stated answer decides the direction; the number sets the magnitude:
    yes -> p_yes = max(p, 1 - p), no -> p_yes = min(p, 1 - p), possible -> p as given. Parsing only; prompts unchanged."""
    if p is None:
        return None
    if a == "yes":
        return max(p, 1.0 - p)
    if a == "no":
        return min(p, 1.0 - p)
    return p


class Cache:
    """sqlite cache: (model, prompt hash) -> raw response. Makes every LLM stage resumable."""

    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("create table if not exists c (k text primary key, v text)")
        self.lock = threading.Lock()

    def get(self, k):
        with self.lock:
            r = self.db.execute("select v from c where k=?", (k,)).fetchone()
        return r[0] if r else None

    def put(self, k, v):
        with self.lock:
            self.db.execute("insert or replace into c values (?,?)", (k, v)); self.db.commit()


class LLM:
    def __init__(self, base_url, model, max_tokens=400, temperature=0.0, extra=None, cache_name="llm_cache.sqlite"):
        import requests
        self.s = requests.Session(); self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens, self.temperature, self.extra = model, max_tokens, temperature, extra or {}
        self.cache = Cache(WORK / cache_name)

    def key(self, system, user):
        h = hashlib.sha256(json.dumps([self.model, self.extra, system, user]).encode()).hexdigest()
        return h

    def ask(self, system, user, retries=6):
        k = self.key(system, user); hit = self.cache.get(k)
        if hit is not None:
            return hit
        body = dict(model=self.model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    max_tokens=self.max_tokens, temperature=self.temperature, **self.extra)
        for i in range(retries):
            try:
                r = self.s.post(self.url, json=body, timeout=600); r.raise_for_status()
                msg = r.json()["choices"][0]["message"]
                out = msg.get("content") or msg.get("reasoning_content") or ""
                self.cache.put(k, out)
                return out
            except Exception as e:
                if i == retries - 1:
                    log(f"LLM call failed after {retries} tries: {e}")
                    return ""
                time.sleep(2 ** i)


def wait_for_server(base_url, timeout=1800):
    import requests
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(base_url.rstrip("/") + "/models", timeout=5)
            if r.ok:
                return r.json()["data"][0]["id"]
        except Exception:
            pass
        time.sleep(5)
    raise RuntimeError(f"LLM server at {base_url} did not come up within {timeout}s")
