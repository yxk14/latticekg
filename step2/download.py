"""Stage 1: download FAERS quarterly ASCII files (cached, resumable).
The FDA page is scraped for links because file-name capitalization varies (2025Q4 vs 2025q3)."""
import re, time, zipfile
import requests
from common import CFG, RAW, quarter_key, log

UA = {"User-Agent": "LatticeKG-research/0.1 (academic; contact via UNLV)"}


def links():
    url = CFG["download"]["faers_page"]
    html = requests.get(url, headers=UA, timeout=60).text
    found = sorted(set(re.findall(r"https?://[^\"'>]*faers_ascii_(\d{4}[qQ][1-4])\.zip", html)))
    full = {}
    for m in re.finditer(r"(https?://[^\"'>]*faers_ascii_(\d{4}[qQ][1-4])\.zip)", html):
        full[m.group(2).upper()] = m.group(1)
    return full


def wanted(qs):
    lo, hi = quarter_key(CFG["quarters"]["first"]), quarter_key(CFG["quarters"]["last"])
    return {q: u for q, u in qs.items() if lo <= quarter_key(q) <= hi}


def ok_zip(p):
    try:
        with zipfile.ZipFile(p) as z:
            return z.testzip() is None
    except Exception:
        return False


def fetch(url, dest):
    part = dest.with_suffix(".part")
    for attempt in range(CFG["download"]["retries"]):
        try:
            have = part.stat().st_size if part.exists() else 0
            h = dict(UA, Range=f"bytes={have}-") if have else UA
            with requests.get(url, headers=h, stream=True, timeout=CFG["download"]["timeout"]) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            break
        except Exception as e:
            log(f"retry {attempt + 1} for {dest.name}: {e}"); time.sleep(5 * (attempt + 1))
    part.rename(dest)
    if not ok_zip(dest):
        dest.unlink(missing_ok=True); raise RuntimeError(f"corrupt download {dest.name}; re-run start.sh to retry")


if __name__ == "__main__":
    todo = wanted(links())
    log(f"{len(todo)} FAERS quarters selected")
    for q, url in sorted(todo.items()):
        dest = RAW / f"faers_ascii_{q}.zip"
        if dest.exists() and ok_zip(dest):
            continue
        log(f"downloading {q} …"); fetch(url, dest)
    log("FAERS download complete")
