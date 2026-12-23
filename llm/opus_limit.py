"""Opus usage-limit fallback to Astra.

One shared state file for every process on every node:
  OPUS_LIMIT_STATE (default $HSI_RUN_DIR/.opus_limit_state.json) = {"until": epoch, "since": epoch, "reason": "..."}
  - an Opus call that fails with a usage / rate limit message -> mark: until = the reset time parsed from the message
    ("resets 3pm", "resets at 14:30", "try again in 2 hours"), else now + OPUS_LIMIT_PROBE_S (default 1800 s, then probe again);
  - while now < until every Opus call goes straight to Astra (gpt-6-astra via codex exec), no waiting;
  - after until the next call tries Opus again; success -> clear, another limit -> a new until.
Every switch is appended to OPUS_LIMIT_LOG (default $HSI_RUN_DIR/.opus_limit_log.jsonl).
The fallback is on when the Codex CLI is installed; without it, or with OPUS_LIMIT_FALLBACK=0, the call waits OPUS_LIMIT_WAITS and retries Opus.
"""
import hsi_paths
import datetime as dt
import json
import os
import re
import shutil
import time
from pathlib import Path

LIMIT_WORDS = ('usage limit', 'rate limit', 'rate_limit', 'limit reached', "hit your limit", '5-hour', '5 hour', 'quota',
               'too many requests', 'weekly limit', 'session limit')


def enabled():
    default = '1' if shutil.which(os.environ.get('CODEX_BIN', 'codex')) else '0'
    return os.environ.get('OPUS_LIMIT_FALLBACK', default).strip().lower() not in ('0', 'off', 'false', 'no')


def state_path():
    return Path(os.environ.get('OPUS_LIMIT_STATE', f'{hsi_paths.RUN_DIR}/.opus_limit_state.json'))


def is_limit(msg):
    m = str(msg).lower()
    return any(w in m for w in LIMIT_WORDS)


def _log(**row):
    try:
        with open(os.environ.get('OPUS_LIMIT_LOG', f'{hsi_paths.RUN_DIR}/.opus_limit_log.jsonl'), 'a') as f:
            f.write(json.dumps(dict(t=round(time.time(), 1), time=time.strftime('%Y-%m-%d %H:%M:%S'), host=os.uname().nodename, pid=os.getpid(), **row)) + '\n')
    except OSError:
        pass


def read():
    try:
        return json.loads(state_path().read_text())
    except (OSError, ValueError):
        return {}


def limited(now=None):
    """seconds until Opus should be tried again (0 = use Opus)."""
    if not enabled():
        return 0
    until = float(read().get('until') or 0)
    return max(0., until - (now or time.time()))


def reset_time(msg, now=None):
    """Epoch of the reset the limit message names, else None. Clock times are the next occurrence in local time."""
    now = now or time.time(); m = str(msg); base = dt.datetime.fromtimestamp(now)
    r = re.search(r'(?:in|after)\s+(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m)\b', m, re.I)
    if r:
        n = float(r.group(1)); return now + n * (3600 if r.group(2).lower().startswith('h') else 60)
    r = re.search(r'resets?\s*(?:at\s*)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?', m, re.I)
    if r:
        h, mi, ap = int(r.group(1)), int(r.group(2) or 0), (r.group(3) or '').lower()
        if ap == 'pm' and h < 12: h += 12
        if ap == 'am' and h == 12: h = 0
        if h > 23 or mi > 59: return None
        t = base.replace(hour=h, minute=mi, second=0, microsecond=0)
        if t.timestamp() <= now: t += dt.timedelta(days=1)
        return t.timestamp() + 60   # one minute of slack after the stated reset
    r = re.search(r'resets?\D{0,6}(\d{9,11})', m)   # epoch seconds (API style reset header)
    if r:
        return float(r.group(1))
    return None


def mark(msg, where=''):
    now = time.time(); until = reset_time(msg, now)
    probe = float(os.environ.get('OPUS_LIMIT_PROBE_S', '1800'))
    if until is None or until <= now: until = now + probe
    st = read(); since = st.get('since') if float(st.get('until') or 0) > now else now
    s = dict(until=until, until_local=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(until)), since=since, reason=str(msg)[:400], where=where)
    p = state_path(); tmp = p.with_suffix(f'.tmp{os.getpid()}'); tmp.write_text(json.dumps(s, indent=1)); tmp.replace(p)
    _log(kind='opus_limited', until=s['until_local'], reason=s['reason'][:200], where=where)
    print(f'[opus->astra] Opus usage limit ({str(msg)[:160]}); Astra until {s["until_local"]}, then Opus again', flush=True)
    return s


def clear(where=''):
    st = read()
    if not st: return
    try:
        state_path().unlink()
    except OSError:
        pass
    _log(kind='opus_restored', limited_since=st.get('since'), where=where)
    print('[opus->astra] Opus answered again; back to Opus', flush=True)


# ---------------------------------------------------------------- concurrent-call cap ------------------------------------------------ at
# most N model calls at a time across all processes and nodes, per backend ('opus' = real Opus calls, 'astra' = Astra answers incl. the Opus
# fallback). N is re-read before every wait, from env OPUS_MAX_CONCURRENT / ASTRA_MAX_CONCURRENT, else MODEL_MAX_CONCURRENT_FILE (default
# $HSI_RUN_DIR/.model_max_concurrent.json, {"opus": 4, "astra": 4}; edit it live), else the defaults below; 0 = no cap. A slot is a
# POSIX lock on <slot dir>/<kind>/slot_<i> (released by the kernel if the process dies). Calls already running when this landed hold no
# slot; only new calls wait for one.
DEFAULT_MAX = {'opus': 4, 'astra': 4}
import threading as _threading
_MINE, _MINE_LOCK = set(), _threading.Lock()   # (kind, i) held by THIS process: POSIX locks do not exclude threads of one process


def max_concurrent(kind):
    env = os.environ.get(f'{kind.upper()}_MAX_CONCURRENT')
    if env not in (None, ''): return int(env)
    try:
        return int(json.loads(Path(os.environ.get('MODEL_MAX_CONCURRENT_FILE', f'{hsi_paths.RUN_DIR}/.model_max_concurrent.json')).read_text())[kind])
    except (OSError, ValueError, KeyError, TypeError):
        return DEFAULT_MAX.get(kind, 4)


class slot:
    """with slot('opus'): ...  -- blocks until one of the N slots is free."""
    def __init__(self, kind):
        self.kind, self.f = kind, None

    def __enter__(self):
        import errno, fcntl
        d = Path(os.environ.get('MODEL_SLOT_DIR', f'{hsi_paths.RUN_DIR}/.model_slots')) / self.kind; d.mkdir(parents=True, exist_ok=True)
        t0, said = time.time(), False
        while True:
            n = max_concurrent(self.kind)
            if n <= 0: return self
            for i in range(n):
                with _MINE_LOCK:
                    if (self.kind, i) in _MINE: continue
                    _MINE.add((self.kind, i))
                f = open(d / f'slot_{i}', 'a+')
                try:
                    fcntl.lockf(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as e:
                    f.close()
                    with _MINE_LOCK: _MINE.discard((self.kind, i))
                    if e.errno in (errno.EAGAIN, errno.EACCES): continue
                    print(f'[model-slots] locking unsupported here ({e}); running {self.kind} call without the cap', flush=True); return self
                self.i = i
                f.seek(0); f.truncate(); f.write(json.dumps(dict(host=os.uname().nodename, pid=os.getpid(), since=time.strftime('%Y-%m-%d %H:%M:%S')))); f.flush()
                self.f = f
                if said: print(f'[model-slots] {self.kind} slot {i} after {time.time() - t0:.0f}s wait', flush=True)
                return self
            if not said: print(f'[model-slots] all {n} {self.kind} slots busy; waiting', flush=True); said = True
            time.sleep(5)

    def __exit__(self, *exc):
        if self.f is not None:
            import fcntl
            try:
                self.f.seek(0); self.f.truncate(); fcntl.lockf(self.f, fcntl.LOCK_UN)
            finally:
                self.f.close(); self.f = None
                with _MINE_LOCK: _MINE.discard((self.kind, self.i))
        return False
