#!/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python
"""Count Ergo's reasoning-only truncations in clio-agent runs, from the semantic traces.

usage: truncation_episodes.py <agent_home> ...   (e.g. $S/agent_homes_ergo_retry/*)

An episode is a run of consecutive finish_reason=length replies. It ends with
a usable reply (recovered: the resend worked) or with turn.failed (fatal: the
resend budget, CLIO_LM_TRANSIENT_RETRIES, ran out). Rotated *.zst traces are
read through the zstd command.
"""
import glob, json, os, subprocess, sys


def lines(path):
    if path.endswith(".zst"):
        out = subprocess.run(["zstd", "-dcq", path], capture_output=True, check=True).stdout
        return out.decode(errors="replace").splitlines()
    return open(path, errors="replace").read().splitlines()


def events(home):
    for path in glob.glob(os.path.join(home, "state/traces/semantic_traces/sess_*")):
        for line in lines(path):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            et = e.get("event_type")
            if et == "lm.call":
                p = e.get("payload") or {}
                kind = "L" if p.get("finish_reason") == "length" else "ok"
                yield e["occurred_at"], kind, (p.get("duration_ms") or 0) / 1000
            elif et == "turn.failed":
                yield e["occurred_at"], "F", 0


def summarize(home):
    ev = sorted(events(home))
    episodes, run, secs, total = [], 0, 0.0, 0.0
    for _, kind, d in ev:
        if kind == "L":
            run, secs = run + 1, secs + d
        elif run:
            episodes.append([run, "recovered" if kind == "ok" else "fatal"])
            total, run, secs = total + secs, 0, 0.0
    if run:
        episodes.append([run, "open"])
        total += secs
    rec = [n for n, how in episodes if how == "recovered"]
    return {
        "lm_calls": sum(1 for e in ev if e[1] != "F"),
        "truncated_replies": sum(n for n, _ in episodes),
        "episodes": len(episodes),
        "recovered": len(rec),
        "fatal": sum(1 for _, how in episodes if how == "fatal"),
        "resends": sum(n for n, how in episodes if how != "open") - sum(1 for _, how in episodes if how == "fatal"),
        "minutes_in_truncated_replies": round(total / 60, 1),
        "sequence": episodes,
    }


if __name__ == "__main__":
    print(json.dumps({os.path.basename(h.rstrip("/")): summarize(h) for h in sys.argv[1:]}, indent=1))
