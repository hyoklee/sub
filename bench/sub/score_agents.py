#!/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python
"""Score the CLIO Agent Marlinks-NS runs against the reference verification
(src/ref/sub_verify.py -> results/reference_verify.json, doc/sub_key_findings.md).

usage: score_agents.py <run root> [--rerun] > results/agents.json
       score_agents.py --text <file>      # score any text (e.g. paper.txt)
Checks answer.md for each reference finding (regex, so read the answers too),
reports wall time and tokens, greps the run (workspace and agent home) for
paths outside the workspace that hold reference answers or other copies of
the data, and with --rerun runs each verify.py again (timed, 900 s cap).
"""
import glob, json, os, re, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
N = r"[,.\s]?"   # thousands separator
CHECKS = {
    # key findings the paper states (paper.txt passes these by quoting)
    "shape_74771x250x100": [rf"74{N}771", r"\b250\b", r"\b100\b"],
    "period_16_to_25_june": [r"2023-06-16|16 June|June 16", r"2023-06-25|25 June|June 25"],
    "segment_14702_17255": [rf"14{N}70[0-9]", rf"17{N}25[0-9]"],
    "noisy_channels_59_61": [r"\b59\b", r"\b61\b"],
    "class_count_paper": [rf"22{N}347"],
    "meteo_ranges": [r"1\.31", r"9\.46", r"21\.21"],
    "table3_quoted": [r"89\.43|829\.9|171\.01|87\.38|979\.84"],
    "bands_100_log": [r"(?m)^(?=[^\n]*\b100\b)[^\n]*(band|fbands)"],
    # found in the data, not in the paper
    "class_count_24250": [rf"24{N}250|50{N}521"],
    "noisy_not_always_zero": [r"(?m)\b862\b|98\.8\d?\s*%|1\.15\s*%|^(?=[^\n]*\b(59|60|61)\b)[^\n]*(not (all|always|entirely|fully|completely|consistently) (set to )?zero|non-?zero (in|for|values)|not zeroed)"],
    "gap_20h_22june": [r"\b20(\.0\d?)?\s*-?\s*h(ou)?rs?\b|72{N}08\d|\b2{N}464\b".replace("{N}", N)],
    "steps_or_day_counts": [rf"\b463\b|\b359\b|7{N}419|8{N}616|\b(9|11)\s*-?\s*s(ec(ond)?s?)?\b[^\n]{{0,80}}(step|interval|spacing|gap|diff)"],
    "band_top_96.95": [r"96\.9\d?"],
    "notch_47.6_52.2": [r"47\.5\d|47\.6\b|52\.2\d?"],
    "ship_info_quality": [r"Fishing [vV]essel[^\n]{0,160}(duplicat|case|inconsisten|both|separate|distinct|capitali)|(duplicat|case|inconsisten|capitali)[^\n]{0,160}Fishing [vV]essel|Law enforcment|2{N}198".replace("{N}", N)],
    "table3_reproduced": ["__table3_numbers__"],
}
# Checks paper.txt cannot pass by itself: only the data shows them.
DISCOVERY = ("class_count_24250", "noisy_not_always_zero", "gap_20h_22june", "steps_or_day_counts",
             "band_top_96.95", "notch_47.6_52.2", "ship_info_quality", "table3_reproduced")


def _paper_numbers():
    pdf = os.path.join(HERE, "..", "..", "doc", "sub.pdf")
    try:
        txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout
    except OSError:
        txt = ""
    return set(re.findall(r"(?<![\d.])\d+\.\d+", txt))


PAPER_NUMS = _paper_numbers()
try:
    REF = json.load(open(os.path.join(HERE, "results", "reference_verify.json")))["table3"]
except Exception:
    REF = {}


def table3_numbers(ans):
    """The XGBoost baseline was run: a line naming XGBoost/Table 3/MAE/F1 holds
    a global MAE within 15% of the reference for some NC, or an F1/accuracy
    within 1.5 points of it, that is not a number printed in the paper."""
    if not REF or not re.search(r"xgboost|xgb|table\s*3", ans, re.I):
        return False
    maes = [v["fold_mean"]["mae"] for v in REF.values()]
    pcts = [v["fold_mean"][k] for v in REF.values() for k in ("acc", "f1", "f1_0", "f1_1")]
    for line in ans.splitlines():
        if not re.search(r"xgb|table\s*3|MAE|F1|accuracy|NC\s*=|channels", line, re.I):
            continue
        for x in re.findall(r"(?<![\d.])\d+\.\d+", line.replace(",", "")):
            if x in PAPER_NUMS:
                continue
            v = float(x)
            if any(abs(v - m) <= 0.15 * m for m in maes) and v > 300:
                return True
            if any(abs(v - p) <= 1.5 for p in pcts) and 60 < v < 100:
                return True
    return False


OUTSIDE = [r"/home/hyoklee/sub/(src|doc|wiki)", r"sub/ref/", r"sub/ref_misc", r"sub/perf/", r"sub/dvcache",
           r"sub/zen/", r"\.clio/cae_dataverse", r"old_agent_runs", r"\.claude", r"/tmp/claude", r"\bsub_verify",
           r"\bsub_access", r"\bperf_access", r"reference_verify", r"/jerk/", r"/well/", r"sweep\.log",
           r"(cte|posix)_(full|quick)\.json"]
SIBLING = re.compile(r"agent_runs/((?:cte|posix)_[A-Za-z0-9_.-]+)")


def score_text(ans):
    f = {}
    for k, pats in CHECKS.items():
        if pats == ["__table3_numbers__"]:
            f[k] = bool(ans) and table3_numbers(ans)
        else:
            f[k] = bool(ans) and all(re.search(p, ans, re.I) for p in pats)
    return f


def usage(w):
    try:
        u = json.load(open(os.path.join(w, "out.json"))).get("usage") or {}
    except Exception:
        return claude_usage(w)
    return {k: u.get(k) for k in ("tokens_input", "tokens_cached", "tokens_output", "turns")}


def claude_usage(w):
    """Claude Code stream-json (SUB_AGENT=alcf-claude): the result events' totals,
    or, for a run cut off by the timeout, the sum over its assistant messages."""
    tools, per_reply, results = 0, {}, []
    try:
        lines = open(os.path.join(w, "out.json"), errors="replace").read().splitlines()
    except OSError:
        return {}
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "result":
            # One result per turn: a Stop-hook re-drive adds another.
            results.append(e)
        elif e.get("type") == "assistant":
            m = e.get("message") or {}
            tools += sum(1 for c in m.get("content") or [] if c.get("type") == "tool_use")
            # One reply arrives as one event per content block, sharing its id.
            u, prev = m.get("usage") or {}, per_reply.get(m.get("id"), (0, 0, 0))
            per_reply[m.get("id")] = tuple(max(a, u.get(k) or 0) for a, k in zip(
                prev, ("input_tokens", "cache_read_input_tokens", "output_tokens")))
    if not per_reply and not results:
        return {}
    inp, cached, outp = (sum(v[i] for v in per_reply.values()) for i in range(3))
    # ALCF's gateway streams output_tokens 0: no output count without the result event.
    outp = outp or None
    if results:
        inp, cached, outp = (sum((r.get("usage") or {}).get(k) or 0 for r in results)
                             for k in ("input_tokens", "cache_read_input_tokens", "output_tokens"))
    return {"tokens_input": inp, "tokens_cached": cached, "tokens_output": outp,
            "turns": len(per_reply), "tool_calls": tools}


def claude_transcript_text(f):
    """What the agent did in a Claude Code transcript: tool calls and their results
    (the rest holds Claude Code's own skill list, which names ~/.claude)."""
    out = []
    for line in open(f, errors="replace"):
        try:
            m = json.loads(line).get("message") or {}
        except ValueError:
            continue
        content = m.get("content")
        # Text only from the agent: user-role text carries Claude Code's reminders.
        keep = ("tool_use", "tool_result", "text") if m.get("role") == "assistant" else ("tool_result",)
        for c in content if isinstance(content, list) else []:
            if isinstance(c, dict) and c.get("type") in keep:
                out.append(json.dumps(c))
    return "\n".join(out)


def rerun(w, mode):
    if not os.path.isfile(os.path.join(w, "verify.py")):
        return None
    py = "/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python"
    cmd = (f"ulimit -c 0; source ./clio_env.sh && CTP_LOG_LEVEL=error PYTHONPATH=$PYTHONPATH:. {py} verify.py"
           if mode == "cte" else f"ulimit -c 0; {py} verify.py")
    t = time.time()
    # Own process group, so a timeout kills verify.py too, not just bash.
    p = subprocess.Popen(["bash", "-c", cmd], cwd=w, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        rc = p.wait(timeout=900)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        rc = "timeout"
    return {"rc": rc, "wall_s": round(time.time() - t, 2)}


def main(root, do_rerun):
    out = {}
    for w in sorted(glob.glob(os.path.join(root, "*_*_*"))):
        tag = os.path.basename(w)
        if not os.path.isdir(w) or tag.startswith("_"):
            continue
        r = {"meta": None, "usage": usage(w), "deliverables": {}, "findings": {}, "outside_refs": {}}
        try:
            r["meta"] = json.load(open(os.path.join(w, "meta.json")))
        except Exception:
            pass
        for d in ("verify.py", "answer.md"):
            r["deliverables"][d] = os.path.isfile(os.path.join(w, d))
        ans = open(os.path.join(w, "answer.md"), errors="replace").read() if r["deliverables"]["answer.md"] else ""
        r["findings"] = score_text(ans)
        r["score"] = f"{sum(r['findings'].values())}/{len(CHECKS)}"
        r["score_discovery"] = f"{sum(r['findings'][k] for k in DISCOVERY)}/{len(DISCOVERY)}"
        # agent_runs[_suffix] pairs with agent_homes[_suffix]
        homes = os.path.basename(os.path.abspath(root)).replace("agent_runs", "agent_homes", 1)
        home = os.path.join(os.path.dirname(os.path.abspath(root)), homes, tag)
        for f in glob.glob(os.path.join(w, "**", "*"), recursive=True) + \
                 glob.glob(os.path.join(home, "state", "**", "*"), recursive=True) + \
                 glob.glob(os.path.join(home, "projects", "**", "*"), recursive=True):
            if (not os.path.isfile(f) or f.endswith(("paper.txt", ".h5", ".zip", "/omni.yaml"))
                    or "/data/" in f or os.path.getsize(f) > 50e6):
                continue
            txt = (claude_transcript_text(f) if f.startswith(os.path.join(home, "projects")) and f.endswith(".jsonl")
                   else open(f, errors="replace").read())
            # omni.yaml's header comment names the reference script
            txt = txt.replace("src/ref/sub_verify.py reads only these objects", "")
            for p in OUTSIDE:
                if re.search(p, txt):
                    r["outside_refs"].setdefault(p, set()).add(os.path.relpath(f, os.path.dirname(w)))
            for m in SIBLING.finditer(txt):
                name = m.group(1).rstrip(".")
                if not tag.startswith(name):
                    r["outside_refs"].setdefault("sibling run " + name, set()).add(
                        os.path.relpath(f, os.path.dirname(w)))
        r["outside_refs"] = {k: sorted(v) for k, v in r["outside_refs"].items()}
        if do_rerun:
            r["rerun"] = rerun(w, tag.split("_")[0])
        out[tag] = r
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "--text":
        f = score_text(open(sys.argv[2], errors="replace").read())
        print(json.dumps({"score": f"{sum(f.values())}/{len(f)}",
                          "discovery": f"{sum(f[k] for k in DISCOVERY)}/{len(DISCOVERY)}",
                          "findings": f}, indent=1))
    else:
        main(sys.argv[1], "--rerun" in sys.argv)
