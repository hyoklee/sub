#!/lus/flare/projects/IOWarp/hyoklee/sub/venv/bin/python
"""Markdown tables (Marlinks-NS) from results/agents.json (score_agents.py --rerun output).

usage: summarize.py results/agents.json > results/agents.md
One row per run, then a per-model cte-vs-posix comparison.
"""
import json, re, sys

d = json.load(open(sys.argv[1]))


def model_of(tag):
    mode, cluster, model = tag.split("_", 2)
    return mode, cluster, model


rows = []
for tag, r in d.items():
    mode, cluster, model = model_of(tag)
    meta, u = r.get("meta") or {}, r.get("usage") or {}
    s_ok, s_all = (int(x) for x in r["score"].split("/"))
    d_ok = int(r["score_discovery"].split("/")[0])
    rr = r.get("rerun") or {}
    rows.append(dict(tag=tag, mode=mode, cluster=cluster, model=model, rc=meta.get("rc"),
                     wall=meta.get("wall_s"), out=u.get("tokens_output"), inp=u.get("tokens_input"),
                     turns=u.get("turns"), score=s_ok, of=s_all, disc=d_ok,
                     deliv="+".join(k.split(".")[0] for k, v in r["deliverables"].items() if v) or "none",
                     rerun=(f"{rr.get('wall_s')} s" if rr.get("rc") == 0 else (f"fails ({rr.get('rc')})" if rr else "—")),
                     outside=len(r.get("outside_refs") or {})))

fmt = lambda v: "—" if v is None else (f"{v:,}" if isinstance(v, int) else str(v))
print("| model | cluster | data | rc | wall (s) | output tokens | input tokens | deliverables | verify.py re-run | score | discovery | outside refs |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for x in sorted(rows, key=lambda x: (x["model"], x["mode"])):
    print(f"| {x['model']} | {x['cluster']} | {x['mode']} | {fmt(x['rc'])} | {fmt(x['wall'])} | {fmt(x['out'])} | "
          f"{fmt(x['inp'])} | {x['deliv']} | {x['rerun']} | {x['score']}/{x['of']} | {x['disc']}/8 | {x['outside']} |")

print()
print("| model | score cte | score posix | discovery cte | discovery posix | wall cte (s) | wall posix (s) | output tokens cte | output tokens posix |")
print("|---|---|---|---|---|---|---|---|---|")
by = {}
for x in rows:
    by.setdefault((x["model"], x["cluster"]), {})[x["mode"]] = x
for (m, c), v in sorted(by.items()):
    a, b = v.get("cte", {}), v.get("posix", {})
    sc = lambda x: f"{x['score']}/{x['of']}" if x else "—"
    dc = lambda x: f"{x['disc']}/8" if x else "—"
    print(f"| {m} ({c}) | {sc(a)} | {sc(b)} | {dc(a)} | {dc(b)} | {fmt(a.get('wall'))} | {fmt(b.get('wall'))} | "
          f"{fmt(a.get('out'))} | {fmt(b.get('out'))} |")
