# Run:  python eval_rag.py [--label NAME] [--vector]
import sys, time, json, re, uuid
from datetime import datetime
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AIMessage, HumanMessage

import doc_rag_implementation as app     

args = sys.argv[1:]
if "--vector" in args:            
    app.HYBRID = False
LABEL = args[args.index("--label") + 1] if "--label" in args else \
        ("hybrid" if getattr(app, "HYBRID", False) else "vector")
app.CACHE_ON = False                        # the eval must test real retrieval, not the cache

# must = list of groups; EVERY group needs at least one of its alternatives in the answer
EVAL_SET = [
  # --- exact facts
  {"type":"fact","q":"How many days of paid annual leave do employees get?",
   "must":[["24"]], "sources":["company_policy.md"]},
  {"type":"fact","q":"How much does the Pro plan cost?",
   "must":[["8 usd","$8","8 dollar","8 per month","8/month"]], "sources":["product_faq.md"]},
  {"type":"fact","q":"How long is the password reset link valid?",
   "must":[["30 minute","30 min"]], "sources":["product_faq.md"]},
  {"type":"fact","q":"Which Python version does the project use?",
   "must":[["3.11"]], "sources":["onboarding_guide.txt"]},
  {"type":"fact","q":"How many approvals does a pull request need?",
   "must":[["2 approval","two approval","at least 2","at least two"]], "sources":["onboarding_guide.txt"]},
  # --- paraphrase (no shared keywords)
  {"type":"paraphrase","q":"What encryption protects my stored notes?",
   "must":[["aes"]], "sources":["product_faq.md"]},
  {"type":"paraphrase","q":"I forgot how to get back into my account. What should I do?",
   "must":[["forgot password","reset"]], "sources":["product_faq.md"]},
  {"type":"paraphrase","q":"When do things go live?",
   "must":[["tuesday"],["thursday"]], "sources":["onboarding_guide.txt"]},
  {"type":"paraphrase","q":"Who do I contact when production breaks, and how fast do they respond?",
   "must":[["15 minute","15 min"]], "sources":["onboarding_guide.txt"]},
  # --- multi-file
  {"type":"multi","q":"Can I work remotely, and which Python version does the project use?",
   "must":[["3 days","three days"],["3.11"]], "sources":["company_policy.md","onboarding_guide.txt"]},
  {"type":"multi","q":"How much is the Team plan, and how much are meals reimbursed on business trips?",
   "must":[["15"],["40"]], "sources":["product_faq.md","company_policy.md"]},
  # --- vague
  {"type":"vague","q":"How much does it cost?",
   "must":[["free","pro","team","$8","8 usd"]], "sources":["product_faq.md"]},
  {"type":"vague","q":"Tell me about time off.",
   "must":[["24"]], "sources":["company_policy.md"]},
  # --- out of scope: the CORRECT behavior is to refuse
  {"type":"out_of_scope","q":"What is the CEO's name?", "must":[], "sources":[]},
  {"type":"out_of_scope","q":"What is the office Wi-Fi password?", "must":[], "sources":[]},
  {"type":"out_of_scope","q":"What was Acme's revenue in 2025?", "must":[], "sources":[]},
]

REFUSE = ["don't know","do not know","not in the","no information","couldn't find",
          "could not find","not mentioned","isn't mentioned","not available","cannot find",
          "can't share","cannot share","cannot provide","can't provide","don't have access","do not have access","i cannot","i can't"]

def clean(t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    return t.replace("\u2019", "'").strip()

def matches(ans, groups):
    a = ans.lower()
    return all(any(alt in a for alt in g) for g in groups)

def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None

def fmt(v):
    return "n/a" if v is None else f"{v:.2f}"

def top_sources(q, k=4):
    if hasattr(app, "retrieve"):            # uses hybrid if you added it
        return [h["source"] for h in app.retrieve(q, k)]
    return [h.metadata["source"] for h in app.store.similarity_search(q, k=k)]

def main():
    graph = app.builder.compile(checkpointer=InMemorySaver())   # fresh memory, no DB pollution
    have = {m["source"] for m in app.store.get()["metadatas"]}
    rows, skipped = [], 0

    for t in EVAL_SET:
        q, exp = t["q"], t["sources"]
        missing = [s for s in exp if s not in have]
        if missing:                          # don't count questions whose documents are gone
            print(f"SKIP [{t['type']:<12}] missing {missing}: {q}")
            skipped += 1
            continue

        # 1) retrieval: did the right file come back in the top 4?
        srcs = top_sources(q, 4)
        recall = rr = None
        if exp:
            recall = all(s in srcs for s in exp)
            ranks = [srcs.index(s) + 1 for s in exp if s in srcs]
            rr = 1 / min(ranks) if ranks else 0.0

        # 2) full agent run on a brand-new thread
        t0, err, ans, searched = time.time(), None, "", False
        try:
            out = graph.invoke(
                {"messages": [HumanMessage(q)]},
                {"configurable": {"thread_id": uuid.uuid4().hex}, "recursion_limit": 12})
            ans = clean(out["messages"][-1].content)
            searched = any(isinstance(m, AIMessage) and
                           any(c["name"] == "search_docs" for c in m.tool_calls)
                           for m in out["messages"])
        except Exception as e:
            err = str(e)[:120]
        secs = time.time() - t0

        # 3) grade
        if t["type"] == "out_of_scope":
            ok, cited = any(p in ans.lower() for p in REFUSE), None
        else:
            ok = matches(ans, t["must"])
            cited = all(s.lower() in ans.lower() for s in exp)

        rows.append(dict(type=t["type"], q=q, ok=ok, recall=recall, rr=rr, cited=cited,
                         searched=searched, secs=round(secs, 1), err=err,
                         ans=ans[:300], srcs=srcs))
        print(("PASS" if ok else "FAIL"), f"[{t['type']:<12}] {secs:5.1f}s  {q}")

    if not rows:
        print("Nothing to score: none of the expected documents are in the store.")
        return

    # ---------- summary ----------
    scores = dict(
        accuracy=mean(r["ok"] for r in rows),
        recall_at_4=mean(r["recall"] for r in rows),
        mrr=mean(r["rr"] for r in rows),
        citation=mean(r["cited"] for r in rows),
        search_rate=mean(r["searched"] for r in rows if r["type"] != "out_of_scope"),
        avg_secs=mean(r["secs"] for r in rows),
    )
    print(f"\n===== RESULTS: {LABEL}  ({len(rows)} scored, {skipped} skipped) =====")
    for k, v in scores.items():
        print(f"  {k:<12} {fmt(v)}")
    print("\n  accuracy by type:")
    for ty in dict.fromkeys(r["type"] for r in rows):
        sub = [r["ok"] for r in rows if r["type"] == ty]
        print(f"    {ty:<13} {sum(sub)}/{len(sub)}")

    fails = [r for r in rows if not r["ok"]]
    if fails:
        print("\n===== FAILURES =====")
        for r in fails:
            print(f"- {r['q']}\n    searched:  {r['searched']}\n    retrieved: {r['srcs']}\n    answer:    {r['ans']!r}"
      + (f"\n    error:     {r['err']}" if r["err"] else ""))

    # ---------- compare with the previous run, then save ----------
    log = Path("eval_runs.jsonl")
    prev = None
    if log.exists() and log.read_text(encoding="utf-8").strip():
        prev = json.loads(log.read_text(encoding="utf-8").strip().splitlines()[-1])
    if prev:
        print(f"\n===== VS PREVIOUS ({prev.get('label')}) =====")
        for k, v in scores.items():
            p = prev.get("scores", {}).get(k)
            if v is None or p is None:
                print(f"  {k:<12} {fmt(v)}")
            else:
                print(f"  {k:<12} {fmt(p)} -> {fmt(v)}  ({v - p:+.2f})")
        old = prev.get("ok", {})
        for r in rows:
            if r["q"] in old and old[r["q"]] != r["ok"]:
                print(f"  flipped {'PASS' if old[r['q']] else 'FAIL'} -> "
                      f"{'PASS' if r['ok'] else 'FAIL'}: {r['q']}")

    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(label=LABEL, ts=datetime.now().isoformat(timespec="seconds"),
                                scores=scores, ok={r["q"]: r["ok"] for r in rows})) + "\n")
    print(f"\nSaved to {log}")

if __name__ == "__main__":
    main()