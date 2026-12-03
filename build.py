#!/usr/bin/env python3
"""Builds the cookbooks: runs every recipe against the API, checks every answer against the test set's own answer,
and writes what came back into the pages.

    python build.py                    # run every recipe, check it, record it, write the pages
    python build.py --only SLUG[,SLUG] # some of them
    python build.py --render           # no request: write the pages again from recorded/
    python build.py --check            # no request: are the pages what the recipes and the recorded replies say?

A cookbook is three files with one name:

    <slug>.py              the recipe, runnable as it is (`python <slug>.py`); it needs `pip install openai`
    <slug>.md              the page: the words, the recipe's code and what the API answered
    data/<slug>.json       the real examples it uses, each with its source, its link and the right answer
    recorded/<slug>.json   what the recipe printed and what the API replied when the page was built

How a page stays true. A recipe file is cut into sections at its `# === name ===` lines. `build.py` runs the
sections in order, in one namespace, exactly as `python <slug>.py` would, and keeps what each section printed. A page
holds two kinds of marked places, and nothing between their marks is written by hand:

    <!-- code: NAME -->    ... <!-- /code -->     the source of the recipe's section NAME
    <!-- output: NAME -->  ... <!-- /output -->   what that section printed when the page was built
    <!-- request: NAME --> ... <!-- /request -->  the body of the first request that section sent, as JSON
    <!-- reply: NAME -->   ... <!-- /reply -->    what the API answered to it (the message, why it stopped, the tokens)

So the code on a page is the code that ran, and the output under it is what came back. Then the answers are checked
(`CHECKS`, in checks.py): every answer a page presents as the model's is compared with the answer the test set holds
for that example. A build with a failed check stops before it writes a page.

`--check` reads the files only: every page must equal what
`--render` would write, every recorded check must have passed, and every recorded reply must belong to the recipe and
the data as they are now (their hashes are kept in recorded/<slug>.json).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = re.compile(r"^# === (.+?) ===\s*$")
PLACE = re.compile(r"<!-- (code|output|request|reply): (.+?) -->\n(.*?)<!-- /\1 -->", re.S)
# the cookbooks, in the order of the index page
ORDER = [
    "classify-safety-complaints", "classify-voice-commands", "classify-research-papers", "classify-forum-questions",
    "extract-accident-reports", "extract-recall-notices", "extract-warning-letters", "extract-complaint-details",
    "extract-pdfs-and-scans",
    "tools-voice-commands", "tools-recall-lookup",
]


def path(*parts):
    return os.path.join(HERE, *parts)


def read(*parts):
    with open(path(*parts), encoding="utf-8") as f:
        return f.read()


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def sections(source):
    """[(name, code, line number of its first line)] of a recipe file. What stands before the first mark (the
    file's docstring) is the section "top"."""
    out, name, start, buf = [], "top", 1, []
    for n, line in enumerate(source.split("\n"), 1):
        m = MARK.match(line)
        if m:
            out.append((name, "\n".join(buf), start))
            name, start, buf = m.group(1), n + 1, []
        else:
            buf.append(line)
    out.append((name, "\n".join(buf), start))
    return [(n, c, s) for n, c, s in out if c.strip()]


class Log:
    """Keeps every request a recipe makes and what came back, without the recipe knowing."""

    def __init__(self):
        self.rows, self.section = [], None

    def wrap(self, create):
        def logged(**request):
            t0 = time.time()
            sent = json.loads(json.dumps({k: v for k, v in request.items() if k != "extra_body"}, default=str))
            reply = create(**request)
            row = {"section": self.section, "seconds": round(time.time() - t0, 3)}
            first = not any(r["section"] == self.section for r in self.rows)
            if request.get("stream"):
                row["stream"] = True
            else:
                d = reply.model_dump(exclude_none=True)
                choice = (d.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                tokens = [t for t in ((choice.get("logprobs") or {}).get("content") or [])
                          if not t["token"].startswith("<|")]
                row.update(model=d.get("model"), finish_reason=choice.get("finish_reason"),
                           content=msg.get("content"), usage=d.get("usage"),
                           # the recipe's own confidence: the product of the reply's token probabilities
                           confidence=math.exp(sum(t["logprob"] for t in tokens)) if tokens else None,
                           tool_calls=[{"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                                       for c in msg.get("tool_calls") or []] or None)
                if first:                                   # the page may print this request and its reply in full
                    shown = {"message": {k: v for k, v in msg.items() if v not in (None, [])},
                             "finish_reason": choice.get("finish_reason")}
                    if tokens:
                        shown["logprobs"] = {"content": [{"token": t["token"], "logprob": round(t["logprob"], 4)}
                                                         for t in tokens]}
                    row["reply"] = {"model": d.get("model"), "choices": [shown],
                                    "usage": {k: v for k, v in (d.get("usage") or {}).items() if isinstance(v, int)}}
            if first:                                       # a copy: a tool loop goes on adding to its messages
                row["body"] = dict(sent, **json.loads(json.dumps(request.get("extra_body") or {}, default=str)))
            last = request["messages"][-1]
            row["request"] = {"messages": len(request["messages"]), "last_role": last.get("role"),
                              "last_sha": sha(str(last.get("content"))), "tools": len(request.get("tools") or []),
                              "keys": sorted(k for k in request if k not in ("messages", "model"))}
            self.rows.append(row)
            return reply
        return logged


def run(slug):
    """Run the recipe's sections in order. Returns (namespace, {section: what it printed}, log, seconds)."""
    file = path(slug + ".py")
    ns = {"__name__": "__cookbook__", "__file__": file}
    printed, log, t0, patched = {}, Log(), time.time(), False
    cwd = os.getcwd()
    os.chdir(HERE)                                          # a recipe opens data/<slug>.json from where it stands
    try:
        for name, code, line in sections(read(slug + ".py")):
            log.section = name
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile("\n" * (line - 1) + code, file, "exec"), ns)      # noqa: S102  (our own recipes)
            if buf.getvalue().strip():
                printed[name] = buf.getvalue().rstrip("\n")
            if not patched and "client" in ns:              # from here on every request is kept
                ns["client"].chat.completions.create = log.wrap(ns["client"].chat.completions.create)
                patched = True
    finally:
        os.chdir(cwd)
    return ns, printed, log, round(time.time() - t0, 1)


def fenced(text, lang):
    fence = "````" if "```" in text else "```"
    return f"{fence}{lang}\n{text}\n{fence}\n"


def render(slug, recorded):
    """The page with every marked place filled from the recipe and from what was recorded."""
    code = {name: body for name, body, _ in sections(read(slug + ".py"))}
    first = {}
    for row in recorded["log"]:
        first.setdefault(row["section"], row)
    sources = {"code": code, "output": recorded["printed"],
               "request": {k: json.dumps(v["body"], indent=2, ensure_ascii=False) for k, v in first.items() if "body" in v},
               "reply": {k: json.dumps(v["reply"], indent=2, ensure_ascii=False) for k, v in first.items() if "reply" in v}}
    lang = {"code": "python", "output": "text", "request": "json", "reply": "json"}
    missing = []

    def fill(m):
        kind, name = m.group(1), m.group(2).strip()
        if name not in sources[kind]:
            missing.append(f"{kind}: {name}")
            return m.group(0)
        body = sources[kind][name].strip("\n")
        return f"<!-- {kind}: {name} -->\n{fenced(body, lang[kind])}<!-- /{kind} -->"

    page = PLACE.sub(fill, read(slug + ".md"))
    if missing:
        raise SystemExit(f"{slug}.md names places the recipe does not have: {missing}")
    return page


def record_of(slug, ns, printed, log, seconds, checks):
    usage = [r["usage"] for r in log.rows if r.get("usage")]
    return {
        "slug": slug, "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": seconds,
        "recipe_sha": sha(read(slug + ".py")),
        "data_sha": sha(read("data", slug + ".json")) if os.path.exists(path("data", slug + ".json")) else None,
        "models": sorted({r["model"] for r in log.rows if r.get("model")}),
        "requests": len(log.rows),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage),
        "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage),
        "seconds_per_request": round(sum(r["seconds"] for r in log.rows) / len(log.rows), 3) if log.rows else None,
        "checks": checks, "printed": printed, "log": log.rows,
    }


def build(slug, args):
    import checks as C
    print(f"== {slug}", flush=True)
    ns, printed, log, seconds = run(slug)
    results = C.CHECKS[slug](ns, printed, log.rows)
    failed = [c for c in results if not c["ok"]]
    for c in results:
        print(f"   {'ok  ' if c['ok'] else 'FAIL'} {c['what']}" + (f": {c['detail']}" if c.get("detail") else ""))
    rec = record_of(slug, ns, printed, log, seconds, results)
    print(f"   {rec['requests']} requests, {rec['prompt_tokens']} prompt tokens, {seconds} s, model {rec['models']}")
    if failed and not args.keep_failed:
        raise SystemExit(f"{slug}: {len(failed)} check(s) failed; nothing written")
    page = render(slug, rec)                                # read the page before it is opened for writing
    with open(path("recorded", slug + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False)
    with open(path(slug + ".md"), "w", encoding="utf-8") as f:
        f.write(page)


def front_matter(slug):
    """The fields at the top of a page, between its two --- lines: slug, title, job, data, summary, measured."""
    m = re.match(r"---\n(.*?)\n---\n", read(slug + ".md"), re.S)
    if not m:
        raise SystemExit(f"{slug}.md has no fields at its top")
    return dict(line.split(": ", 1) for line in m.group(1).splitlines())


def index():
    """index.json: one entry for every cookbook, in the order of the pages, for whatever builds the website."""
    out = []
    for slug in ORDER:
        rec = json.loads(read("recorded", slug + ".json"))
        install = re.search(r"pip install ([\w\- ]+?)[`\n]", read(slug + ".py"))
        out.append(dict(front_matter(slug), install=install.group(1).strip().split(), built=rec["built"],
                        requests=rec["requests"], answers_checked=len(rec["checks"]),
                        files={"page": slug + ".md", "recipe": slug + ".py", "data": f"data/{slug}.json",
                               "recorded": f"recorded/{slug}.json"}))
    return json.dumps({"cookbooks": out}, indent=1, ensure_ascii=False) + "\n"


def check(slugs):
    """No request. Returns the list of problems (empty: the pages are true to the recipes and the recorded replies)."""
    problems = []
    for slug in slugs:
        for part in (slug + ".py", slug + ".md", os.path.join("recorded", slug + ".json")):
            if not os.path.exists(path(part)):
                problems.append(f"{part} is missing")
        if problems and problems[-1].startswith(slug) or not os.path.exists(path("recorded", slug + ".json")):
            continue
        rec = json.loads(read("recorded", slug + ".json"))
        if rec["recipe_sha"] != sha(read(slug + ".py")):
            problems.append(f"{slug}.py changed after it was recorded: run build.py --only {slug}")
        if rec.get("data_sha") and rec["data_sha"] != sha(read("data", slug + ".json")):
            problems.append(f"data/{slug}.json changed after the recipe was recorded: run build.py --only {slug}")
        problems += [f"{slug}: check failed when recorded: {c['what']}" for c in rec["checks"] if not c["ok"]]
        if not rec["checks"]:
            problems.append(f"{slug}: no answer was checked")
        try:
            if render(slug, rec) != read(slug + ".md"):
                problems.append(f"{slug}.md is not what the recipe and the recorded replies give: run build.py --render")
        except SystemExit as e:
            problems.append(str(e))
        places = PLACE.findall(read(slug + ".md"))
        if not any(k == "output" for k, _, _ in places) or not any(k == "code" for k, _, _ in places):
            problems.append(f"{slug}.md shows no recorded output or no code")
        if front_matter(slug).get("slug") != slug:
            problems.append(f"{slug}.md: the slug at its top is not its name")
    if not problems and slugs == ORDER and (not os.path.exists(path("index.json")) or read("index.json") != index()):
        problems.append("index.json is not what the pages say: run build.py --render")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default="")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--keep-failed", action="store_true", help="write the record and the page even if a check failed")
    args = ap.parse_args()
    sys.path.insert(0, HERE)
    slugs = [s for s in ORDER if not args.only or s in args.only.split(",")]
    if args.check:
        problems = check(slugs)
        print("\n".join(problems) or f"{len(slugs)} cookbooks: the pages are what the recipes and the recorded replies say")
        return 1 if problems else 0
    for slug in slugs:
        if args.render:
            page = render(slug, json.loads(read("recorded", slug + ".json")))
            with open(path(slug + ".md"), "w", encoding="utf-8") as f:
                f.write(page)
            print(f"{slug}.md written from recorded/{slug}.json")
            continue
        try:
            build(slug, args)
        except SystemExit:
            raise
        except Exception:                                    # noqa: BLE001  say which recipe, then stop
            traceback.print_exc()
            raise SystemExit(f"{slug}: the recipe failed")
    if all(os.path.exists(path("recorded", s + ".json")) and os.path.exists(path(s + ".md")) for s in ORDER):
        with open(path("index.json"), "w", encoding="utf-8") as f:
            f.write(index())
        print("index.json written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
