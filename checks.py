"""What every cookbook's answers are held to.

`CHECKS[slug](ns, printed, log)` returns a list of {"what", "ok", "detail"}. `log` is every request the recipe made
and what came back, in order, each with the name of the recipe section that made it (build.py keeps it); `printed` is
what each section printed; `ns` is the recipe's namespace after it ran. The right answers come from data/<slug>.json,
which holds them as the test set does (they are copied from it, never written by hand).

The rule for a page: an answer it presents as the model's has to be the test set's answer. Where a step is about
doubt (the unsure ones go to a person) the rule is for the answers the step acts on: those have to be right, and the
ones it hands to a person are shown with the right answer next to them. Where a step measures (so many right out of
so many), the printed numbers have to be the ones the replies give.
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def data(slug):
    with open(os.path.join(HERE, "data", slug + ".json"), encoding="utf-8") as f:
        return json.load(f)


def of(log, section):
    return [r for r in log if r["section"] == section]


def result(what, problems):
    return {"what": what, "ok": not problems, "detail": "; ".join(str(p) for p in problems[:4])}


def labels(log, section, items, what, key="label", at_least=None):
    """The replies of a section, in order, are the answers of `items` (only the ones at or over `at_least`, if given)."""
    got = of(log, section)
    if len(got) != len(items):
        return result(what, [f"{len(got)} replies for {len(items)} examples"])
    return result(what, [f"{it['id']}: said {r['content']!r}, the answer is {it[key]!r}"
                         for r, it in zip(got, items)
                         if (at_least is None or r["confidence"] >= at_least) and r["content"] != it[key]])


def counted(log, section, items, printed, lines, threshold, key="label"):
    """A measuring step: the numbers it printed are the ones its replies give. `lines(agree, n, sure, sure_agree)`
    returns the text that has to be in what the step printed."""
    got = of(log, section)
    if len(got) != len(items):
        return result(f"{section}: the numbers printed are the replies'", [f"{len(got)} replies for {len(items)} rows"])
    agree = sum(r["content"] == it[key] for r, it in zip(got, items))
    sure = [(r, it) for r, it in zip(got, items) if r["confidence"] >= threshold]
    sure_agree = sum(r["content"] == it[key] for r, it in sure)
    want = lines(agree, len(items), len(sure), sure_agree)
    return result(f"{section}: the numbers printed are the replies' ({agree} of {len(items)}; sure of {len(sure)}, "
                  f"{sure_agree} right)", [f"not printed: {w!r}" for w in want if w not in printed.get(section, "")])


# --- classification ----------------------------------------------------------------------------------------------------
def classify_safety_complaints(ns, printed, log):
    d = data("classify-safety-complaints")
    t = ns["THRESHOLD"]
    doubt = of(log, "the unsure ones go to a person")
    return [
        labels(log, "the request", d["examples"][:1], "the first complaint's component is the filer's"),
        labels(log, "six complaints", d["examples"], "the six components are the filers'"),
        labels(log, "the unsure ones go to a person", d["review"] + d["examples"][:2],
               "every complaint the step routes is routed to the filer's component", at_least=t),
        result("the two complaints picked for doubt are in doubt, the two others are not",
               [] if [r["confidence"] >= t for r in doubt] == [False, False, True, True] else
               [[round(r["confidence"], 3) for r in doubt]]),
        counted(log, "measure it", d["sample"], printed,
                lambda a, n, s, sa: [f"{a} of {n} agree with the filer", f"sure of {s}; {sa} of those agree",
                                     f"so {n - s} of {n} would go to a person"], t),
    ]


def classify_voice_commands(ns, printed, log):
    d = data("classify-voice-commands")
    skills = d["skills"]
    got = of(log, "a command the assistant cannot do")
    acted = []
    for r, it in zip(got, d["unknown"]):
        runs = r["content"] != "none" and r["confidence"] >= 0.8          # the step's own rule
        if it["label"] in skills and not (runs and r["content"] == it["label"]):
            acted.append(f"{it['text']!r} should run {it['label']}, got {r['content']} at {r['confidence']:.2f}")
        if it["label"] not in skills and runs:
            acted.append(f"{it['text']!r} has no skill, and {r['content']} would run")
    return [
        labels(log, "the request", d["examples"][:1], "the first command's intent is the annotators'"),
        labels(log, "six commands", d["examples"], "the six intents are the annotators'"),
        result("a command with a skill runs that skill, a command without one runs none (two of each)",
               acted + ([] if len(got) == len(d["unknown"]) == 4 and
                        [it["label"] in skills for it in d["unknown"]] == [True, True, False, False] else ["not 2 + 2"])),
        counted(log, "measure it", d["sample"], printed,
                lambda a, n, s, sa: [f"{a} of {n} right", f"at least 90% sure of {s}; {sa} of those right"], 0.9),
    ]


def classify_research_papers(ns, printed, log):
    d = data("classify-research-papers")
    got = of(log, "check every label")
    lines = []
    if len(got) == len(d["sample"]):
        right = sum(r["content"] == it["label"] for r, it in zip(got, d["sample"]))
        lines.append(f"{right} of {len(got)} right")
        for area in d["labels"]:
            said = [r["content"] for r, it in zip(got, d["sample"]) if it["label"] == area]
            lines.append(f"{area:<44} {sum(x == area for x in said):2d} of {len(said):2d}")
    return [
        labels(log, "the request", d["examples"][:1], "the first paper's area is the authors'"),
        labels(log, "six papers", d["examples"], "the six areas are the authors'"),
        result("check every label: the table printed is the replies'",
               [f"not printed: {w!r}" for w in lines if w not in printed.get("check every label", "")]
               or ([] if lines else ["no replies"])),
    ]


def classify_forum_questions(ns, printed, log):
    d = data("classify-forum-questions")
    answers, sample = ns["answers"], d["sample"]
    lines = []
    for t in (0.0, 0.8, 0.9, 0.95):
        kept = [(lab, it) for (lab, conf), it in zip(answers, sample) if conf >= t]
        right = sum(lab == it["label"] for lab, it in kept)
        lines.append(f"confidence at least {t:.2f}: {len(kept):2d} of {len(sample)} kept, {right:2d} right")
    sent = sorted(r["content"] for r in of(log, "many at once"))
    return [
        labels(log, "the request", d["examples"][:1], "the first question's community is the one it was asked on"),
        labels(log, "six questions", d["examples"], "the six communities are the ones the questions were asked on"),
        result("many at once: 60 answers came back, the ones the API gave",
               [] if len(answers) == len(sample) == 60 and sorted(a for a, _ in answers) == sent else ["answers differ"]),
        result("measure it: the table printed is the answers'",
               [f"not printed: {w!r}" for w in lines if w not in printed.get("measure it", "")]),
    ]


# --- extraction --------------------------------------------------------------------------------------------------------
def same(value, answer):
    """Is an extracted value the right one? Text is compared by its letters and digits (case, spaces and
    punctuation aside), numbers as numbers, and a field the document does not state has to be null."""
    if value is None or answer is None:
        return value is None and answer is None
    if isinstance(answer, (int, float)):
        return isinstance(value, (int, float)) and value == answer
    squeeze = lambda s: "".join(c for c in str(s).casefold() if c.isalnum())      # noqa: E731
    return squeeze(value) == squeeze(answer)


def records(log, section):
    return [json.loads(r["content"]) for r in of(log, section)]


def all_right(log, section, items, what):
    """Every reply of the section is a record with every field as the test set has it."""
    got = records(log, section)
    if len(got) != len(items):
        return result(what, [f"{len(got)} replies for {len(items)} documents"])
    return result(what, [f"{it['id']}: {k} is {rec.get(k)!r}, the answer is {v!r}"
                         for rec, it in zip(got, items) for k, v in it["answer"].items() if not same(rec.get(k), v)])


def tally(got, items):
    names = list(items[0]["answer"])
    ok = [{k: same(rec.get(k), it["answer"][k]) for k in names} for rec, it in zip(got, items)]
    return sum(all(o.values()) for o in ok), {k: sum(o[k] for o in ok) for k in names}


def measured(got, items, printed_text, what, complete_line, field_line):
    if len(got) != len(items):
        return result(what, [f"{len(got)} records for {len(items)} documents"])
    complete, by_field = tally(got, items)
    want = ([complete_line(complete, len(items))] if complete_line else []) + \
        [field_line(k, n, len(items)) for k, n in by_field.items()]
    return result(f"{what} ({complete} of {len(items)} complete; {by_field})",
                  [f"not printed: {w!r}" for w in want if w not in printed_text])


def extract_accident_reports(ns, printed, log):
    d = data("extract-accident-reports")
    ex = d["examples"]
    alone = records(log, "one field for each fact")
    return [
        all_right(log, "the request", ex[:1], "the first report's record is the NTSB's"),
        result("check it prints 'right' for every field", [] if printed["check it"].count("right") == len(d["fields"])
               and "WRONG" not in printed["check it"] else [printed["check it"]]),
        all_right(log, "three reports", ex, "the three records are the NTSB's"),
        result("asked without a make field, the model field comes back with the make in it (all three)",
               [f"{it['id']}: {rec['aircraft_model']!r}" for rec, it in zip(alone, ex)
                if same(rec["aircraft_model"], it["answer"]["aircraft_model"])
                or it["answer"]["aircraft_make"].casefold() not in rec["aircraft_model"].casefold()]
               + ([] if len(alone) == 3 else ["not three replies"])),
        measured(records(log, "measure it"), d["sample"], printed["measure it"],
                 "measure it: the numbers printed are the replies'",
                 lambda c, n: f"{c} of {n} reports with every field right", lambda k, c, n: f"{k:<15} {c} of {n}"),
    ]


def extract_recall_notices(ns, printed, log):
    d = data("extract-recall-notices")
    got, items = ns["records"], d["sample"]
    rows = [("right" if all(same(rec[k], v) for k, v in it["answer"].items()) else "WRONG: ")
            for rec, it in zip(got, items)]
    table = printed["every notice, eight at a time"].split("\n")
    return [
        all_right(log, "the request", d["examples"][:1], "the first notice's record is FDA's"),
        result("check it prints 'right' for every field", [] if printed["check it"].count("right") == len(d["fields"])
               and "WRONG" not in printed["check it"] else [printed["check it"]]),
        result("every notice: each row says 'right' or 'WRONG' as its record is",
               [f"row {i}: {line[-40:]!r} for a record that is {mark!r}" for i, (line, mark) in
                enumerate(zip(table, rows)) if mark not in line or ("WRONG" in line) != (mark != "right")]
               + ([] if len(got) == len(items) == len(of(log, "every notice, eight at a time")) else ["counts differ"])),
        result("validate: the count printed is the count of records the rules pass",
               [] if f"{len(ns['stored'])} of {len(got)} records pass every rule" in printed["validate before you store"]
               and len(ns["stored"]) == sum(not ns["problems"](r) for r in got) else ["count differs"]),
        measured(got, items, printed["measure it"], "measure it: the numbers printed are the records'",
                 lambda c, n: f"{c} of {n} notices with every field right", lambda k, c, n: f"{k:<19} {c} of {n}"),
    ]


def extract_warning_letters(ns, printed, log):
    d = data("extract-warning-letters")
    web = records(log, "a letter about a website")
    got = records(log, "measure it")
    rule = sum(same(ns["addressee"](it["document"], rec), it["answer"]["recipient_company"])
               for rec, it in zip(got, d["sample"]))
    return [
        all_right(log, "the request", d["examples"][:1], "the first letter's record is FDA's"),
        result("check it prints 'right' for every field", [] if printed["check it"].count("right") == len(d["fields"])
               and "WRONG" not in printed["check it"] else [printed["check it"]]),
        all_right(log, "three letters", d["examples"], "the three records are FDA's"),
        result("the two website letters: the model's addressee is not FDA's, the rule's is, the other fields are right",
               [f"{it['id']}: model {rec['recipient_company']!r}, rule {ns['addressee'](it['document'], rec)!r}"
                for rec, it in zip(web, d["website_letters"])
                if same(rec["recipient_company"], it["answer"]["recipient_company"])
                or not same(ns["addressee"](it["document"], rec), it["answer"]["recipient_company"])
                or not all(same(rec[k], v) for k, v in it["answer"].items() if k != "recipient_company")]
               + ([] if len(web) == len(d["website_letters"]) == 2 else ["not two letters"])),
        measured(got, d["sample"], printed["measure it"], "measure it: the numbers printed are the replies'", None,
                 lambda k, c, n: f"{k:<34} {c} of {n}"),
        result(f"measure it: the count with the rule is the replies' ({rule})",
               [] if f"{'recipient_company, with the rule':<34} {rule} of {len(got)}" in printed["measure it"] else ["differs"]),
    ]


def extract_complaint_details(ns, printed, log):
    d = data("extract-complaint-details")
    got, items = ns["records"], d["sample"]
    flagged = [it["id"] for rec, it in zip(got, items) if ns["not_in_text"](rec, it["document"])]
    text = printed["is every value in the text?"]
    return [
        all_right(log, "the request", d["examples"][:1], "the first complaint's record is the form's"),
        result("check it prints 'right' for every field", [] if printed["check it"].count("right") == len(d["fields"])
               and "WRONG" not in printed["check it"] else [printed["check it"]]),
        all_right(log, "three complaints", d["examples"], "the three records are the forms'"),
        result(f"is every value in the text: the count and the complaints printed are the records' ({flagged})",
               [] if f"{len(items) - len(flagged)} of {len(items)} records have every value in the text" in text
               and all(i in text for i in flagged) and len(got) == len(items) else ["differs"]),
        measured(got, items, printed["measure it"], "measure it: the numbers printed are the records'",
                 lambda c, n: f"{c} of {n} complaints with every field right", lambda k, c, n: f"{k:<16} {c} of {n}"),
    ]


# --- tool calls --------------------------------------------------------------------------------------------------------
import re                                                                       # noqa: E402

SLOT = re.compile(r"\[(\w+) : ([^\]]+)\]")


def squeeze(text):
    return "".join(c for c in str(text).casefold() if c.isalnum())


def carried(arguments, tool_name, annotated, argument_for):
    """[(slot, said, argument, found)] for the annotated slots of a command that the tool has an argument for:
    are the annotated words in that argument? "today's" and "today" count as the same, either way round."""
    out = []
    for slot, said in SLOT.findall(annotated):
        name = argument_for.get(tool_name, {}).get(slot)
        if name:
            a, b = squeeze(arguments.get(name, "")), squeeze(said)
            out.append((slot, said, name, bool(a) and (b in a or a in b)))
    return out


def made_up(arguments, annotated):
    """A day or a time in the call although the annotators marked none, or a calendar date in figures."""
    marked = {slot for slot, _ in SLOT.findall(annotated)}
    out = [k for k in ("date", "time") if arguments.get(k) not in (None, "")
           and not marked & ({"date"} if k == "date" else {"time", "timeofday"})]
    return out + [v for v in arguments.values() if isinstance(v, str) and re.search(r"\b\d{4}-\d{2}-\d{2}\b", v)]


def call_is_right(name, arguments, command, d):
    problems = []
    if name != command["tool"]:
        problems.append(f"{command['text']!r}: {name}, the intent's tool is {command['tool']}")
    else:
        problems += [f"{command['text']!r}: {said!r} is not in the argument {arg}"
                     for _, said, arg, found in carried(arguments, name, command["annotated"], d["argument_for"])
                     if not found]
        problems += [f"{command['text']!r}: made up {x}" for x in made_up(arguments, command["annotated"])]
        extra = set(arguments) - {x[2] for x in carried(arguments, name, command["annotated"], d["argument_for"])}
        if extra and name != "no_matching_tool":
            problems.append(f"{command['text']!r}: arguments nobody dictated: {sorted(extra)}")
    return problems


def direct_calls(log, section):
    return [(r["tool_calls"][0]["name"], json.loads(r["tool_calls"][0]["arguments"])) for r in of(log, section)]


def routed_calls(log, section, tool_for):
    """The (tool, arguments) pairs of a section that routes and then extracts: a classification reply, then, unless
    the intent has no tool, an extraction reply."""
    out, rows, i = [], of(log, section), 0
    while i < len(rows):
        name = tool_for[rows[i]["content"]]
        if name == "no_matching_tool":
            out.append((name, {}))
            i += 1
        else:
            record = json.loads(rows[i + 1]["content"])
            out.append((name, {k: v for k, v in record.items() if v is not None}))
            i += 2
    return out


def table_of(calls, sample, tools):
    lines = [f"the right tool for {sum(n == c['tool'] for (n, _), c in zip(calls, sample))} of {len(sample)} commands"]
    for t in tools:
        mine = [n for (n, _), c in zip(calls, sample) if c["tool"] == t]
        lines.append(f"{t:<22} {mine.count(t):2d} of {len(mine):2d}")
    return lines


def tools_voice_commands(ns, printed, log):
    d = data("tools-voice-commands")
    tools = [t["function"]["name"] for t in ns["TOOLS"]]
    one = direct_calls(log, "the request") + direct_calls(log, "six commands")
    wrong_one = direct_calls(log, "where one request goes wrong")
    shown = d["examples"] + d["nothing_fits"]
    routed = routed_calls(log, "route, then extract", d["tool_for"])
    fixed = routed_calls(log, "keep what the user said", d["tool_for"])
    after = [(n, ns["keep_what_was_said"](a, c["text"])) for (n, a), c in zip(fixed, d["made_up"])]
    measured_calls = routed_calls(log, "measure it", d["tool_for"])
    return [
        result("one request: the first command and the six are the right tool with the annotated words in it",
               [p for (n, a), c in zip(one, d["examples"][:1] + d["examples"]) for p in call_is_right(n, a, c, d)]
               + ([] if len(one) == 7 else ["not seven calls"])),
        result("where one request goes wrong: the table printed is the calls'",
               [f"not printed: {w!r}" for w in table_of(wrong_one, d["sample"], tools)
                if w not in printed["where one request goes wrong"]] + ([] if len(wrong_one) == 60 else ["not 60"])),
        result("route, then extract: the six commands and the two without a tool come out right",
               [p for (n, a), c in zip(routed, shown) for p in call_is_right(n, a, c, d)]
               + ([] if len(routed) == len(shown) == 8 else [f"{len(routed)} calls for {len(shown)} commands"])),
        result("keep what the user said: both calls had a day or a time the user did not say, and the check took "
               "it out and nothing else",
               [f"{c['text']!r}: nothing made up in {a}" for (n, a), c in zip(fixed, d["made_up"])
                if not any(k in a and not ns["said"](a[k], c["text"]) for k in ("date", "time"))]
               + [f"{c['text']!r}: still made up in {a}" for (n, a), c in zip(after, d["made_up"])
                  if any(k in a and not ns["said"](a[k], c["text"]) for k in ("date", "time"))
                  or any(re.search(r"\d{4}-\d{2}-\d{2}", str(v)) for v in a.values())]
               + [f"not printed: {json.dumps(a)}" for n, a in after
                  if f"after the check:  {n}({json.dumps(a)})" not in printed["keep what the user said"]]
               + ([] if len(fixed) == 2 else ["not two commands"])),
        result("measure it: the table printed is the calls'",
               [f"not printed: {w!r}" for w in table_of(measured_calls, d["sample"], tools)
                if w not in printed["measure it"]] + ([] if len(measured_calls) == 60 else ["not 60"])),
    ]


# --- PDFs and scans ----------------------------------------------------------------------------------------------------
def extract_pdfs_and_scans(ns, printed, log):
    d = data("extract-pdfs-and-scans")
    doc = d["documents"][0]
    record, tables, scan = ns["record"], ns["from_tables"], ns["from_scan"]
    also = d["also_right"]

    def ok(k, value, answer):
        return same(value, answer) or (k in also and also[k].get(answer) == value)

    text, scan_text = ns["text"], ns["scan_text"]
    return [
        result("the PDF came out as text with its narrative and its four tables",
               [] if text.count("\n|--") == 4 and "was substantially damaged" in text
               and "| Wind Speed/Gusts, Direction:" in text else [f"{text.count(chr(10) + '|--')} tables"]),
        result("the record from the PDF is the test set's (the state as the PDF's header writes it, or as the "
               "narrative does)", [f"{k}: {record.get(k)!r}, the answer is {v!r}" for k, v in doc["answer"].items()
                                   if not ok(k, record.get(k), v)]),
        result("check it says 'right' for six fields and names the narrative's spelling of the state",
               [] if printed["check it"].count("right") == 6 and "the narrative has 'Georgia'" in printed["check it"]
               else [printed["check it"]]),
        result("the five facts from the tables are the ones in the PDF's text layer",
               [f"{k}: {tables.get(k)!r}, the PDF has {v!r}" for k, v in doc["table_answer"].items()
                if not same(tables.get(k), v)] + (["WRONG printed"] if "WRONG" in printed["what only the tables say"] else [])),
        result("the scan came out as text with the same tables",
               [] if scan_text.count("\n|--") == 4 and "| Wind Speed/Gusts, Direction:" in scan_text else ["tables differ"]),
        result("the twelve values from the scan are the twelve from the PDF, and the page says so",
               [] if scan == {**record, **tables} and "from the PDF: True" in printed["a scan"] else [json.dumps(scan)]),
    ]


# --- the recall desk ---------------------------------------------------------------------------------------------------
def conversations(log, section):
    """The conversations of a section, each as (calls, answer): a reply without a tool call ends one."""
    out, calls = [], []
    for r in of(log, section):
        if r["tool_calls"]:
            calls += [(c["name"], json.loads(c["arguments"])) for c in r["tool_calls"]]
        else:
            out.append((calls, r["content"]))
            calls = []
    return out


def recall_call_problems(ns, calls, customer):
    """The one call of a conversation is for the form's vehicle and the campaign numbers the customer wrote."""
    form = customer["vehicle"]
    if len(calls) != 1 or calls[0][0] != "find_recalls":
        return [f"{customer['id']}: {len(calls)} calls {[n for n, _ in calls]}"]
    a = calls[0][1]
    out = []
    if (str(a.get("make")).lower(), a.get("model_year")) != (form["make"].lower(), form["model_year"]) or \
            ns["recalls_for"](a.get("make"), a.get("model"), a.get("model_year")) != ns["recalls_for"](**form):
        out.append(f"{customer['id']}: looked up {a.get('model_year')} {a.get('make')} {a.get('model')}")
    if ns["campaign_numbers"](a.get("campaigns")) != customer["named"]:
        out.append(f"{customer['id']}: asked for {a.get('campaigns')}, the customer names {customer['named']}")
    return out


def recall_answer_problems(ns, answer, customer):
    out = [] if ns["agrees"](answer, customer) else [f"{customer['id']}: the answer is not what the records say: {answer!r}"]
    return out + [f"{customer['id']}: the answer does not say {w!r}: {answer!r}" for w in customer.get("must_say", [])
                  if w.lower() not in (answer or "").lower()]


def tools_recall_lookup(ns, printed, log):
    d = data("tools-recall-lookup")
    first, three = conversations(log, "the request"), conversations(log, "three customers")
    none = conversations(log, "a recall that is not on record")
    measured = conversations(log, "measure it")
    n = len(d["sample"])
    squeezed = lambda text: " ".join(str(text).split())      # noqa: E731
    shown = [(c, a) for (c, a), _ in zip(first + three, d["examples"][:1] + d["examples"])]
    problems = []
    if len(measured) == 2 * n:
        narrow, listed = measured[:n], measured[n:]
        exact = sum(not recall_call_problems(ns, c, cu) for (c, _), cu in zip(narrow, d["sample"]))
        said = sum(bool(ns["agrees"](a, cu)) for (_, a), cu in zip(narrow, d["sample"]))
        with_list = sum(bool(ns["agrees"](a, cu)) for (_, a), cu in zip(listed, d["sample"]))
        for want in (f"campaign numbers:  {exact} of {n}", f"records say:                                    {said} of {n}",
                     f"whole list: {with_list} of {n}"):
            if want not in printed["measure it"]:
                problems.append(f"not printed: {want!r}")
        if not (said >= n - 2 and with_list < said):
            problems.append(f"the recipe's tool {said}, the first version {with_list}: the page says the first is worse")
    else:
        problems.append(f"{len(measured)} conversations ended with an answer, not {2 * n}")
    last = of(log, "a recall that is not on record")[-1]
    return [
        result("the request: one look-up, for the form's vehicle and the customer's campaign number",
               recall_call_problems(ns, first[0][0], d["examples"][0]) if len(first) == 1 else ["not one conversation"]),
        result("the request: the answer says what NHTSA's record says, with the remedy's own words in it, and it is "
               "the answer printed",
               (recall_answer_problems(ns, first[0][1], d["examples"][0])
                + ([] if squeezed(first[0][1]) in squeezed(printed["the request"]) else ["the answer is not printed"]))
               if len(first) == 1 else ["not one conversation"]),
        result("check it prints the look-up, the form's vehicle and the record's remedy",
               [] if squeezed(ns["record"]["Remedy"]) in squeezed(printed["check it"])
               and str(d["examples"][0]["named"]) in printed["check it"] else [printed["check it"][:200]]),
        result("three customers: every look-up is exact and every answer is what the records say",
               ([p for (c, a), cu in zip(three, d["examples"]) for p in recall_call_problems(ns, c, cu)
                 + recall_answer_problems(ns, a, cu)] + [f"answer not printed: {a[:60]!r}" for _, a in three
                                                          if squeezed(a) not in squeezed(printed["three customers"])])
               if len(three) == len(d["examples"]) == 3 else [f"{len(three)} conversations"]),
        result("a recall that is not on record: looked up, found nothing, and the answer says so without a campaign "
               "number of its own; the last request offered no tools and was sent at temperature 0",
               (recall_call_problems(ns, none[0][0], d["not_on_record"])
                + recall_answer_problems(ns, none[0][1], d["not_on_record"])
                + ([] if ns["says_none"](none[0][1]) else ["the answer does not say that nothing is on record"])
                + ([] if last["request"]["tools"] == 0 and "temperature" in last["request"]["keys"] else
                   [f"the last request: {last['request']}"])) if len(none) == 1 else ["not one conversation"]),
        result("measure it: the three numbers printed are the ones the replies give, and the recipe's tool is right "
               "more often than its first version", problems),
    ]


CHECKS = {
    "tools-recall-lookup": tools_recall_lookup,
    "extract-pdfs-and-scans": extract_pdfs_and_scans,
    "tools-voice-commands": tools_voice_commands,
    "extract-accident-reports": extract_accident_reports,
    "extract-recall-notices": extract_recall_notices,
    "extract-warning-letters": extract_warning_letters,
    "extract-complaint-details": extract_complaint_details,
    "classify-safety-complaints": classify_safety_complaints,
    "classify-voice-commands": classify_voice_commands,
    "classify-research-papers": classify_research_papers,
    "classify-forum-questions": classify_forum_questions,
}
