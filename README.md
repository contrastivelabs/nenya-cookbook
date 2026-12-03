# Nenya cookbook

Eleven worked examples for the Nenya API: classification, extraction and tool calling on real documents.
Every output shown on a page was produced by the code on that page, and every number was measured on a real
test set.

The API is free, needs no key, and speaks the OpenAI protocol: see the [API docs](https://contrastivelabs.com/docs).
The same pages are on the [website](https://contrastivelabs.com/cookbook).

## Quick start

```bash
pip install openai
```

```python
from openai import OpenAI

client = OpenAI(base_url="https://api.contrastivelabs.dev/v1", api_key="none")
reply = client.chat.completions.create(
    model="nenya",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(reply.choices[0].message.content)
```

## The cookbooks

| Job | Cookbook | Measured |
|---|---|---|
| Classify | [Route a vehicle safety complaint to the right engineering team](classify-safety-complaints.md) | 74.8% agree with the filer on 250 complaints; 91.1% where the model is at least 95% sure |
| Classify | [Route a spoken command to the skill that handles it](classify-voice-commands.md) | 78.4% right on 250 commands; 93.0% where the model is at least 90% sure |
| Classify | [File a research paper under its subject area](classify-research-papers.md) | 73.2% right on 250 papers; 90.1% where the model is at least 90% sure |
| Classify | [Send a question to the community that can answer it](classify-forum-questions.md) | 90.0% right on 250 questions; 97.2% where the model is at least 90% sure |
| Extract | [Turn an accident report into a database row](extract-accident-reports.md) | 183 of 189 fields right on 27 reports |
| Extract | [Pull the recalling firm and the quantity out of a recall notice](extract-recall-notices.md) | 85 of 85 fields right on 17 notices |
| Extract | [Log who an FDA warning letter went to, from which office and when](extract-warning-letters.md) | date 22 of 22, office 21 of 22, addressee 21 of 22 with one rule |
| Extract | [Pull the vehicle and the mileage out of a consumer complaint](extract-complaint-details.md) | 128 of 130 fields right on 26 complaints |
| Extract | [Extract from a PDF or a scan](extract-pdfs-and-scans.md) | 70 of 72 fields right on three reports, as PDFs and as scans |
| Call tools | [Turn a spoken command into one function call](tools-voice-commands.md) | the right function for 79.6% of 250 commands with two requests, 70.0% with one |
| Call tools | [Answer a customer from your own records](tools-recall-lookup.md) | 28 of 29 complaints answered as the records have it |

## Run one

```bash
git clone https://github.com/contrastivelabs/nenya-cookbook && cd nenya-cookbook
python classify-voice-commands.py
```

Each cookbook is a page (`.md`) and the same code in one file (`.py`). The documents are in `data/`. What the API
answered when the page was written is in `recorded/`, with the measurements on the whole test sets
(`recorded/full_*.json`). The PDF recipe also needs `pip install docling`.

## How the pages are checked

`python build.py` runs every cookbook against the API, checks the answers and writes the outputs into the pages.
`python build.py --check` confirms, without sending a request, that every page shows what was recorded.

## Found a problem, or want a recipe?

[Open an issue](https://github.com/contrastivelabs/nenya-cookbook/issues). For a wrong answer, paste the request
you sent and the reply you got. Issues are public, so leave out anything personal.

## Privacy

Requests and replies are stored ([terms](https://contrastivelabs.com/terms)). Do not send personal or sensitive
information.

## Licence

The code is Apache-2.0 ([LICENSE](LICENSE)). The documents come from public sources and keep their own terms:
NHTSA, NTSB and FDA records (US public domain), arXiv metadata (CC0), MASSIVE 1.1 (Amazon, CC BY 4.0) and Stack
Exchange questions (CC BY-SA 4.0, each shown with its author and link).
