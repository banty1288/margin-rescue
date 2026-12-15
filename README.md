# MarginRescue AI

**Find out whether a cheaper model can replace your current one, using your own traffic.**

- **Offline audit CLI** (main product): replays logged requests on candidate models, compares the answers, applies a statistical gate and writes an HTML report. It never sits in your production path.
- **Canary proxy** (experimental): sends a small share of approved workflows to a cheaper model and falls back to your original model if that call fails.

## Quick start

    python -m venv .venv
    # Windows PowerShell: .\.venv\Scripts\Activate.ps1
    # macOS/Linux:        source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q

    # No API key needed
    python -m marginrescue.cli inspect --input examples/sample.jsonl

    # Calls the provider and costs money. The CLI does not read .env by itself.
    export OPENAI_API_KEY=...          # PowerShell: $env:OPENAI_API_KEY="..."
    python -m marginrescue.cli replay --targets gpt-6-luna --allowlist openai --max-cost-usd 2 --judge-freetext
    python -m marginrescue.cli report

The four sample rows only show the flow. A workflow needs at least 385 distinct requests to pass the gate.
If a provider omits token usage, replay stops early because it cannot enforce the cost budget; those calls are excluded from savings estimates.

## Input format

One JSON object per line, in OpenAI chat format.

| Field | Accepted names |
|---|---|
| Request | `messages`, or `input.messages`, or `input` |
| Answer | `response.choices[0].message`, or `output` |
| Tokens | `response.usage`, `usage`, `usageDetails`, or `prompt_tokens` and `completion_tokens` |
| Optional | `id`, `model`, `session_id`, `tools`, `response_format`, `temperature`, `tool_choice` and other request settings |

Exports from logging tools may need renaming to these fields. No specific tool's export has been tested. Anthropic's native content-block format is not supported.

## How answers are judged

| Output | Rule |
|---|---|
| Tool calls | Same tools in the same order, same argument values |
| JSON | Schema valid, same keys and values at every level |
| Free text | Exact match, otherwise the LLM judge (`--judge-freetext`), otherwise `unjudged` |

Use `--rules examples/rules.example.yaml` to ignore harmless fields.

## Gate results

| Status | Meaning |
|---|---|
| `ELIGIBLE_FOR_CANARY` | At least 385 distinct requests and a Wilson 95% lower bound of 99% or more |
| `FAILED_PARITY_GATE` | Not close enough |
| `SAMPLE_INSUFFICIENT` | Too few distinct requests |
| `UNJUDGED_OUTPUTS` | Some answers could not be checked |
| `INCOMPLETE_ERRORS` | Some calls errored. Run `replay` again; finished ones are not repeated |
| `JUDGE_NOT_CALIBRATED` | Passed, but the judge's error rate has not been measured |

## Calibrate the judge

    python -m marginrescue.cli export-labels --limit 150
    # Mark human_pass true or false in labels.jsonl
    python -m marginrescue.cli calibrate --labels labels.jsonl

By default the 95% upper bound on "judge passes a bad answer" must be 5% or less, which needs at least 73 rejected examples with no false passes. If your candidate makes few mistakes, edit some candidate answers to be wrong and label them `false`.

## Proxy

    uvicorn marginrescue.proxy.gateway:app --port 8080

Point your client's `base_url` at `http://localhost:8080/v1`. Add fingerprints to `approved_routes.example.yaml`, then send `x-rescue-mode: canary`. Without that header, requests pass straight through. `x-session-id` keeps a conversation on one model. Loop detection only raises a metric.

To run the proxy in Docker, use `docker compose up --build` from the project folder. Compose binds it to `127.0.0.1:8080`; the proxy forwards the caller's `Authorization` header and does not need the replay API keys from `.env`.

## Privacy and security

- `replay` and `calibrate` send your prompts to the providers you list in `--allowlist`.
- Emails, phone numbers, PAN, Aadhaar, card numbers and API keys are redacted by pattern. **Names and addresses are not.**
- The SQLite database, report and labels file contain your (redacted) data and are **not encrypted**. Use disk encryption.
- After `TRACE_TTL_HOURS`, stored text is erased the next time the CLI runs. Verdicts and token counts remain. Reports and label files you exported are yours to delete.
- The proxy has no authentication. Do not expose it to the internet.

## Limitations

- Verdicts measure agreement with your current model, which may itself be wrong or vary between runs. To see its natural variation, replay your current model as a target.
- Each request is tested as a single turn. A multi-step agent can still fail end to end.
- Savings are estimates from samples. Cache write charges and batch discounts are not modelled.
- Prices in `rates.example.json` change often. Check them before quoting a number to a customer.
