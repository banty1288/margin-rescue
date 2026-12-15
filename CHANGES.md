# Changes in this version

## Audit correctness
- Unjudged free text no longer passes.
- JSON and tool arguments are compared by value.
- Each distinct request counts once; re-running cannot inflate the sample.
- Judge sees the whole conversation and only a real `true` passes. New `calibrate` and `export-labels` commands.
- Fingerprint uses full `system` and `developer` prompts and tool schemas.

## Reliability
- One failed call no longer loses the batch; results are saved as they arrive and runs resume.
- Redaction no longer corrupts stored JSON. Null usage fields and bad lines no longer crash the import.
- TTL erases text only, never verdicts. `metadata_only` mode still produces cost reports.

## Proxy
- Falls back to the original model when a canary call fails; rolls back on a rolling window.
- Relays upstream status and headers, including for streams. Other `/v1/*` paths pass through.
- Loop detection reads the message history. Redis and the empty shadow queue are removed.

## Security, pricing, product
- Each provider has its own endpoint and key, so the allowlist controls where data goes.
- `.dockerignore`, non-root container, proxy bound to localhost.
- `vpc_encrypted_audit` renamed to `local`: nothing was encrypted.
- Report shows estimated savings. Prices updated. Sample input and rules added.

## Breaking
- Delete any old `marginrescue.db`.
- `x-rescue-mode: shadow` now simply passes through.
