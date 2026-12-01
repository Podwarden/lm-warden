# LM Warden: notes for Claude

LM Warden is a self-hosted inference gateway: a FastAPI app (`app/`) that loads and supervises
engines (vLLM, llama.cpp, MLX), proxies OpenAI- and Anthropic-style requests to them, and a
Next.js UI (`frontend/`). The KV cache store lives in `lmw_kv/`. Paid editions add `ee/` and
`site/`.

## Working here

- Tests run in the project's deps container: `make test ARGS="<paths> -q"`, `make lint`,
  `make typecheck` (gated on `mypy-baseline.txt`: never add errors), `make format`.
  Frontend: `cd frontend && npx vitest run && npx tsc --noEmit`.
- After an API change, run `make generate-api-types` and commit `frontend/src/lib/api-types.generated.ts`.
- A new `/api/...` route must be added to `EXPECTED_ADDED` in `tests/unit/ext/test_no_extension_identity.py`.
- `tests/unit/test_ruff_format_idempotent.py` fails on unformatted files: run `make format` on what you touch.
- One test calls `os.abort()` and can leave a `core` file in the repo root. Never commit it.
- Migrations are `app/db/sql/NNNN_name.sql`, applied once, in order. Never edit a merged migration;
  add the next number.
- User-visible changes get a `changelog.md` entry; behaviour that existing installs will notice
  gets an upgrade note in it.
- Env vars used by the compose file must be described in `.env.example` (`scripts/check-env-contract.sh`).

## This tree is published

`develop` is mirrored to a public GitHub repository. Code, tests, docs, changelog and commit
messages must not contain internal host names, private IP addresses, customer or person names,
or secrets. `publish/denylist-block.txt` lists blocked strings; the publish job refuses a tree
that contains them.

The community snapshot (`community:snapshot` CI job) strips paid code (`ee/`, `frontend/src/ee`).
A test that reads paid files must skip when they are absent.

## Merge requests

- One open MR in the project at a time (`gate:mr-queue`).
- Merges are semi-linear: bring a branch up to date by merging `origin/develop` into it. No rebases
  of shared branches, no force-push.
- Commit as `PodWarden Team <287369962+Podwarden@users.noreply.github.com>`; no attribution
  trailers.

## Design rules that reviews keep catching

- **A setting that is accepted must take effect.** Never store a value that the code then ignores
  (the "pin accepted, then silently discarded" bug class). Refuse it at write time, or apply it.
  When widening a shared type (for example a `Literal` used by several models), check every place
  that validates with it.
- **Fail closed on capability checks, open on the request path.** Advertising a capability defaults
  to "not available"; optional request rewrites (thinking policy, prompt diet, alias settings)
  forward the body unchanged on error.
- **Validate identifiers in full.** Use `re.fullmatch` (or `\Z`), never `re.match` with `$`, which
  accepts a trailing newline. Any value that reaches a filesystem path must be checked against a
  strict pattern first.
- **Refuse before you claim.** A load that is going to fail must be refused before GPUs are claimed.
- **Keep wire shapes complete.** When adding an entry to a list that clients parse (for example
  `/v1/models`), give it the same fields as its siblings; clients size their context from
  `max_model_len`.
- **Security-relevant layering only tightens.** An alias or a model setting may make a key's guard
  stricter, never weaker; the key's own policy wins over lower layers.
- **Pydantic request bodies** use `extra="forbid"` so a misspelled field is a 422, not a no-op.
