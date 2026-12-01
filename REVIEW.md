# Review instructions

Read `CLAUDE.md` for the project's conventions; this file is only about how to review.

## What Important means here

Reserve Important for findings that would:
- break existing installs on upgrade, or change behaviour without a changelog upgrade note;
- leak data, secrets, internal host names, IPs or customer names into this published tree;
- let a key reach a model, setting or action it is not allowed (allow-lists, guard, thinking policy);
- accept a setting and then ignore it, or silently discard an operator's pin;
- claim GPUs, write files or start processes before a check that should have refused the request;
- edit a merged migration, or break the community snapshot (tests reading `ee/` without a skip).

## Always check

- New `/api/...` routes: auth dependency present (`require_jwt` or stricter), listed in the
  extension identity baseline, documented in `documents/API.md`, API types regenerated.
- New request-path code: fails open (forwards unchanged) on its own errors, and has a test for a
  malformed client value.
- Validation of anything that reaches a path, a shell or SQL: strict full-match pattern, test with
  `..`, `/`, absolute paths and a trailing newline.
- Shared types: when a `Literal` or enum is widened, every model that uses it.

## Do not report

- `frontend/src/lib/api-types.generated.ts` (generated).
- Vendored patches under `deploy/engines/` (pinned upstream code, checked by sha256).
- Style that `ruff format` or the frontend linter already enforces.

Report at most five Nits per review.
