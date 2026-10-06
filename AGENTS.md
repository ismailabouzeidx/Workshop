# Repository guidance

Read [.cursor/rules/library-first.mdc](.cursor/rules/library-first.mdc) before
implementing capabilities. The library-first policy applies throughout this repo.

Follow [the architecture](docs/architecture.md) and [roadmap](docs/roadmap.md).
Keep one authoritative simulation owner; UI and future agents share its typed
command boundary. Verify physical results before adding the next layer.

Keep commits small and readable. Use short tagged subjects such as `[feature]`,
`[bug-fix]`, `[refactor]`, `[docs]`, or `[build]`; messages have at most two lines.
Use descriptive branch names without a `codex/` prefix, as requested by the user.
