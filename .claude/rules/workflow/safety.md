# Safety Rules: destructive actions, secrets, dependencies

## Destructive or irreversible actions
Examples: deleting files or data, dropping tables, rewriting git history, `rm -rf`, infra destroy/apply, sending messages or emails, publishing packages, deploying, changing permissions.
1. **Look first.** List or show exactly what will be affected: file list, row count, resource IDs.
2. **Dry-run** when the tool supports it (`--dry-run`, `plan`, `diff`, `SELECT COUNT(*)` before `DELETE`).
3. **Backup or have a rollback path**: snapshot, export, git branch or tag, previous version.
4. **Confirm with the user**, quoting the exact command or target. A confirmation covers that one action only.
5. Prefer reversible alternatives: move to trash or archive over delete, soft-delete over hard-delete, a feature flag over a removal.
- Never run destructive commands against production or shared environments. Hand those to a human with a runbook.

## Git
- **Protected branches** (`main`, `dev` by default; teams change them with `HOOK_PROTECTED_BRANCHES`): the AI never adds, commits, merges or pushes on or to them. Changes reach them only through a PR that a human merges.
- On a feature branch the AI may `git add`, `commit` and `push` without asking: `git switch -c <type>/<desc>` first, `git status` before adding, never stage `.env*` or secrets, commit with `-s` and a message from the `fullstack-kit:git-commit` skill, then open the PR with the `fullstack-kit:git-pr` skill (`gh pr create --base <protected-branch>`).
- Never: `--no-verify`, `push --force` (use `--force-with-lease` on your own branch), `push --all/--mirror/--delete`, local `git merge`, `gh pr merge --admin`. Only the main session writes to git; subagents report back instead. **Merging happens only through a PR, and only when every check on it is green**: `gh pr merge --squash --delete-branch` (bash-guard runs `gh pr checks` first and blocks on failing, pending or missing checks). `bash-guard.sh` enforces all of this.

## Secrets
- Never read, print, log, commit or send secrets: `.env*`, keys, tokens, passwords, connection strings, cookies.
- Don't echo environment variables wholesale (`env`, `printenv`, `set`). Check existence with `[ -n "$VAR" ]`.
- Use secret managers or CI secrets, with `.env.example` holding placeholders only.
- If a secret leaks into code, logs, a ticket or a chat: tell the user immediately and recommend **rotation**. Deleting it is not enough.

## Dependencies
Before adding a dependency, check and report:
- **Need**: can the standard library or an existing dependency do it? Fewer dependencies is better.
- **Health**: last release, open security advisories, maintainer activity, download volume.
- **License**: compatible with the project (watch for GPL/AGPL in proprietary code).
- **Size and transitive deps**: avoid pulling in a large tree for a small helper.
Then:
- Pin versions through the lockfile. Commit the lockfile. Never edit lockfiles by hand.
- Upgrade in dedicated PRs, one major version at a time, after reading the changelog for breaking changes.
- Watch for typosquatting: verify the exact package name and publisher.

## Generated and vendored code
- Don't hand-edit generated files. Change the source (schema, proto, template) and regenerate.
- Don't modify vendored or third-party code in place. Patch upstream, or use the ecosystem's patch mechanism.
