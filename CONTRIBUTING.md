# Contributing

## Branches and worktrees

- Create one branch per task: `feat/<short-name>`, `fix/<short-name>` or `chore/<short-name>`.
- Use a dedicated worktree per person or agent. OpenCode creates them under `~/code/worktrees` in this repo, outside the iCloud-synced folder.
- Never commit directly to `master`; open a pull request.

## Before opening a pull request

1. Follow the verification commands in `AGENTS.md` (or run `/verify`).
2. Run `/review` and address every finding, or explain why it does not apply.
3. Add UI strings to both `en.json` and `es.json`.
4. Include screenshots for visible UI changes.
5. Confirm no secrets, `.env` files or generated artifacts are included.

## Agent roles

- `plan`: proposes a change without editing project files.
- `build`: default agent that implements the change.
- `reviewer`: read-only subagent that reports findings by severity and file/line.
- `qa`: read-only subagent that runs the standard verification suite.

Agents never push. The human reviewer merges after CI passes.

## Pull request checklist

- [ ] Scope is limited to one concern.
- [ ] Verification commands pass locally.
- [ ] Both languages updated when text changed.
- [ ] If user-visible functionality, flow, or branding changed, update `docs/depression-detector-brochure-es.pdf` (and any other brochure versions that exist).
- [ ] `reviewer` findings resolved.
- [ ] CI is green.

Branch protection for `master` must be configured in GitHub repository settings; it cannot be enforced from a tracked file.
