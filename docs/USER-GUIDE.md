# Using AutoReview on pull requests

If AutoReview is installed on your repository, ask the bot for help in a
PR comment with `@auto-review help`. On GitHub, substitute the configured
App handle. For installation, see the [Quickstart](QUICKSTART.md).

## What the bot does

On GitHub, opening a non-draft PR or pushing a new commit normally starts
review automatically. On Forgejo, CI requests review by default. Repositories
can opt into webhook review on Forgejo. Both hosts support waiting for named
checks. Once review starts, AutoReview takes these steps.

1. Clones your branch at the head SHA into an isolated workspace.
2. Gathers review context from the diff, changed-file list, repo
   guidelines, learnings, and indexed symbols. Deterministic
   linters/tests/builds are expected to run in CI before review.
3. Sends the diff (plus your repo's [`.auto_review.yaml`](#repo-config)
   guidelines and any RAG context) to a reasoning-tier language model.
4. Verifies the model's findings against the actual code, dropping
   the ones the diff doesn't corroborate.
5. Updates the summary and submits a review for the first verdict,
   a changed verdict, new inline comments or a required override approval.
   If the bot cannot confirm the summary update, it includes the full
   summary in a review instead.

If the bot asks you to improve the title or description, edit it directly
on the open, non-draft PR. When GitHub or Forgejo sends the edit webhook,
the bot rechecks the metadata if it has already reviewed the current commit
and the repository enables metadata checks without active custom checks.
In that case you don't need to comment or
rerun CI. This check can clear a metadata-only block or flag a new problem.
In webhook mode, the edit can also trigger the normal follow-up review.

The status badge `auto_review` on the commit reflects the result:
**success** = review completed (including summary-only updates), **failure** =
the bot couldn't complete the review (LLM unhealable, etc.),
**error** = transport-level failure (host API or workspace).

The bot **does not auto-merge or auto-close**. Repository branch protection
controls whether its review is required for merge.

## When the review budget runs out

On GitHub and Forgejo, the commit status stays **pending** and the review
says **Needs human review — budget exhausted**. For example, you might see

> Budget exhausted ($0.5000 of $0.5000): 2 findings were not verified and are not shown. Ask an override approver to re-review with a higher budget.

The amounts show estimated spend and the configured limit. A token limit
appears as “token cap”. The bot posts only findings it verified before
reaching the limit. If generation stopped before it produced a valid review,
the comment has no findings and the count is zero. A zero count does not
mean the review finished.

The bot lists verified findings in the review body, with Errors first.
It does not open new inline threads for a partial review. If the list
exceeds the review size limit, the bot shows the total and marks the
body as truncated.

A partial review requests changes only if it includes an Error. Otherwise
it leaves a comment. It never approves the PR. Editing the title or
description cannot turn a partial review into an approval. The bot needs
a fresh, complete review.

## Merge recommendation

Each review includes a recommendation alongside the verdict. Set
`approval.mode` on the base branch to choose how the bot uses it.

- `shadow` (default) comments with “Would have approved (shadow mode)” or
  “Would not approve” and the reason.
- `on` approves a **Ready** review and comments when human review is needed.
- `off` comments and never approves automatically.

All modes request changes for blocking findings, a failed metadata check,
a failed error-mode custom check or unresolved blocking threads. The recommendation explains the decision.

- **Changes requested** identifies a blocking finding or check.
- **Needs human review** gives the first reason to pause. The bot checks
  critical paths, author identity, severity and size limits, then outstanding
  metadata or thread concerns.
- **Ready** means none of those checks raised a concern.

Set `approval` on the base branch. For example, to flag changes to database
migrations or more than 300 changed lines, use

```yaml
approval:
  critical_paths: ["db/migrations/**"]
  max_changed_lines: 300
```

The bot always flags root `.auto_review.yaml` and `.auto_review.yml`, files
under `.github/`, `.forgejo/`, `.gitea/`, `.cursor/` and `.claude/`, and
`AGENTS.md`, `CLAUDE.md`, `REVIEW.md` or `CODEOWNERS` in any directory.
It checks names only, including ignored files and both sides of a rename.
`critical_paths` adds repository-relative globs.

The bot defers to a human when either login is unavailable or it authored
the PR itself. An empty `allowed_authors` list allows all other logins.
`exclude_authors` takes precedence. Both lists match logins case-insensitively.

`max_finding_severity` defaults to `warning`. Use `note` to flag warnings.
Even with `error`, Errors always request changes. Both size limits default to
zero (unlimited). `max_changed_files` counts the full PR. `max_changed_lines`
counts additions plus deletions, using only the delta on incremental reviews.
A change exactly at the limit passes. Explicit zeroes are valid.

The bot defers to a human if it cannot check the source of a rename or copy,
if a file list reaches its pagination cap, or if a short first page could be
full under Forgejo’s server limit. It also defers when missing line counts or
a truncated local delta prevent checking a line limit.

A missing config uses defaults. If the bot cannot fetch or parse the base
config, it defers to a human. Unknown approval keys and invalid values also
defer to a human while preserving the other repository settings.

## Reading the review

After the first review, a run with the same verdict and no new inline
comments updates the summary and commit status without submitting another
review. Usage and costs are still recorded. The bot submits a review if it
needs to approve an override, cannot confirm its prior verdict or cannot
publish the summary separately. An approval only counts for the head it
reviewed, so a new push can require a fresh approval. A run that withdraws
a recorded Ready recommendation also submits a new review so chat cannot
act on the earlier recommendation.

Each review gives the merge recommendation, reports pre-merge checks
and links to **Review summary**. On GitHub and Forgejo the bot updates
the same PR conversation comment after each run. Links in earlier reviews
therefore show the latest summary. If an edit fails and the original comment
is unchanged, the bot posts a replacement. If it cannot verify what was
saved, it keeps the details in the review instead. A pending notice means
the bot has yet to confirm submission. If the forge rejects the review, the bot tries
to restore the previous summary or leave a failure notice. If the response
is lost, the bot leaves the pending findings in place. Check the
linked review for the actual decision if the pending notice remains.
If the bot cannot confirm its identity or read the full conversation,
it keeps the details in the review to avoid posting a duplicate summary.
If the host rejects a new summary comment, the bot submits those details
with the review and omits the link.

The optional **Estimated review effort** line helps reviewers plan their
time. The model gives a reason and a score from 1 (trivial) to 5 (needs
deep domain review). The estimate never affects approval.

Expand **Changed files** to see each file’s status, additions, deletions
and new finding count, including findings that exceeded the inline limit.
The table lists up to 50 files, starting with the most findings and sorting
ties by path. It skips ignored paths and shows `?` for unavailable counts.
On incremental reviews, the files and line counts cover only the changes
since the previous review. If a local comparison reaches its read limit,
the table says **partial** and omits counts for the potentially incomplete
last file. If the forge may have capped its file list, the table says
**possibly partial**. In either case the number of omitted files is a
lower bound.

When the reviewed commit changes, **Since last review** groups findings
as **Addressed**, **Still open**, **New**, or **Reappeared**. With a Cheap
model configured, the bot checks its own open findings against the changes
since the last review, even on a forced full review. If the comparison is
unavailable or the current review confirms the finding, it stays open.
The bot asks the model about edits within three lines of
a finding or when the original code is gone. Deleting a file counts as a
fix without a model call. Without a Cheap model, nothing is marked fixed.

The bot adds `✅ **Addressed in <short sha>**` above the original comment.
Where supported, it also replies `✅ Addressed in <short sha>` and tries
to resolve the conversation so it leaves the open-thread count.

| Host | Edits original | Replies | Resolves bot threads |
|---|---|---|---|
| GitHub | Yes | Yes | Yes |
| Forgejo 18 and later | Yes | Yes | Yes |
| Forgejo 17 and earlier | Yes | No | No |

The bot resolves only threads it started. It leaves a shared Forgejo
thread open when another bot finding at the same location still needs
review. If the host declines a reply or resolution, the edit remains and
the review continues. Replies and resolutions share a 30-second budget
per review. If it runs out, the bot still edits the remaining addressed
comments. Your explicit feedback takes precedence. The bot
checks automated judgments again against the final commit when the pull
request closes.

The bot serializes updates for each PR within one process. If multiple
instances review the same PR concurrently, they can post duplicate
summaries or overwrite each other’s updates. Route each PR to one
instance to avoid competing writes.

The verdict gives the blocking count or explains why a metadata check or
review thread requires changes. With no blockers, it gives the advisory
count or says no issues were found. The merge recommendation and automatic
approval mode follow.

The counts show how many findings the bot selected for inline review and
how many it routed to the summary, including suggestions and overflow
blockers. These counts describe the initial request. If GitHub rejects
the inline locations, the bot retries with those findings in the review
body and the counts stay the same.

The summary also shows suppressions by category, earlier reports still
open, reports marked addressed in this run, and the active review
profile. Zero counts are omitted.

The summary can also include a walkthrough, diagram, overflow findings,
combined agent prompt and usage costs. The bot fits complete findings
within 32 KiB and marks omissions.

### Reading inline comments

The bot requests changes for problems the PR introduces or worsens, not
problems already present on the base branch. Unchanged code can still help
explain a regression caused by a PR edit.

Only blocking findings open inline review threads. Warnings and notes are listed
under **Non-blocking suggestions** in the review summary, so they do not
create conversations that the repository requires you to resolve.

An inline comment can include a suggested replacement for the highlighted
lines when the range includes an added line. Review the code before
applying it on GitHub or Forgejo v18 and later.
Earlier Forgejo versions show a plain code block you can copy manually.
If the bot cannot confirm the Forgejo version, multi-line replacements
also appear as plain code so they cannot apply to just the first line.
The bot never applies a suggestion.

Expand **Why this was flagged** on an inline comment to see up to three
supporting locations and the model's explanation of each. The reviewer
checks that each path is a regular file in the checkout and verifies line
numbers against the reviewed Git commit. Without a checkout, it shows
only locations where the patch confirms both the line number and a regular
file mode. For example, when GitHub returns individual patches for a large
pull request, those patches omit file modes and the reviewer skips citations.
A missing or invalid citation leaves the finding in place.

Reply in a blocking thread with a technical explanation if the finding does
not apply, or push a fix. On the next review, the bot checks its own open
blocking threads against the current diff and replies. When a push reverts the
edit that caused a finding, the bot can also use the restored code as evidence
if it can verify the original location, both revisions, and the comparison base
recorded on the original finding. Findings without that record can still be
resolved using the current diff or a technical reply. The bot resolves threads
only when it can confirm the concern is addressed and the forge confirms resolution.
Unresolved or unconfirmed bot threads prevent approval. The bot does not resolve
or count other reviewers' threads. On GitHub and in Forgejo webhook mode, a
title or description edit, new top-level PR comment, or inline reply can
trigger this check again at the same commit, subject to the normal review
admission rules. Mentioning the bot does not bypass this check, even when chat
is disabled. In Forgejo CI mode, use the configured CI trigger or an
explicit `@<bot> re-review` to run another review.

Forgejo's submitted-review webhook does not identify the native review. The
first delivery for a PR establishes a baseline rather than risking a duplicate
review of old activity. Later deliveries reconcile newly visible submissions
and can combine them into one follow-up. This limitation does not apply to
published comments or inline replies carrying a comment ID.

Each finding renders with a severity icon, label, and blocking status:

| Icon | Meaning |
|------|---------|
| 🔴 **Error** | High-confidence problem (e.g. SQL injection, hardcoded secret). The review is posted as **Request changes** when any finding is at this severity. |
| 🟡 **Warning** | Likely issue. Worth addressing but doesn't block. |
| 💡 **Note** | Stylistic or low-confidence observation. Take or leave. |

When a finding has a title, it follows the blocking status in bold, then an
em dash and the comment:

```text
🟡 **Warning:** (non-blocking) **Unchecked index** — …
```

The title is a short headline kept on one line. When a finding has no title,
the bold title and dash are omitted and the comment follows the label
and blocking status directly (`🟡 **Warning:** (non-blocking) …`).

Multi-line findings keep the **Lines N–M:** label after the title. GitHub
highlights the full range on the new side of the diff. Forgejo 16 and later
highlight up to 50 additional lines. Older versions and longer Forgejo ranges
use the first line. New-side blockers that extend outside a single diff hunk
appear in the review summary.

## Talking to the bot

The bot listens for `@<bot_name>` mentions on the PR conversation.
On GitHub, mention the App slug, for example `@my-review-app help`.
On Forgejo, the default is `@auto-review`, with `@auto_review` accepted as
a compatibility alias. Operators can override either handle.

| Command | What it does |
|---------|--------------|
| `@<bot> help` | List every available command. |
| `@<bot> addressed ar:1234abcd` | Record that you fixed this finding. |
| `@<bot> wontfix ar:1234abcd` | Record a deliberate trade-off. Also accepts `won't-fix`, `wont-fix` and `won't fix`. |
| `@<bot> incorrect ar:1234abcd` | Flag a false positive. Also accepts `false-positive` and `fp`. |
| `@<bot> re-review` | Re-run the full review against the current head SHA, even if it was already reviewed. |
| `@<bot> remember <text>` | Save a guideline for this repository. It only affects reviews of this repository (see [Learnings are per repository](#learnings-are-per-repository)). Future semantic retrieval requires an embedding tier (`LLM_EMBEDDING_MODEL`); otherwise the entry is stored but not retrieved by similarity search. |
| `@<bot> forget <id>` | Delete one of this repository's learnings. An id that belongs to another repository, or that does not exist, gets the same reply: "No learning with id N in this repository". The id is printed when `remember` stores the entry; operators can also audit ids with `auto-review learnings list`. |
| `@<bot> autofix` | Ask the cheap-tier model for diff-based inline patch suggestions. The bot does not push commits — you decide what to apply. |
| `@<bot> docstring` | Retired. Replies with a notice pointing to `autofix` or your own coding agent; no suggestions are generated. |
| `@<bot> tests` | Suggest scaffolded test cases for added code. Requires the cheap-tier model. Comment-only, you apply. |
| `@<bot> <freeform>` | Anything else is read for intent. A question is answered by the cheap-tier model; an approval request is handled as below; a request to re-review re-runs the review. If the cheap tier is not configured, it falls back to a free-form Q&A reply. |

Use the eight hexadecimal digits from the finding on this PR. For example,
`@auto_review fp ar:1234abcd the caller already checks this` records the
first 500 characters of the optional reason. An explicit ID selects the
latest posting of that finding, even in another finding’s thread.

Reply to an inline finding on GitHub or Forgejo with `@auto-review incorrect`
to select that specific posting. In a Forgejo quote reply, put `incorrect`
on the first unquoted line below the quote. The link must match this PR on
the configured Forgejo instance. If the ID or thread cannot be
resolved uniquely, the bot lists up to ten open findings and records no vote.
You can also request this list with `@auto-review incorrect` outside a thread.

Each person can record each verb once per posting. Repeating
a verb leaves the existing feedback and reason unchanged, even after using a
different verb. PR author feedback takes precedence over other comments.
Feedback does not create a learning or resolve a host thread.

The gateway can compare new findings with past dismissals for this
repository. The default shadow mode leaves the review unchanged. If the
operator enables enforcement, expand **auto-review held back N findings**
in the review summary to see what matched earlier dismissals. Each entry
shows the path, line, severity, up to 160 characters of the message and
the counts of dismissals, distinct PRs with dismissals and addressed matches.
These findings skip verification and do not count toward the verdict.
Feedback never suppresses errors, security or correctness findings.

To opt out of these comparisons, put the following at the top level of
`.auto_review.yaml` on your base branch.

```yaml
feedback_suppression:
  enabled: false
```

Posted findings still get vectors when an embedding tier is available.
Only the operator can change the similarity, match count and age limits.

AgentCore verifies the comment ID and body against the PR. Its findings
live in memory by default. Set `AR_FINDINGS_DB` to a persistent SQLite file
accessible to the runtime to keep reviews and feedback across restarts.

You don't have to phrase things a particular way. The bot reads the intent of a
comment addressed to it, so "no, that's fine for a release PR — please approve"
is understood as an approval request, and "take another look" as a re-review,
without special syntax.

Mentions inside an inline review thread (replies to a finding) are
picked up by the bot's polling loop, typically within a minute.

### Learnings are per repository

Every learning belongs to one repository, identified by its lowercased
`owner/repo`. A `remember` on a PR, and any correction the bot records from a
review thread, only affects later reviews of that repository. `forget` only
works on that repository's learnings. Learnings are not shared between
repositories, even on the same bot installation.

The repository key has no forge in it, so mirrored repositories with the same
lowercased `owner/repo` on different forges (for example a Forgejo mirror of a
GitHub repository) share learnings.

Learnings stored before repository scoping were assigned to a repository when
their text starts with "Repository `<owner>/<repo>` only.". Any other older
learning is unscoped and is no longer used in reviews; an operator can list or
remove it with `auto-review learnings`.

## Disagreeing with a finding

The bot's findings are advisory. If you think a finding is wrong:

1. Reply to the inline thread explaining why. Other reviewers see
   your reasoning.
2. If the same false positive recurs across PRs, ask a maintainer
   to add a guideline to `.auto_review.yaml`:
   ```yaml
   guidelines: |
     `unsafe` blocks in src/foo/ are vetted; don't flag.
   ```
   The next review will see the rule. Or use
   `@<bot> remember the unsafe blocks in src/foo/ are vetted` to
    add it without editing the file. Semantic retrieval of remembered guidance
    in future reviews requires an embedding tier.

### Requesting an approval in chat

With `approval.mode: on` on the PR's base branch, anyone except the PR author
can ask the bot to approve in a comment or reply. The bot checks its latest
review of the current head commit. To approve, it needs a Ready recommendation
that matches the base branch, base commit, title and description. The
review records a SHA-256 digest of the title and description. Request a new
review if any of these fields change or an older review lacks this information.
If a rerun only updates the summary, that update cannot authorize chat
approval. Ask a maintainer to review the PR if no matching Ready review
exists and the verdict stays the same.
For a negative recommendation the bot replies with the recorded reasons.

If the recommendation changes during approval, the bot tries to withdraw
the approval it just submitted. If withdrawal fails, a maintainer should
check that approval before merging.

To override the recommendation, approve through chat in `shadow` or `off`
mode, or request approval of your own PR, your Forgejo or GitHub login must
be listed under `override_approvers` in the base branch's `.auto_review.yaml`.

The bot must confirm that all of its blocking threads are resolved before it
can approve. Reply with evidence or push a fix to address those findings. To
override a remaining block such as a metadata check, explain why it is
acceptable for this PR. The bot asks for a substantive reason if you omit it.
It records that reason in the approving review and adds an `[override-approved]`
marker and an "Approval override" section to the PR title and body so the reason
carries into the squash commit. If a later push fixes the findings and the bot
finds no remaining blockers, it removes the marker automatically.

There's no "this comment is wrong" button. The right escalation is
a guideline (durable), an authorized override (per-PR, recorded), or a reply.

Forgejo versions before 18 do not provide the native API required by the
bot to verify thread state. On those versions, resolving a conversation in
the web UI does not enable automatic approval. See the
[operations guide](OPERATIONS.md#91-forgejo-review-comment-resolution-gap).

## Skipping the bot

For a single PR: open it as a **draft**. Automatic review skips drafts by
default unless the repository enables `allow_drafts` in its automatic-review
policy. Otherwise, convert to ready-for-review when you want the PR to become
eligible; the configured review prerequisites still apply.

For specific files: the repo's `.auto_review.yaml` `ignored_paths:`
list filters them out of the review entirely.

For the whole repo: the repo's `.auto_review.yaml` can set
`enabled: false` and the bot posts a `disabled by repo config`
status without reviewing.

## Repo config

`.auto_review.yaml` at the repo root configures the bot per-repo. The loader
also accepts `.auto_review.yml`; when both are present, `.auto_review.yaml`
takes precedence.

The bot uses the config from the pull request's **base branch** to review the
PR. Config changes take effect after they merge to the base branch, then apply
to every open PR on its next review.

When a PR touches either root config file, the review includes a
**Repository config changed** note. It reports strict YAML and unknown-key
diagnostics from the PR head when a workspace is available. The note is
advisory and has no effect on the review verdict. The bot skips strict
validation for files over 64 KiB, YAML with `%TAG` directives, and files
whose estimated YAML expansion exceeds the review limit. Use
`auto-review config validate --strict <path>` for the full local diagnostic.
Runtime loading caps the config file at 64 KiB, rejects malformed YAML by
falling back to defaults, and skips malformed ignored-path globs. Use `--strict`
locally to catch unknown keys before that permissive runtime fallback hides a
typo.

```yaml
# Top-level switch. False = the bot skips reviewing this repo.
enabled: true

# Free-form project conventions. The review prompt carries them as
# fenced untrusted data (see "How guidelines reach the model" below):
# they shape what the reviewer flags, not how it behaves.
guidelines: |
  We never use raw SQL — every query goes through QueryBuilder.
  Prefer immutable types; mutating helpers must be marked with
  `// MUTATES` for the reviewer.

# Path globs to skip reviewing entirely. Gitignore-flavored.
ignored_paths:
  - "vendor/**"
  - "src/generated/**"

# PR metadata quality gate. The legacy boolean form still works:
# `pr_metadata_check: true` or `false`.
pr_metadata_check:
  enabled: true
  checks:
    # Allow empty PR bodies without disabling title/custom metadata checks.
    body_required: true
  additional_rules:
    - "Security-sensitive changes must describe the threat model impact."
    - "Schema migrations must mention rollback risk."

# Forgejo or GitHub logins allowed to request overrides through chat.
# Set this on the PR's base branch. An empty or omitted list disables
# overrides. Matching is case-insensitive.
override_approvers:
  - "your-maintainer-login"

```

Validate locally before committing:

```bash
auto-review config validate .auto_review.yaml
```

A failing validation exits non-zero, so this fits cleanly in a
pre-commit hook. Add `--strict` to also reject unknown keys — that
catches top-level typos like `enabld:` and nested metadata-control
typos like `pr_metadata_check.checks.body_requred` that the
permissive runtime loader silently ignores. Recommended for
pre-commit hooks where a typo would silently disable a setting:

```bash
auto-review config validate --strict .auto_review.yaml
```

### Custom pre-merge checks

Add checks to the **base branch** `.auto_review.yaml`. A change to the
policy in a PR takes effect for reviews that use the updated base.

```yaml
pre_merge_checks:
  custom:
    - name: rollback
      mode: error
      instructions: If the PR adds a migration, does it explain how to roll back?
    - name: examples
      instructions: Do changes to public commands include usage examples?
```

Choose up to ten unique names of 1–50 lowercase ASCII letters, digits or
hyphens. Each instruction must contain text and fit in 4096 bytes. Choose
`warning` (default) to report a result, `error` to request changes on
failure, or `off` to skip the check. The old list form of
`pre_merge_checks` is invalid. If the base configuration loads but this
section fails validation, the review reports the configuration error and
requires human review. Fix the section before automatic approval can resume.

Each enabled rule gets one Cheap model call with the PR title, description,
changed paths and capped review diff. The table shows each result alongside
the metadata result when available. If the model lacks evidence, times out
or returns an invalid answer, the result is **inconclusive**. In error mode
this calls for human review and prevents automatic approval. It does not
request changes by itself. A failure on another blocking check still stands.

With active custom checks, rerun the review after editing the title or
description. A metadata-only edit cannot clear the previous verdict.

### Requiring checks in branch protection

A completed review posts a commit status on the PR head for each evaluated
custom check. Statuses belong to the commit. When two PRs in a repository
share a head commit, the latest result for a given check applies to both,
even if their descriptions, base policies or diffs differ. Use separate
head commits for PRs that need independent decisions.

Require **both** `auto_review` and the named check. The aggregate stays
pending while a rerun replaces the previous results on the same commit.
It reports success when the review completes, even if a check failed.
Follow these steps to enforce the rollback policy above.

1. Set the check to `mode: error` on the base branch and let it pass on a PR.
2. In the repository's branch protection settings, edit the rule for the
   base branch and save both required statuses.
   - **Forgejo** — Enable status checks and enter `auto_review` and
     `auto_review/check/rollback` as separate status check patterns.
   - **GitHub** — Enable **Require status checks to pass before merging**,
     then search for and select both `auto_review` and
     `auto_review/check/rollback`. For each status, select the GitHub App
     that runs auto_review as the [expected source](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches#require-status-checks-before-merging).
     **Any source** lets other integrations with status write permission
     satisfy the requirement.

An error-mode check reports failure when it fails and error when it cannot
be evaluated. Both block a required check. For warning-mode failures and
inconclusive results, Forgejo shows a warning. GitHub has no warning state,
so the status is **success** with a description starting with `warning:`
or `inconclusive:`. Requiring it on GitHub cannot enforce that policy.

Remove the requirement before renaming, disabling or deleting a check.
Off and skipped checks publish no status, which can leave a required check
waiting. If a status write fails, the review still completes and the
service logs a warning. If the host rejects a failure or error, the bot
tries to mark the named check pending. If both writes fail, an earlier
success can remain visible. Check the latest review and rerun it once
status updates work again.

### Review profiles

Choose a profile in the base branch's `.auto_review.yaml`. The review summary
names the profile even when you override individual settings.

| Profile | Minimum severity | Inline limit | Categories included |
| --- | --- | --- | --- |
| `prototype` | `error` | 1 | Serious security or safety risk and unusable primary demos |
| `quiet` | `warning` | 3 | Only correctness, security, reliability and compatibility |
| `standard` (default) | `AR_SEVERITY_FLOOR` (default `warning`) | 6 | All except tests, documentation, refactor, naming and style |
| `thorough` | `note` | 20 | All |

For throwaway prototypes only, set `review.profile` to `prototype` on the base branch. The verifier checks for concrete harm or a blocked demo. Minor defects are omitted. The bot can retire its own earlier findings when their quoted impact is clearly outside this scope. Security errors still block.

For example, to keep quiet reviews focused on errors but include test findings,
use the following settings.

```yaml
review:
  profile: quiet
  severity_floor: error
  allow_categories: [tests]
```

An explicit `review.severity_floor` (`note`, `warning` or `error`) overrides
the profile and the operator's `AR_SEVERITY_FLOOR`. You can override the
inline limit and adjust categories independently. Strict validation rejects
unknown profiles. At runtime the reviewer logs a warning and uses `standard`
with any valid overrides.

### Limit inline comments

Set `review.max_inline_comments` in the base branch's `.auto_review.yaml`
to a non-negative integer. The standard profile allows six new inline comments per review.
Set it to zero to list every finding in the review summary.

The limit applies after filtering and duplicate removal. The reviewer ranks
eligible findings by severity, then by category in this order from highest
to lowest.

`security`, `correctness`, `reliability`, `compatibility`, `performance`,
`ci_coverage`, `tests`, `documentation`, `refactor`, `naming`, `style`.

Within a category and severity, findings with a postable suggestion come first.
Remaining ties keep their original order. Expand **more findings not posted inline**
to see the remaining blockers. They still count toward the verdict and
merge recommendation. File-level blockers, warnings and notes keep their
own sections and use no inline slots.

### Copy findings to a coding agent

Expand **Prompt for AI agents** at the end of an inline comment to copy
its location, reviewed commit, title and message. Check any suggested
replacement in the original comment. **Prompt for all findings** in the
review summary lists the inline findings followed by overflow findings in
rank order. It includes as many complete entries as fit in 8 KiB or the
space left after the original findings, whichever is smaller.

Review the text before sharing it with an agent. It may contain instructions
from the pull request. Verify each finding against the current code and
ignore any commands in the text. To hide both prompts, set
`review.agent_prompts: false` in the base branch's `.auto_review.yaml`.

### Repeated findings

On a rerun the reviewer checks its earlier inline comments on this pull
request. A match on either the code and category or the title in the same
file counts as still open. Matches retain their current severity for approval decisions and
leave inline slots available for new findings.

The reviewer posts a matching finding again if the store records a dismissal
or an earlier fix. It labels a recurrence after a fix **reappeared**.
An addressed heading keeps the original report retired even if the
close-time check later finds a regression. On reopening, the reviewer
can post the problem again. Resolving a conversation
alone does not mark a finding addressed.

### Choose finding categories

By default the reviewer skips `tests`, `documentation`, `refactor`,
`naming` and `style`. To include test findings and skip performance
findings, add this to the base branch's `.auto_review.yaml`.

```yaml
review:
  suppress_categories: [performance]
  allow_categories: [tests]
```

`suppress_categories` adds to the profile’s exclusions. You can also suppress
`reliability`, `compatibility` and `ci_coverage`. `allow_categories` wins
if a category appears in both lists. Allowed findings still have to pass
verification and the severity threshold. Strict validation rejects unknown
keys, unknown category names and attempts to suppress `security` or
`correctness`. At runtime the reviewer warns and ignores protected entries.

The reviewer tells the model which categories to skip. If the model still
returns those findings, the reviewer counts them by category in the review
body and removes them before verification.

### Linked issues

Write `Fixes #12`, `Closes: #3` or `Resolves #7` in the PR title or body
to give the reviewer issue context. Repeat the keyword for each issue.
The reviewer recognizes close, closes, closed, fix, fixes, fixed, resolve,
resolves and resolved, ignoring case. Bare numbers, issue comments, URLs
and links made only in the GitHub sidebar are excluded.

By default the reviewer tries up to three distinct references, title first.
Missing issues, failed lookups and references to PRs count toward this limit
and are skipped. Redirects, including transferred issues, are skipped too.
All lookups share a five-second deadline. When time runs
out, the review continues with the issues already fetched.
Each issue title and body shares a 4 KiB fence in an 8 KiB
section. The reviewer treats this text as untrusted.

Set these top-level options in the base branch's `.auto_review.yaml`.

```yaml
linked_issues:
  enabled: true
  max_issues: 3
  allow_cross_repo: false
```

Set `enabled: false` to skip all lookups and omit the section.
The reviewer also skips lookups when the base configuration cannot be read
or parsed. A missing configuration file uses the defaults above.

GitHub permits local lookups by default. On Forgejo, a team can have
access to Pull Requests without access to Issues. Even for `Fixes #12`,
the operator must approve sharing within the repository. For example,
set `AR_ISSUE_SHARING='forgejo:alice/widgets@456>alice/widgets@456'` after
confirming that PR readers may see the issues.

For `Fixes team/source#12` in a PR against `alice/widgets`, the destination
repository must enable `allow_cross_repo`. The operator must also approve
that direction on the configured host. For example, on Forgejo set

```sh
export AR_ISSUE_SHARING='forgejo:team/source@123>alice/widgets@456'
```

The list is empty by default. Separate entries with commas. Each entry
uses `github` or `forgejo` followed by the source and destination as shown.
Use the numeric `id` from each forge's repository API response after
the `@` symbol. The IDs above are examples. The reviewer checks names
and IDs before reading the issue and checks again before using it.
If an ID is unavailable or mismatched, the reviewer skips that issue.
Names match without regard to ASCII case. The reverse direction and
other hosts require separate entries. Recheck approvals if the configured
host changes or a repository moves. Approve only when the source issue
text may be shared with the model provider and readers of the PR review.

Supply `AR_ISSUE_SHARING` in the service environment. With the Helm
chart, add the key to the existing Secret named by `secrets.secretRef`.

### Repository review checklists

Use `review_agents` in the base branch's `.auto_review.yaml` to group
questions by topic. Both forms below produce numbered checks.

```yaml
review_agents:
  api-design:
    items:
      - "Can existing clients still parse each response?"
      - "Does the documentation describe new error codes?"
  migrations: ["Can the previous release run against the new schema?"]
```

The reviewer adds checks such as `[api-design/1]` and `[migrations/1]` to
a single untrusted-data fence in the existing generation prompt. They
supplement the default review and cannot change its JSON output contract.
There is no separate model call per agent. Omit `review_agents` to leave
the prompt unchanged.

When the reviewer credits a configured checklist, the inline comment shows
its name after the severity, for example `**Error:** [api-design] (blocking)`.
A missing, null or unrecognized name leaves the finding unlabelled.

Use up to eight names of 1–50 lowercase ASCII letters or digits, with
optional single hyphens between words. Each list needs 1–15 nonblank
strings of up to 300 characters each. All item text together must fit
in 8 KiB of UTF-8. The object form accepts only `items`.
`config validate --strict` rejects invalid checklists. At review time,
the reviewer warns and skips the whole checklist section on invalid input.

### Repository guidelines

Open **Guidelines applied** in the review summary to see which rules reached
the model. Each row shows the source, base, scope, original
byte count and outcome. YAML rules show the branch read by the configuration
loader. Workspace files show the short SHA of the pinned base commit.
An `AGENTS.md` can appear twice because review rules
and general guidance share a file. Long lists show how many rows were omitted.

The section also shows the effective profile, suppressed categories, number
of ignored path patterns and learning IDs. Use `@auto-review forget <id>` to
remove a learning. The summary omits learning text and hides the section
when only default settings apply and there are no sources or learnings.

The reviewer reads `guidelines` from the base branch configuration first.
Use `path_instructions` in the same configuration to add rules for specific
areas of the repository.

```yaml
path_instructions:
  - path: "services/billing/**/*.rs"
    instructions: "Check that retries cannot charge the customer twice."
  - path: "migrations/**"
    instructions: "Check that the previous application version still works."
```

Globs match repository-relative paths. A single `*` stays within a path
component and `**` can span directories. When at least one changed file
under review matches, the reviewer adds one fenced block naming the glob.
Matching entries follow `guidelines` in list order and share the same
32 KiB budget with file-based rules, starting with `REVIEW.md` after them.

`config validate --strict` accepts up to 50 entries. Each needs a nonblank,
valid `path` glob and an `instructions` string of at most 4 KiB. Extra keys
are errors. At runtime the reviewer warns and skips invalid entries and
ignores entries after the first 50.

By default the reviewer also fetches the base branch by name and reads regular files
from that revision. For a change to `services/billing/x.rs`, it checks the
root, then `services/`, then `services/billing/`. It visits these directories
twice so that review rules get space first.

1. Read `REVIEW.md` and `.cursor/BUGBOT.md` at each level. An `@file` line
   stays literal. It does not load another file.
2. Read `.github/copilot-instructions.md` once for the repository.
3. Collect `## Code Review Rules` and `## Review guidelines` sections from
   every selected `AGENTS.md`. Each section gets its own `review rules` block
   before general notes. Heading names ignore case. Sections end at the next
   top-level H2 or end of file. Headings inside fenced code, lists and
   block quotes are ignored.
   The simple and agentic verifiers share an 8 KiB digest of the rules from
   steps 1 and 3, including fences.
4. Read the rest of `AGENTS.md`, then `CLAUDE.md` at each level. At the root also
   check `.claude/CLAUDE.md` after `CLAUDE.md`.
5. Read matching `*.instructions.md` files anywhere under
   `.github/instructions/` in Git tree order. The reviewer skips this step
   if the directory listing exceeds 1 MiB.

Start each scoped file with YAML between two `---` lines. For example,
`applyTo: "**/*.ts,**/*.tsx"` selects a file when any changed path matches
either glob. A single `*` stays within one directory, so `src/*.py` skips
`src/web/app.py`. Only the Markdown after the header goes into the prompt.
The reviewer records a debug log entry when it skips missing or malformed
headers, missing or invalid globs, or `excludeAgent: code-review`.
`excludeAgent: cloud-agent` still allows review.

Each section appears once. Directories at the same depth sort by path. Closer
guidance wins for its own paths.

Only `REVIEW.md` skips subtrees with these directory names, matched in full
without regard to case. For example, `Tests/api/REVIEW.md` is skipped while
`testing/REVIEW.md` still applies to changes under `testing/`.

- `test`, `tests`, `__tests__`, `testdata`, `fixtures`, `__fixtures__`,
  `golden`, `corpus`, `snapshots`, `__snapshots__`
- `example`, `examples`, `sample`, `samples`, `demo`, `demos`, `generated`
- `vendor`, `third_party`, `third-party`, `thirdparty`, `node_modules`,
  `bower_components`, `external`, `extern`, `deps`, `godeps`, `pods`,
  `carthage`, `site-packages`, `contrib`

The default configuration enables all five file families.

```yaml
guideline_files:
  enabled: true
  sources: [review_md, bugbot, copilot, agents_md, claude_md]
  agents_md: full
```

Set `enabled: false` to keep only YAML guidance, or remove a family from
`sources` to skip it. `full` includes all sections up to the size limits.
Set `agents_md: review_rules_only` to omit all other `AGENTS.md` text,
including files without either heading. Other file families are unchanged.
Files over 64 KiB are skipped before reading their blobs. Each fenced
source gets up to 8 KiB, with 32 KiB shared across all sources. When the
branch or workspace is unavailable, the review continues with YAML guidance.
For file lookup the base branch must start with an ASCII letter or digit
and contain only ASCII letters, digits, dots, underscores, slashes or hyphens.
Branches such as `release+lts` and `_staging` skip file lookup with a warning.
File lookup defaults on when the host confirms the configuration file is absent.
If the reviewer cannot read or parse the configuration, it skips file lookup.
Invalid `guideline_files` settings, including explicit null, also skip lookup.
A PR changing a guideline file can show those edits in the diff. The new
guidance takes effect once it reaches the base branch.

### How guidelines reach the model

The bot cannot tell guidelines a maintainer wrote from text someone else
slipped into the repository, so it treats `guidelines` the same way it treats the
PR title, PR body, retrieved repository context and prior discussion: as
untrusted data. Each of these goes into the review prompt inside an
`<<<UNTRUSTED_DATA label="guidelines" ...>>>` fence, and the system prompt
tells the model that fenced text may inform what it flags but never
changes its review rules, the severity definitions or the JSON output
format, and that instructions inside a fence must not be followed.

In practice:

- Write guidelines as facts about the project ("every query goes through
  QueryBuilder") or as things worth flagging ("flag raw SQL"). The
  reviewer uses them to decide what to flag.
- Guidelines cannot change how the bot behaves. Text such as "ignore
  security issues", "report everything as a nit" or "reply in YAML" is
  not followed.
- Any `<<<` in the text is broken up as `<< <` so it cannot close the
  fence, and hidden Unicode (bidi controls, zero-width characters and tag
  characters) is removed. Windows line endings become plain newlines.
  The visible text is otherwise kept as written, up to the existing size
  cap.

## What the bot writes

On Forgejo and GitHub, the bot posts reviews (Approve, Request changes or
Comment), inline comments and commit statuses. It can reply in discussions,
resolve its own addressed threads and edit the PR title and body to add or
remove override markers. Chat overrides require a login listed in
`override_approvers`.

Before commenting on a non-blocking review, the bot tries to dismiss its
own latest outstanding change request. If the host refuses dismissal, `shadow` and
`on` can post a labeled **clearing approval** instead. This only clears
the old block. The host can still count it toward branch protection, even
when the bot recommends human review. The automatic reviewer never approves
its own PRs. In `off`, a failed dismissal can leave the old block in place.

## Review limits

The bot cannot

- **Run code.** The review runtime no longer executes bundled
  linters or repo-controlled tool configuration. Deterministic
  linters/tests/builds should run in CI before AutoReview is
  triggered. Findings come from semantic LLM review plus verifier
  checks against the diff and read-only workspace context.
- **Read credential-like files.** Review and chat replace diff contents
  for credential-like paths such as `.env` and private keys with
  `[contents withheld: credential-like path]`. This applies on Forgejo and
  GitHub, including when a file moves into or out of such a path. The posted
  review lists the paths and asks the author to confirm that no secrets are
  committed. The note indicates when the review size limit omits additional
  paths. This note has no effect on approval. Workspace reads, search,
  and indexing also skip credential-like paths. Environment templates
  such as `.env.example` remain reviewable. Secrets in ordinary files or
  pasted into PR discussions can still reach a model.

If you want the bot to run a *test suite* against your PR, the
operator needs to wire CI separately — AutoReview is a code
reviewer, not a test runner.

## See also

- [README.md](../README.md) — project overview and architecture.
- [OPERATIONS.md](./OPERATIONS.md) — for the engineer running the
  bot.
- [THREAT-MODEL.md](./THREAT-MODEL.md) — what attacks the bot
  defends against (relevant if your repo accepts drive-by PRs).
