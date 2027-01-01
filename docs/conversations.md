# Conversation storage

ChatCV uses a private in-memory SQLite connection by default. It creates no
conversation file. Each process restart drops logins, visitor ownership and
transcripts. Both modes support one instance with one worker on one host.
The application serializes short database operations and keeps generation
reservations in that worker. Never share a database between replicas or
place it on a network filesystem.

## Opt in

For local Pixi runs, set `CONVERSATION_DB=data/history/chat.sqlite3` in
`.env` and restart the process. Use a private, writable directory outside
public assets, ingestion, evaluation and logging paths. Leave the setting
empty for volatile storage. For Docker, use the dedicated override on every
deployment that needs history.

```sh
docker compose -f docker-compose.yml -f docker-compose.history.yml up --build -d
```

This mounts the named volume `history` at `/app/data/history`. The app user
needs write access to that directory, including journal files. Use local disk.
The base Compose file alone always starts in memory. No previous in-memory
history, analytics or vector data is imported.

Startup creates schema version 3. An upgrade from version 1 commits the
version 2 selection column first, then adds the version 3 review tables in
a second transaction. Version 2 needs only the latter transaction. The
`user_version` pragma records the schema version. Unknown versions fail
startup. Stop the old process and back up the file before upgrading. Keep
the previous image and its matching backup together. To roll back, stop
the new process and restore that pair, or remove the override and recreate
the app in memory. Disabling storage leaves the old file intact. Expiry
cleanup resumes when the database is opened again.

## Ownership and data

On first use, the original `/chat` endpoints bind to the visitor's oldest
active chat. Clearing it selects a new empty chat. If it expires or is
deleted while another chat survives, the next submission returns 409 and
requires a retry with empty context. The other chats retain their IDs and
creation order. Version 1 stored no selection, so the first access after
upgrade establishes it.

Successful login issues a fresh authentication cookie with a fixed server
deadline (24 hours by default). A separate HTTP-only browser-session cookie
owns chats. Both cookies must survive to restore an invited visitor's chats.
Closing the browser can lose the visitor cookie. A shared invite never
grants access to another visit. Logout or a successful new login revokes
the previous login and removes its chats. Anonymous logout also deletes
the current visit. Deleting a conversation cascades to its turns and retry
records. A cleared or deleted chat rejects late model output.

The file contains readable visitor text, the model query including project
context, completed answers and summaries, their public sources, turn type,
project and request identifiers and client message IDs. Each committed pair
has one UTC Unix completion time and a sequence number. The sequence and role
give each message a stable ID. A transaction writes both messages, the retry
receipt and the context update together. Failed attempts can be retried.
A repeated successful client ID returns 409 even after the turn leaves the
context window. Inference may run again after a crash before commit.
Overlapping generations in one chat return 409. Different chats can run
in parallel.

The server stores SHA-256 digests of random session and visitor tokens and
matches invite digests against currently active configuration. Protect the
file and backups as sensitive data. Use high-entropy invite codes, restrict
filesystem access, encrypt the disk and explain retention before enabling
storage. Monitoring, provider records and backups have separate lifecycles.
SQLite deletion is logical. It does not erase every recoverable disk block.

## Retention and recovery

By default the latest 20 completed turns per chat survive. The server checks
30 minutes of inactivity and a hard limit of 24 hours from creation
(`CONVERSATION_RETENTION_HOURS`, positive integer). The first deadline wins.
Retry digests last until chat removal or reset. Startup, new admissions and
a sweep every minute reclaim expired state while the service runs. A stopped
service cannot perform cleanup. A failed sweep is logged and retried.
The capacity limit counts chats. Monitor free space separately, as SQLite
can reuse pages without shrinking the file.

Stop the app before copying or replacing the database. With the volume
mounted privately or from the local database directory, use the SQLite CLI
and an access-controlled backup directory. Use a new destination each time.

```sh
sqlite3 chat.sqlite3 ".backup '/private/backup/chat.sqlite3'"
sqlite3 -readonly /private/backup/chat.sqlite3 'PRAGMA integrity_check; PRAGMA foreign_key_check; PRAGMA user_version;'
```

Expect `ok`, no foreign key violations and version `3`. Restore into a fresh
empty directory with the original permissions and the same database name.
Keep old journal files away from the restored file. Start one worker and
verify the health endpoint and a synthetic chat. Restoring an older backup
can revive deleted messages and unexpired revoked sessions. Invalidate those
sessions before opening traffic, for example by deleting all sessions with
foreign keys enabled while offline, which also removes invited chats.
Apply the same deletion and retention policy to all backup copies.

## Working with multiple chats in V2

Open **Chat history** in the chat header. On a phone the same list opens
over the page. Press Escape or use the close button to return. **New chat**
allocates a separate slot immediately. Even an empty chat counts toward
capacity. A failed first question leaves an empty chat available for retry.

Each tab remembers its selected ID in session storage. The server verifies
ownership before returning previews or messages. A tab without a selection
starts with the oldest available chat. Reload restores completed messages
and their sources. Unsent drafts and selected projects stay in tab memory
per chat and disappear on reload. Switching during generation leaves the
request running in its original chat. A second submission to that chat may
return busy. Other chats can still receive questions.

The history list shows the first retained question (up to 72 characters)
or an empty-chat label. Titles can change as older turns leave the window.
The panel reports the storage mode, turn limit and both chat deadlines.
Reading history does not extend a deadline. Use the trash button beside the
intended chat, check its title and confirm **Delete chat**. A pending
generation may continue on the provider but cannot commit to a deleted chat.
The original interface and V2 share ownership. Deleting a chat affects
every tab viewing it. Change signals contain no drafts or transcript text.

Deploy the matching API and frontend together. Upgrading to version 3 adds
review eligibility and references to retained turns. All pre-upgrade chats
start without review eligibility. Earlier binaries reject the new schema.
Use the matching pre-upgrade backup to roll back.

## Local operator review

Set `REVIEW_MODE` in the environment or `.env` and restart the single worker.
Use the same configuration, invite list, clock, candidate and database for
the application and the command. Keep a separate database per deployment.
The report requires persistent storage. The default in-memory service has
no file to inspect and the command exits unsuccessfully. Sharing still
follows the same rules in memory and disappears on restart.

| Mode | What the operator report can show | Visitor control in V2 |
| --- | --- | --- |
| `stats` (default) | Counts of retained completed turns and distinct chats with matching turns | No text controls |
| `questions` | Counts and individually approved questions | Choose **Share question** under a completed question. **Withdraw question** removes it. Answers and summaries stay out. |
| `full` | Counts and authorized retained V2 questions, answers and summaries in sequence | Choose **New chat**, read the notice and choose **Share this chat** before sending anything. Leaving it off allows ordinary use. **Withdraw chat** stops access to the whole chat, including future turns. |

Only newly created V2 chats are eligible for the configured scope. Switching
modes on startup retires previous grants and eligibility, even if switched
back. A nonempty private chat cannot be opted into full review. Completing
a legacy submission in a full-mode chat cancels full eligibility. A chat
grant includes later completed messages from other tabs in the same visit.
Keep visitor cookies private. Avoid putting secrets in shared text. Visitors
can withdraw while they still own the chat or delete it via Chat history.
The controls govern this local report only. They do not authorize tracing,
evaluation, training or job matching. Review runs independently of MLflow.
When monitoring is disabled and `logging.analytics_enabled` is true, existing
chat analytics can still log up to 200 query characters and 500 response
characters independently of review permissions. Withdrawal and chat deletion
do not erase these separate logs.

The owning visitor can send `PUT /api/v1/conversations/{id}/review` with
`enabled` and the completed question's `client_message_id` for a single
question, or omit the ID for the entire chat. Success returns 204. An
unavailable scope or ineligible grant returns 409. V2 question and summary
requests accept an optional boolean `expected_full` (default `false`). Send
the full-chat sharing state shown to the visitor. On a mismatch the server
returns 409 with `X-Conversation-Status: review_changed`. Reload the chat
and let the visitor confirm the current state before sending again.

Run locally from the project directory as the service operator. Omit either
filter for all UTC completion days or all projects. The project is the exact
ID stored on that turn. A filtered conversation contains only matched turns.

```sh
pixi run --locked python -m app.review
pixi run --locked python -m app.review --date 2026-12-01 --project sky
docker compose -f docker-compose.yml -f docker-compose.history.yml exec -T chatcv python -m app.review
```

The JSON snapshot contains `chats`, `turns` and `items`. Chat numbers group
answers within this run only. Treat output as untrusted visitor data. Use a
private terminal and keep output out of logs, redirects and shared consoles.
No report server or second transcript store is required. Only grant metadata
references existing chat and turn rows. The command opens SQLite read-only,
checks the schema, mode, chat deadlines, session validity and active invites,
and skips expired data even before cleanup. It cannot inspect a missing or
in-memory database. Deletion, logout and window eviction cascade to grants.
Withdrawal affects subsequent snapshots. It cannot recall prior output.
Protect host and backup access because anyone with file access can read
raw history outside this interface. Before restoring a backup discard stale
grants and eligibility by starting in stats mode before enabling traffic.

Before accepting real visitors, validate the notice, retention, withdrawal
process, host permissions and backup policy on a disposable deployment.
Try two synthetic visitors in each mode, share from one, inspect the filtered
report, withdraw, delete and let a session expire. Verify the other visitor
cannot manage the first chat and check the report again after a mode change.
