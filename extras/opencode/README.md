# OpenCode on psl (personal setup)

Not part of the project's measurements: the setup I use to run [OpenCode](https://opencode.ai) (1.19.x) as a coding
agent on the local model. It needs the built engine and the model files of the main README, and OpenCode itself
(`npm install -g opencode-ai`).

```powershell
extras\opencode\psl-code.cmd              # OpenCode in the current folder (starts the psl server if needed)
extras\opencode\psl-code.cmd C:\some\repo
extras\opencode\psl-code.cmd stop         # stop the server
extras\opencode\psl-code.cmd -V2          # OpenCode 2 instead of 1.x (see below)
```

- `opencode.json`: the psl server as an OpenAI-compatible provider. The main model thinks and keeps its reasoning in
  the history (`keep_reasoning`, see below); a second entry without thinking writes the session titles.
- `prompts/build.md`: the system prompt of the `build` agent, a trimmed version of OpenCode's default (MIT, see
  `THIRD_PARTY_NOTICES.md`) as a file to edit. OpenCode appends the environment block (folder, date) and the skills.
- `OPENCODE_DISABLE_CLAUDE_CODE=1` (set by the script): OpenCode otherwise adds `~/.claude/CLAUDE.md` and the skills
  in `~/.claude/skills` to the prompt (~4k tokens here).

Server options it relies on:

- `chat_template_kwargs.keep_reasoning`: earlier turns keep their reasoning, written as generated, so each request
  extends the cached conversation (only the new tokens are prefilled). Gemma's template drops it at each new user
  message, which made the server prefill the last turn again, or the whole conversation once the reuse point fell
  outside the sliding-window cache.
- `--prefix-cache DIR`: the KV state at the end of a long first turn (system prompt + tool declarations, ~6.9k tokens)
  is saved once (231 MB) and reloaded by new sessions in ~0.2 s instead of ~60 s of prefill. Up to 4 files.
- After a tool response the prompt itself opens the thought channel, so the output starts as reasoning; and a model
  message with tool calls is written text first, then the calls, as generated (the GGUF's template puts the text
  after the tool responses). Before both fixes the reasoning after a tool result came back as answer text, the next
  prompt replayed it after the results and closed the turn: the cache missed (up to ~1 min of prefill) and the model
  could loop on its own words until `max_tokens`.
- `PSL_DUMP_CONTEXT=DIR` (debugging): after each request the server writes the cached context as text to
  `DIR\<n>.txt`, so consecutive prompts can be compared where the reuse stops.

The system prompt plus the tool declarations are ~7k tokens; a step of a session prefills only what the previous
step added (typically 0.3–3 s), then generates at ~13–20 tokens/s at that depth.

## OpenCode 2

OpenCode 2 is a separate npm package with a new config format; `psl-code.cmd -V2` runs it next to 1.x:

```powershell
npm install --prefix C:\Develop\ext\opencode2 @opencode/cli     # or set PSL_OPENCODE2 to its opencode.exe
```

- `opencode.v2.json`: the same provider and models in the 2.x format (`providers`, `settings.baseURL`, `body`), the
  `build` agent's `system` from `prompts/build.v2.md` (`build.md` with 2.x's tool names: `shell` for Bash,
  `subagent` for Task), titles by the model without thinking. 2.x also reads the 1.x file
  (it converts it on load), but the native file is the one to edit.
- The script starts it with `--standalone`: a private server that exits with the TUI. Otherwise 2.x keeps a
  background service running (~230 MB, with the config it was started with); `opencode service set disabled true`
  turns that off for good.
- Its system prompt plus tool declarations are ~5.4k tokens (1.x: ~6.3k), so a cold first session prefills less.
- 2.x sends `reasoning_effort: "low"` together with the model's `chat_template_kwargs`; the server lets an explicit
  `enable_thinking` win, otherwise the title request thought for ~650 tokens (~30 s) before every first answer.
- Compaction: by default 2.x compacts at the context minus max(15%, 16k) tokens, 16.8k of the 32k here, and starts
  writing the summary in the background at fractions of that (~12k). With one local model that background request
  takes the KV cache from the session, so every later step prefilled its whole history again (7–11k tokens). The
  config sets `compaction.buffer` to 7768 tokens (compaction at 25k, leaving room for a long step) and `background` to `false`. The summary uses the
  main model on purpose: the same thinking settings keep the cached prompt, while the model without thinking would
  prefill the whole conversation again (`<|think|>` opens the system turn and the old reasoning is dropped). If a
  step still overflows, the server's error says "exceeds the available context size", which 2.x reads as an
  overflow: it compacts and retries.
- Sessions live in the same database as 1.x (2.x adds its own tables), so both versions keep working.
- A message typed while the model is still answering is queued; 2.x then sent one request without the last answer's
  reasoning, ran it to the end and redid it with the full history (~2.5 min lost in one session). Wait for the answer.
