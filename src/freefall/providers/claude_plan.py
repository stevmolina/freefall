"""Claude subscription provider: plans through the user's own Claude Code CLI.

`claude-plan:` runs the unmodified `claude` the user installed and signed in
with, in print mode (`claude -p`) with JSON lines on stdin and stdout. The
safeguards mirror the ChatGPT plan provider (providers/chatgpt.py):

- It finds `claude` in the usual install folders, then absolute PATH folders,
  or takes an absolute `claude_bin` / FREEFALL_CLAUDE_BIN. The file and its
  folder must pass `trusted_executable`. It never installs or updates it.
- It never reads, copies or forwards the user's Claude credentials, and gives
  the CLI no API key, token or other endpoint (trimmed environment). The CLI
  signs in by itself and reports which kind of account it uses. That is
  checked before any screenshot is sent: only a first-party Team or Enterprise
  sign-in is used. Anthropic's terms do not let other apps route requests
  through a Free, Pro, Max or Ultra plan, so those are refused, and an API key
  is refused so this option never bills one.
- Claude runs locked down: no tools, no MCP servers, no browser, no skills, no
  user or project settings, nothing saved, permission requests denied, and an
  empty working folder. The CLI's own `init` message must confirm "no tools, no
  MCP servers, no API key" before any text is passed on. If Claude starts a
  tool anyway, the process is stopped and the step fails closed.
- The system prompt, context and screenshots go over stdin: never in the
  process arguments (which other programs can list) and never on disk.
- The reply is plain text, so it goes through the same LineParser, safety gate
  and mode (dry-run, background, drive) as every other provider.

Each `stream()` call is one process with one turn: the brain sends a fresh
system prompt and context every turn, so Claude keeps no history. Stopping a
task stops that process and everything it started.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import os
import signal
import subprocess
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from . import chatgpt
from .base import Delta, Frame, Message, ProviderError, StreamTiming, ToolSpec

SIGN_IN_HINT = "Run `claude auth login` in Terminal and sign in with your Claude Team or Enterprise account."
INSTALL_HINT = (
    "Freefall could not find a trusted Claude Code CLI. Install it yourself (see code.claude.com/docs), "
    "run `claude auth login`, or set claude_bin / FREEFALL_CLAUDE_BIN to its absolute path."
)
PLAN_HINT = (
    "this Claude sign-in is not a Team or Enterprise plan. Anthropic does not let other apps use a Free, Pro, "
    "Max or Ultra plan; add an Anthropic API key in Settings > Models instead."
)

LOCKDOWN_ARGS = (
    "-p",
    "--input-format",
    "stream-json",
    "--output-format",
    "stream-json",
    "--verbose",
    "--include-partial-messages",
    "--tools",
    "",
    "--strict-mcp-config",
    "--no-chrome",
    "--disable-slash-commands",
    "--no-session-persistence",
    "--setting-sources",
    "",
    "--permission-mode",
    "dontAsk",
)
# The plans this option may use, as the CLI names them ("team", "Claude Team").
ALLOWED_PLANS = {"team", "enterprise"}
# What a reply may contain. Anything else means Claude used a tool.
ALLOWED_BLOCKS = {"text", "thinking", "redacted_thinking"}
MAX_LINE_BYTES = 32 * 1024 * 1024
START_TIMEOUT_S = 30.0

_ERRORS = {
    "authentication_failed": f"the Claude Code CLI is not signed in. {SIGN_IN_HINT}",
    "oauth_org_not_allowed": "your organization does not allow this Claude sign-in",
    "account_on_hold": "this Claude account is on hold",
    "billing_error": "Claude reported a billing problem with this account",
    "rate_limit": "your Claude plan reached its usage limit; try again later",
    "overloaded": "Claude is overloaded; try again in a moment",
    "server_error": "Claude could not be reached; check your network and try again",
    "model_not_found": "your Claude plan does not have this model",
}


# ------------------------------------------------------------------ finding the CLI
def find_claude(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to the user's Claude Code CLI, or None. Same rules as `find_codex`."""
    if chatgpt.ownership_issue():
        return None
    env = dict(os.environ) if env is None else env
    explicit = (getattr(config, "claude_bin", "") or env.get("FREEFALL_CLAUDE_BIN") or "").strip()
    if explicit:
        p = os.path.expanduser(explicit)
        return chatgpt.trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in [*chatgpt._candidate_dirs(home or Path.home()), *chatgpt._path_dirs(env)]:
        if folder in seen or not chatgpt._safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = chatgpt.trusted_executable(os.path.join(folder, "claude"))
        if found:
            return found
    return None


def child_env(claude: str, env: dict[str, str] | None = None, home: Path | None = None) -> dict[str, str]:
    """The Codex provider's trimmed environment (no keys, tokens or endpoints,
    trusted PATH folders only), with Claude's settings folder in place of Codex's."""
    source = dict(os.environ) if env is None else env
    out = chatgpt.child_env(claude, source, home)
    out.pop("CODEX_HOME", None)
    if source.get("CLAUDE_CONFIG_DIR"):
        out["CLAUDE_CONFIG_DIR"] = source["CLAUDE_CONFIG_DIR"]
    out["DISABLE_AUTOUPDATER"] = "1"
    out["CLAUDE_CODE_MAX_RETRIES"] = "2"  # offline: say so in seconds, not after the turn deadline
    out["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return out


def launch_argv(claude: str, model: str = "", effort: str = "") -> list[str]:
    """The locked-down command line. It holds no prompt and no user data."""
    if model.startswith("-") or effort.startswith("-"):
        raise ProviderError("the Claude model and effort must be names, not command line options")
    argv = [claude, *LOCKDOWN_ARGS]
    if model:
        argv += ["--model", model]
    if effort:
        argv += ["--effort", effort]
    return argv


def login_status(claude: str) -> str:
    """ "plan" (Team or Enterprise), "other-plan", "api-key", "signed-out" or
    "unknown". Runs `claude auth status` and keeps only this category."""
    try:
        r = subprocess.run(
            [claude, "auth", "status"],
            capture_output=True,
            text=True,
            timeout=15,
            stdin=subprocess.DEVNULL,
            env=child_env(claude),
            cwd=str(Path.home()),
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return classify_status(r.returncode, r.stdout or "")


def classify_status(code: int, text: str) -> str:
    """Kept in step with `ClaudePlan.classify` in the app."""
    if code != 0:
        return "signed-out"
    try:
        data = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return "unknown"
    if not isinstance(data, dict) or not isinstance(data.get("loggedIn"), bool):
        return "unknown"
    if not data["loggedIn"]:
        return "signed-out"
    method, provider = data.get("authMethod"), data.get("apiProvider")
    if not isinstance(method, str) or not isinstance(provider, str):
        return "unknown"
    if method != "claude.ai" or provider != "firstParty":
        return "api-key"
    plan = plan_name(data.get("subscriptionType"))
    if not plan:
        return "unknown"
    return "plan" if plan in ALLOWED_PLANS else "other-plan"


# ------------------------------------------------------------------ checks (fail closed)
def plan_name(raw: Any) -> str:
    """ "Claude Team" or "team" -> "team"; "" when it is not text."""
    return raw.lower().removeprefix("claude").strip() if isinstance(raw, str) else ""


def account_issue(answer: Any) -> str | None:
    """Why this sign-in cannot be used, or None. Reads only the account kind;
    the email address and organization beside it are never kept or shown."""
    account = answer.get("account") if isinstance(answer, dict) else None
    if not isinstance(account, dict):
        return "the Claude Code CLI did not say which account it uses. Update it (`claude update`) and try again"
    if account.get("apiProvider") != "firstParty":
        return "the Claude Code CLI is set to another provider, not a Claude plan"
    if account.get("apiKeySource") not in (None, "none") or answer.get("auth_conflict"):
        return "the Claude Code CLI uses an API key, not a Claude plan, so Freefall will not use it"
    plan = plan_name(account.get("subscriptionType"))
    if not plan:
        return f"the Claude Code CLI is not signed in with a Claude plan. {SIGN_IN_HINT}"
    return None if plan in ALLOWED_PLANS else PLAN_HINT


def lockdown_issue(init: dict) -> str | None:
    """Why the running CLI is not locked down, or None. `init` is its own report."""
    if init.get("tools") != []:
        return "Claude tools are still on"
    if init.get("mcp_servers") != []:
        return "Claude MCP servers are still on"
    if init.get("apiKeySource") != "none":
        return "Claude is using an API key"
    return None


def _check_blocks(blocks: Any) -> None:
    for block in blocks if isinstance(blocks, list) else [blocks]:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind not in ALLOWED_BLOCKS:
            raise ProviderError(f"Claude started a {kind} step, which Freefall does not allow; the step was stopped")


# ---------------------------------------------------------------------- process
_LIVE_GROUPS: set[int] = set()


def _signal_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except (OSError, AttributeError):
        pass


@atexit.register
def _kill_leftovers() -> None:
    for pid in list(_LIVE_GROUPS):
        _signal_group(pid, signal.SIGTERM)


class ClaudeProcess:
    """One `claude -p` process, in its own process group, for one turn."""

    def __init__(self, argv: list[str], cwd: str | None, env: dict[str, str]):
        self.argv, self.cwd, self.env = argv, cwd, env
        self.proc: asyncio.subprocess.Process | None = None

    async def start(self) -> None:
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                cwd=self.cwd,
                env=self.env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                # Not shown: it could hold account details, and the JSON stream
                # already carries the error category.
                stderr=asyncio.subprocess.DEVNULL,
                limit=MAX_LINE_BYTES,
                start_new_session=True,
            )
        except OSError as exc:
            raise ProviderError(f"could not start the Claude Code CLI ({exc.strerror or exc})") from exc
        _LIVE_GROUPS.add(self.proc.pid)

    async def send(self, msg: dict) -> None:
        assert self.proc and self.proc.stdin
        try:
            self.proc.stdin.write((json.dumps(msg, separators=(",", ":")) + "\n").encode())
            await self.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise ProviderError("the Claude Code CLI closed its input") from exc

    async def recv(self) -> dict:
        assert self.proc and self.proc.stdout
        while True:
            try:
                line = await self.proc.stdout.readline()
            except ValueError as exc:  # a lost line could be the one that matters
                raise ProviderError("the Claude Code CLI sent an oversized message") from exc
            if not line:
                raise ProviderError("the Claude Code CLI stopped before it finished")
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                return msg

    def stop(self) -> None:
        """Stop the process and its children now. Returns at once, so a
        cancelled task is never held up; a process that ignores the request
        is killed a second later."""
        p, self.proc = self.proc, None
        if p is None:
            return
        _signal_group(p.pid, signal.SIGTERM)

        async def reap() -> None:
            try:
                async with asyncio.timeout(1):
                    await p.wait()
            except TimeoutError:
                pass
            finally:
                # Also any child that outlived the CLI.
                _signal_group(p.pid, signal.SIGKILL)
                _LIVE_GROUPS.discard(p.pid)
            await p.wait()

        try:
            task = asyncio.get_running_loop().create_task(reap())
        except RuntimeError:  # the event loop is already gone
            _signal_group(p.pid, signal.SIGKILL)
            _LIVE_GROUPS.discard(p.pid)
            return
        _REAPERS.add(task)
        task.add_done_callback(_REAPERS.discard)


_REAPERS: set[asyncio.Task] = set()  # keeps the tasks alive until they finish


async def close_all() -> None:
    """Wait until every stopped process is gone (tests, shutdown)."""
    await asyncio.gather(*list(_REAPERS), return_exceptions=True)


# ------------------------------------------------------------------------ provider
def build_input(messages: Sequence[Message], images: Sequence[Frame]) -> tuple[str, dict]:
    """(system prompt, user message). Images go inline, before the text."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    content: list[dict] = [
        {"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}} for f in images
    ]
    content.append({"type": "text", "text": text or "Look at the screen and choose the next commands."})
    return system, {
        "type": "user",
        "message": {"role": "user", "content": content},
        "parent_tool_use_id": None,
        "session_id": "",
    }


class ClaudePlanProvider:
    """Plans with the user's Claude Team or Enterprise plan through their own Claude Code CLI."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "",
        *,
        claude_bin: str | None = None,
        workdir: str | None = None,
        effort: str = "low",
        turn_timeout_s: float = 90.0,
    ):
        self.model = "" if model in ("", "default") else model
        self.name = f"claude-plan:{self.model or 'default'}"
        self.claude_bin = claude_bin
        self.workdir = workdir
        self.effort = effort
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    def _process(self) -> ClaudeProcess:
        if not self.claude_bin:
            if chatgpt.ownership_issue():
                raise ProviderError(
                    "Freefall cannot verify Claude Code CLI file ownership on this platform. Choose another provider."
                )
            raise ProviderError(INSTALL_HINT)
        if self.workdir:
            folder = Path(self.workdir)
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            if any(folder.iterdir()):
                raise ProviderError(f"{folder} must be empty; move its files away so Claude cannot pick them up")
        argv = launch_argv(self.claude_bin, self.model, self.effort)
        return ClaudeProcess(argv, self.workdir, child_env(self.claude_bin))

    async def _open(self, proc: ClaudeProcess, system: str) -> None:
        """Start the CLI, hand it the system prompt and check the account.
        Nothing about the screen has been sent when this returns or raises."""
        try:
            async with asyncio.timeout(START_TIMEOUT_S):
                await proc.start()
                request = {"subtype": "initialize", "systemPrompt": system}
                await proc.send({"type": "control_request", "request_id": "freefall-init", "request": request})
                while True:
                    msg = await proc.recv()
                    if msg.get("type") == "control_response":
                        break
        except TimeoutError as exc:
            raise ProviderError(f"the Claude Code CLI did not start in {START_TIMEOUT_S:.0f} s") from exc
        response = msg.get("response")
        if not isinstance(response, dict) or response.get("subtype") != "success":
            raise ProviderError("the Claude Code CLI refused to start. Update it (`claude update`) and try again")
        issue = account_issue(response.get("response"))
        if issue:
            raise ProviderError(issue)

    async def warm(self) -> None:
        """Start the CLI once and check the sign-in while the user is still
        speaking: no turn runs and nothing about the screen is sent. The real
        request then finds the program already loaded."""
        proc = self._process()
        try:
            await self._open(proc, "")
        finally:
            proc.stop()

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        system, user = build_input(messages, images)
        proc = self._process()
        locked = False
        # The CLI retries a failed request by itself, and the reply then starts
        # over. Deltas carry their place, so the brain runs each line once.
        attempt, offset, started = 0, 0, False
        error = ""
        try:
            await self._open(proc, system)
            # A deadline per read, never around the yields below (see chatgpt.py).
            deadline = asyncio.get_running_loop().time() + self.turn_timeout_s
            async with asyncio.timeout_at(deadline):
                await proc.send(user)
            while True:
                async with asyncio.timeout_at(deadline):
                    msg = await proc.recv()
                kind = msg.get("type")
                if kind == "system" and msg.get("subtype") == "init":
                    issue = lockdown_issue(msg)
                    if issue:
                        raise ProviderError(f"{issue}, so Freefall will not use this Claude Code CLI")
                    locked = True
                elif kind in ("control_request", "tool_progress"):
                    # A permission, hook or MCP request: nothing may run.
                    raise ProviderError(
                        "Claude asked to use a tool, which Freefall does not allow; the step was stopped"
                    )
                elif kind == "assistant":
                    # Text was already streamed; here only the block kinds and
                    # the error category matter (an API error arrives as text).
                    error = str(msg.get("error") or error)
                    _check_blocks((msg.get("message") or {}).get("content") or [])
                elif kind == "result":
                    raise ProviderError(self._failure(msg, error))
                elif kind == "stream_event":
                    if not locked:
                        raise ProviderError("Claude answered before it confirmed that its tools are off")
                    event = msg.get("event") or {}
                    what = event.get("type")
                    if what == "message_start":
                        self.timing.mark_headers()
                        if started:
                            attempt, offset = attempt + 1, 0
                        started = True
                        usage = (event.get("message") or {}).get("usage") or {}
                        counts = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
                        self.timing.input_tokens = sum(usage.get(c) or 0 for c in counts)
                    elif what == "content_block_start":
                        _check_blocks(event.get("content_block"))
                    elif what == "content_block_delta":
                        delta = event.get("delta") or {}
                        text = delta.get("text") if delta.get("type") == "text_delta" else None
                        if isinstance(text, str) and text:
                            self.timing.mark_token()
                            yield Delta(text, offset, attempt)
                            offset += len(text)
                    elif what == "message_delta":
                        self.timing.output_tokens = (event.get("usage") or {}).get("output_tokens")
                        if (event.get("delta") or {}).get("stop_reason") == "refusal":
                            raise ProviderError("Claude declined this request")
                    elif what == "message_stop":
                        return  # one message is the whole turn; nothing after it is wanted
        except TimeoutError as exc:
            raise ProviderError(f"the Claude turn took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            # Also when stopped (Esc twice, a new utterance, an error).
            proc.stop()
            self.timing.mark_done()

    @staticmethod
    def _failure(result: dict, error: str) -> str:
        """Why a turn ended without a reply. Only a known category is shown,
        not the CLI's own text, which can name the account."""
        if error in _ERRORS:
            return _ERRORS[error]
        status = result.get("api_error_status")
        if status == 429:
            return _ERRORS["rate_limit"]
        if status == 401:
            return _ERRORS["authentication_failed"]
        detail = f"HTTP {status}" if isinstance(status, int) else (error or str(result.get("subtype") or "unknown"))
        return f"the Claude turn failed ({detail[:60]})"


def create(model: str, config: Any) -> ClaudePlanProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return ClaudePlanProvider(
        model,
        claude_bin=find_claude(config),
        workdir=str(data_dir / "claude-workdir"),
        effort=getattr(config, "claude_effort", "low"),
    )
