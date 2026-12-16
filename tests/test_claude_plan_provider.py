"""`claude-plan:` provider: the user's own Claude Code CLI in print mode.

Never runs the real Claude CLI or a model: tests/claude_stub.py is started as
the "Claude Code CLI", a real child process speaking JSON lines over stdio.
"""

import asyncio
import json
import os
import stat
import sys
import time
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from PIL import Image
from websockets.asyncio.client import unix_connect
from websockets.asyncio.server import unix_serve

from freefall.brain.stream_guard import StreamGuard
from freefall.cli import _key_vendor, claude_plan_check
from freefall.config import Config
from freefall.providers import chatgpt, claude_plan, get_provider
from freefall.providers.base import Message, ProviderError
from freefall.server import Hub
from freefall.server.session import HEADER, WARM_VENDORS
from freefall.types import Frame

STUB = Path(__file__).with_name("claude_stub.py")
MSGS = [Message("system", "SYSTEM PROMPT"), Message("user", "Task: open a new Safari tab")]
FRAME = Frame(b"\xff\xd8jpeg", 64, 40, 0.0)
EMAIL = "private.person@example.com"
REPLY = 'press cmd+t\ndone "opened a new Safari tab"'

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="no Claude CLI is trusted on Windows yet")


@pytest.fixture(autouse=True)
def _ignore_real_install(monkeypatch):
    real = chatgpt._candidate_dirs
    monkeypatch.setattr(chatgpt, "_candidate_dirs", lambda home: [d for d in real(home) if d.startswith(str(home))])


def make_exe(path: Path, text="#!/bin/sh\n", mode=0o755) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


@pytest.fixture
def claude(tmp_path):
    settings, log = tmp_path / "stub.json", tmp_path / "claude.jsonl"
    exe = make_exe(
        tmp_path / "bin" / "claude",
        f"#!{sys.executable}\nimport json, os, runpy\n"
        f"os.environ.update(json.load(open({str(settings)!r}, encoding='utf-8')))\n"
        f"runpy.run_path({str(STUB)!r}, run_name='__main__')\n",
    )

    def mode(value, **more):
        settings.write_text(
            json.dumps({"CLAUDE_STUB_LOG": str(log), "CLAUDE_STUB_MODE": value, **more}), encoding="utf-8"
        )

    mode("lines")

    def entries():
        return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    return SimpleNamespace(exe=str(exe), entries=entries, home=tmp_path, mode=mode)


def config_for(claude, **kw):
    return Config(provider="claude-plan:", claude_bin=claude.exe, data_dir=str(claude.home / "data"), **kw)


def collect(claude, **attrs):
    p = get_provider("claude-plan:haiku", config_for(claude))
    for k, v in attrs.items():
        setattr(p, k, v)
    got = []

    async def go():
        try:
            async for c in p.stream(MSGS, images=(FRAME,)):
                got.append(c)
        finally:
            await claude_plan.close_all()

    try:
        asyncio.run(go())
    except ProviderError as exc:
        return p, got, str(exc)
    return p, got, None


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def sent(claude):
    return [e["in"] for e in claude.entries() if "in" in e]


# ------------------------------------------------------------------ finding the CLI
def test_only_a_trusted_absolute_claude_is_found(tmp_path, monkeypatch):
    home, nobody = tmp_path / "home", tmp_path / "nobody"
    installed = make_exe(home / ".local/bin/claude")
    shadow = make_exe(tmp_path / "early/claude")
    path = {"PATH": str(shadow.parent)}
    assert claude_plan.find_claude(None, env=path, home=home) == str(installed)
    assert claude_plan.find_claude(None, env=path, home=nobody) == str(shadow)
    monkeypatch.chdir(shadow.parent)
    for p in (".", "", "::bin:.", str(shadow.parent)):
        assert claude_plan.find_claude(None, env={"PATH": p}, home=nobody) is None
    # An explicit path is the only one tried, and must be absolute.
    for explicit in ("claude", "./claude", str(tmp_path / "missing")):
        assert claude_plan.find_claude(SimpleNamespace(claude_bin=explicit), env=path, home=home) is None
    shadow.chmod(0o757)
    assert claude_plan.find_claude(None, env={"FREEFALL_CLAUDE_BIN": str(shadow)}, home=home) is None


def test_a_cloned_repo_config_cannot_choose_the_claude_binary(tmp_path, monkeypatch):
    import freefall.config as config

    monkeypatch.setattr(config, "CONFIG_PATHS", [tmp_path / "none.toml", config.CWD_CONFIG])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "freefall.toml").write_text('claude_bin = "/x/claude"\nclaude_effort = "medium"\n', encoding="utf-8")
    cfg = config.load_config()
    assert cfg.claude_bin == "" and cfg.claude_effort == "medium"


def test_needs_no_key_or_model_and_is_not_the_api_provider():
    assert _key_vendor("claude-plan:") is None and "claude-plan" in WARM_VENDORS
    assert get_provider("claude-plan:", Config()).name == "claude-plan:default"
    assert get_provider("claude:claude-haiku-5-5", Config()).name.startswith("anthropic:")


def test_missing_cli_says_how_to_fix_it():
    p = claude_plan.ClaudePlanProvider()
    with pytest.raises(ProviderError, match="claude auth login"):
        asyncio.run(p.warm())


# ------------------------------------------------------------------ lockdown on the wire
def test_round_trip_is_locked_down_and_private(claude, monkeypatch):
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK",
        "OPENAI_API_KEY",
        "FREEFALL_OWNER_TOKEN",
    ):
        monkeypatch.setenv(name, "secret-value")
    p, got, error = collect(claude)
    assert error is None and "".join(got) == REPLY
    assert (p.timing.input_tokens, p.timing.output_tokens) == (1202, 30)
    run = claude.entries()[0]
    argv = run["argv"]
    assert argv == [*claude_plan.LOCKDOWN_ARGS, "--model", "haiku", "--effort", "low"]
    for flag, value in (("--tools", ""), ("--setting-sources", ""), ("--permission-mode", "dontAsk")):
        assert argv[argv.index(flag) + 1] == value
    for flag in ("--strict-mcp-config", "--no-chrome", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in argv
    assert "secret-value" not in json.dumps(run["env"])
    assert run["env"]["CLAUDE_CODE_MAX_RETRIES"] == "2"
    # The prompts and the picture travel on stdin only.
    assert "SYSTEM PROMPT" not in json.dumps(run) and "Safari" not in json.dumps(run)
    first, user = sent(claude)
    assert first["request"] == {"subtype": "initialize", "systemPrompt": "SYSTEM PROMPT"}
    image, words = user["message"]["content"]
    assert image["source"] == {"type": "base64", "media_type": "image/jpeg", "data": FRAME.b64()}
    assert words["text"] == "Task: open a new Safari tab"
    folder = Path(run["cwd"])
    assert folder.name == "claude-workdir" and not list(folder.iterdir())
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert not alive(run["pid"])


def test_options_cannot_be_smuggled_in_as_a_model():
    with pytest.raises(ProviderError):
        claude_plan.launch_argv("/x/claude", "--dangerously-skip-permissions")


def test_a_working_folder_with_files_is_refused(claude):
    make_exe(claude.home / "data/claude-workdir/CLAUDE.md")
    _, got, error = collect(claude)
    assert got == [] and "must be empty" in error and not claude.entries()


@pytest.mark.parametrize(
    "mode, words",
    [
        ("max-plan", "not a Team or Enterprise plan"),
        ("api-key", "uses an API key"),
        ("bedrock", "another provider"),
        ("signed-out", "claude auth login"),
        ("no-account", "did not say which account"),
    ],
)
def test_an_account_that_may_not_be_used_never_gets_the_screen(claude, mode, words):
    claude.mode(mode)
    _, got, error = collect(claude)
    assert got == [] and words in error and EMAIL not in error
    assert len(sent(claude)) == 1  # only the start request: no task, no screenshot


@pytest.mark.parametrize(
    "mode, words",
    [
        ("tools-on", "tools are still on"),
        ("mcp-on", "MCP servers are still on"),
        ("init-key", "using an API key"),
        ("no-init", "before it confirmed"),
        ("permission", "asked to use a tool"),
        ("refusal", "declined"),
    ],
)
def test_anything_but_a_locked_down_claude_fails_closed(claude, mode, words):
    claude.mode(mode)
    _, got, error = collect(claude)
    assert words in error
    assert mode == "refusal" or got == []
    assert not alive(claude.entries()[0]["pid"])


def test_a_tool_call_stops_the_step(claude):
    claude.mode("tool")
    _, got, error = collect(claude)
    assert "tool_use" in error and "".join(got) == "press cmd+t\n"
    assert not alive(claude.entries()[0]["pid"])


# ------------------------------------------------------------------ errors, retries, stopping
@pytest.mark.parametrize(
    "mode, words",
    [
        ("rate_limit", "usage limit"),
        ("authentication_failed", "claude auth login"),
        ("odd", "HTTP 400"),
        ("server_error", "check your network"),
        ("crash", "stopped before it finished"),
    ],
)
def test_errors_are_plain_words_and_never_run_as_commands(claude, mode, words):
    claude.mode(mode)
    _, got, error = collect(claude)
    assert got == [] and words in error and EMAIL not in error


def test_a_retried_reply_runs_each_line_once(claude):
    claude.mode("retry")
    _, got, error = collect(claude)
    guard = StreamGuard()
    assert error is None and "".join(guard.feed(c) for c in got) == REPLY
    assert guard.restarts == 1 and guard.diverged is None


def wait_gone(*pids):
    end = time.monotonic() + 5
    while time.monotonic() < end and any(alive(p) for p in pids):
        time.sleep(0.02)
    return not any(alive(p) for p in pids)


def test_a_hung_turn_times_out_and_stops_everything(claude):
    claude.mode("hang")
    _, got, error = collect(claude, turn_timeout_s=1.5)
    assert "longer than" in error
    pids = [e.get("pid") or e.get("child") for e in claude.entries() if "pid" in e or "child" in e]
    assert len(pids) == 2 and wait_gone(*pids)


def test_stopping_is_immediate_and_stops_the_whole_process_group(claude):
    claude.mode("hang")
    p = get_provider("claude-plan:", config_for(claude))

    async def go():
        gen = p.stream(MSGS)
        assert await gen.__anext__() == "press cmd+t\n"
        task = asyncio.ensure_future(gen.__anext__())
        await asyncio.sleep(0.05)
        start = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        took = time.monotonic() - start
        await claude_plan.close_all()
        return took

    assert asyncio.run(go()) < 0.5
    pids = [e.get("pid") or e.get("child") for e in claude.entries() if "pid" in e or "child" in e]
    assert len(pids) == 2 and wait_gone(*pids)


def test_warm_up_checks_the_sign_in_and_sends_nothing(claude):
    async def go():
        await get_provider("claude-plan:", config_for(claude)).warm()
        await claude_plan.close_all()

    asyncio.run(go())
    assert [m["request"]["systemPrompt"] for m in sent(claude)] == [""]


# ------------------------------------------------------------------ doctor
def status_json(**kw):
    base = dict(loggedIn=True, authMethod="claude.ai", apiProvider="firstParty", subscriptionType="team", email=EMAIL)
    return json.dumps({**base, **kw})


@pytest.mark.parametrize(
    "code, text, expected",
    [
        (0, status_json(), "plan"),
        (0, "note\n" + status_json(subscriptionType="enterprise"), "plan"),
        (0, status_json(subscriptionType="max"), "other-plan"),
        (0, status_json(authMethod="api_key"), "api-key"),
        (0, status_json(apiProvider="bedrock"), "api-key"),
        (0, status_json(subscriptionType=None), "unknown"),
        (0, status_json(loggedIn=False), "signed-out"),
        (0, status_json(loggedIn="yes"), "unknown"),
        (0, '{"loggedIn": true}', "unknown"),
        (0, "not json", "unknown"),
        (1, status_json(), "signed-out"),
    ],
)
def test_sign_in_is_reduced_to_a_category(code, text, expected):
    assert claude_plan.classify_status(code, text) == expected


def test_doctor_reports_the_category_only(claude):
    claude.mode("lines", CLAUDE_STUB_STATUS=status_json())
    line, fix = claude_plan_check(config_for(claude))
    assert "Team or Enterprise plan; selected" in line and fix is None and EMAIL not in line
    claude.mode("lines", CLAUDE_STUB_STATUS=status_json(subscriptionType="pro"))
    line, fix = claude_plan_check(config_for(claude))
    assert "may not use" in line and "Anthropic API key" in fix
    assert all(e["argv"] == ["auth", "status"] for e in claude.entries())


# ------------------------------------------------- end to end: brain -> dry-run action
async def run_task(claude, on_event):
    hub, events = Hub(config_for(claude, decider="local")), []
    buf = BytesIO()
    Image.new("RGB", (1280, 800), "white").save(buf, "JPEG")

    async def send(ws, kind, **data):
        await ws.send(json.dumps(dict(type=kind, data=data)))

    with TemporaryDirectory(dir="/tmp") as tmp:
        async with (
            unix_serve(hub.websocket, tmp + "/ws"),
            unix_connect(tmp + "/ws", uri="ws://localhost/v1/session") as ws,
        ):
            await send(ws, "session.create", mode="dry-run", modes=["dry-run"], target_app="FixtureApp")
            await ws.send(HEADER.pack(1, 0.5, 1) + buf.getvalue())
            await send(ws, "input.text.append", text="open a new Safari tab")
            async with asyncio.timeout(20):
                while True:
                    ev = json.loads(await ws.recv())
                    events.append(ev)
                    if ev["type"] == "computer.commands":
                        for c in ev["data"]["cmds"]:
                            await send(
                                ws, "computer.command.results", results=[dict(cmd_id=c["cmd_id"], at=1, ok=True)]
                            )
                    await on_event(ws, send, ev)
                    if ev["type"] == "task.updated" and ev["data"].get("state") in ("done", "stopped", "failed"):
                        break
    await claude_plan.close_all()
    return events


def commands(events):
    return [c["line"] for e in events if e["type"] == "computer.commands" for c in e["data"]["cmds"]]


def test_a_task_reaches_dry_run_actions_through_the_safety_gate(claude):
    async def nothing(ws, send, ev):
        pass

    events = asyncio.run(run_task(claude, nothing))
    assert [e for e in events if e["type"] == "task.updated"][-1]["data"]["state"] == "done"
    assert commands(events) == ["press cmd+t", 'done "opened a new Safari tab"']
    assert [e for e in events if e["type"] == "computer.safety.finished"]
