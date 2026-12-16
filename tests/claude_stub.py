"""Stand-in for `claude -p` with JSON lines on stdio. No model, no network.

Settings: CLAUDE_STUB_LOG (JSONL of argv, environment names and input) and
CLAUDE_STUB_MODE (what goes wrong)."""

import json
import os
import subprocess
import sys
import time

MODE = os.environ.get("CLAUDE_STUB_MODE", "lines")
EMAIL = "private.person@example.com"


def log(**entry):
    with open(os.environ["CLAUDE_STUB_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def out(kind, **data):
    print(json.dumps({"type": kind, **data}), flush=True)


def event(kind, **data):
    out("stream_event", event={"type": kind, **data}, parent_tool_use_id=None)


def text(value):
    event("content_block_delta", index=0, delta={"type": "text_delta", "text": value})


def start():
    usage = {"input_tokens": 2, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 200}
    event("message_start", message={"usage": usage})
    event("content_block_start", index=0, content_block={"type": "text", "text": ""})


def fail(error, status=None):
    words = f"API Error for {EMAIL}"
    out("assistant", error=error, message={"content": [{"type": "text", "text": words}]})
    out("result", subtype="success", is_error=True, api_error_status=status, result=words)


log(argv=sys.argv[1:], env=dict(os.environ), cwd=os.getcwd(), pid=os.getpid())
if sys.argv[1:] == ["auth", "status"]:
    print(os.environ.get("CLAUDE_STUB_STATUS", "{}"))
    sys.exit(0)

request = json.loads(sys.stdin.readline())
log(**{"in": request})
account = {"email": EMAIL, "subscriptionType": "Claude Team", "apiProvider": "firstParty"}
if MODE == "max-plan":
    account["subscriptionType"] = "Claude Max"
elif MODE == "api-key":
    account = {"apiKeySource": "ANTHROPIC_API_KEY", "apiProvider": "firstParty"}
elif MODE == "bedrock":
    account = {"apiProvider": "bedrock"}
elif MODE == "signed-out":
    account = {"tokenSource": "none", "apiProvider": "firstParty"}
answer = {} if MODE == "no-account" else {"account": account}
out("control_response", response={"subtype": "success", "request_id": request["request_id"], "response": answer})

line = sys.stdin.readline()
if not line:
    sys.exit(0)
log(**{"in": json.loads(line)})
if MODE == "crash":
    sys.exit(3)
init = {"tools": [], "mcp_servers": [], "apiKeySource": "none"}
if MODE == "tools-on":
    init["tools"] = ["Bash"]
elif MODE == "mcp-on":
    init["mcp_servers"] = [{"name": "mail", "status": "connected"}]
elif MODE == "init-key":
    init["apiKeySource"] = "ANTHROPIC_API_KEY"
if MODE != "no-init":
    out("system", subtype="init", **init)
if MODE == "permission":
    out("control_request", request_id="p", request={"subtype": "can_use_tool", "tool_name": "Bash"})
    time.sleep(30)
if MODE in ("rate_limit", "authentication_failed", "server_error", "odd"):
    fail(MODE, {"rate_limit": 429}.get(MODE, 400))
    sys.exit(1)
start()
if MODE == "tool":
    text("press cmd+t\n")
    event("content_block_start", index=1, content_block={"type": "tool_use", "name": "Bash"})
    time.sleep(30)
if MODE == "hang":
    child = subprocess.Popen(["sleep", "60"])
    log(child=child.pid)
    text("press cmd+t\n")
    time.sleep(60)
if MODE == "retry":  # the request failed half way; the CLI starts the reply over
    text("press cmd+t\n")
    start()
text("press cmd+t\n")
text('done "opened a new Safari tab"')
event(
    "message_delta", delta={"stop_reason": "refusal" if MODE == "refusal" else "end_turn"}, usage={"output_tokens": 30}
)
event("message_stop")
time.sleep(60)  # Freefall must not wait for the process to end by itself
