"""Get one Catan action from a fresh, tool-free headless Codex session."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

MODEL = "gpt-6.2-astra"
PLAYERS = {MODEL: "astra", "gpt-6.2-sol": "sol", "gpt-6-luna": "luna"}
EFFORT = "max"
EFFORTS = ("low", "medium", "high", "max")


def cli_flags(effort=EFFORT, model=MODEL):
    if effort not in EFFORTS:
        raise ValueError(f"Unsupported reasoning effort: {effort}")
    if model not in PLAYERS:
        raise ValueError(f"Unsupported game model: {model}")
    return [
        "--no-daemon", "-a", "never", "exec", "--ignore-user-config", "--ephemeral",
        "--skip-git-repo-check", "-s", "read-only", "-m", model, "-c", f'model_reasoning_effort="{effort}"',
        "-c", 'web_search="disabled"', "--disable", "apps", "--disable", "plugins",
        "--disable", "memories", "--disable", "shell_tool", "--disable", "unified_exec",
        "--disable", "multi_agent_v2", "--color", "never",
    ]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def game_prompt(rules, game, legal):
    return ("Play this two-player Catan decision yourself using only the supplied position and legal menu. "
            "Do not call tools. Select the move you think gives you the best chance of winning.\n\n"
            + rules + "\n\n" + game.board.prompt + "\n" + game.observation(legal))


class TransportError(RuntimeError):
    pass


def cli_error(event):
    kind = event.get("type")
    if kind in ("turn.failed", "error"):
        return str(event.get("error", event.get("message", kind)))
    item = event.get("item", {})
    if kind in ("item.started", "item.updated", "item.completed") and item.get("type") == "error":
        return str(item.get("message", item.get("error", "Codex error item")))
    return None


def parse_response(stdout, count):
    events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    answers, errors, reconnects, thread_ids, usage = [], [], [], [], []
    for event in events:
        kind = event["type"]
        message = cli_error(event)
        if message is not None:
            if kind != "turn.failed" and message.startswith("Reconnecting..."):
                reconnects.append(message)
            else:
                errors.append(message)
        elif kind == "thread.started":
            thread_ids.append(event["thread_id"])
        elif kind == "turn.completed":
            usage.append(event["usage"])
        elif kind in ("item.started", "item.updated", "item.completed"):
            item = event["item"]
            if item["type"] not in ("agent_message", "reasoning"):
                raise ValueError(f"Unexpected Codex tool or item: {item['type']}")
            if kind == "item.completed" and item["type"] == "agent_message":
                answers.append(item["text"])
        elif "rerout" in kind or "fallback" in kind:
            raise ValueError(f"Unexpected model routing: {kind}")
    if errors:
        raise TransportError("; ".join(dict.fromkeys(errors))[-1200:])
    if len(thread_ids) != 1 or len(usage) != 1 or len(answers) != 1:
        if reconnects:
            raise TransportError(reconnects[-1])
        raise ValueError(f"Incomplete headless reply: threads={len(thread_ids)}, turns={len(usage)}, answers={len(answers)}")
    reply = json.loads(answers[0])
    if set(reply) != {"actionId"} or type(reply["actionId"]) is not int or not 0 <= reply["actionId"] < count:
        raise ValueError(f"Invalid legal menu response {reply}")
    result = dict(actionId=reply["actionId"], output=answers[0], thread_id=thread_ids[0], usage=usage[0])
    if reconnects:
        result["transport_reconnects"] = list(dict.fromkeys(reconnects))
    return result


def choose(prompt, count, effort=EFFORT, model=MODEL):
    schema = {"type": "object", "properties": {"actionId": {"type": "integer", "enum": list(range(count))}},
              "required": ["actionId"], "additionalProperties": False}
    command = ["codex", *cli_flags(effort, model), "--json", "--output-schema", "choice.json", "-"]
    failures = []
    for attempt in range(4):
        with tempfile.TemporaryDirectory(prefix=f"catan-{PLAYERS[model]}-") as workdir:
            (Path(workdir) / "choice.json").write_text(json.dumps(schema))
            start = time.monotonic()
            try:
                proc = subprocess.run(command, input=prompt, text=True, cwd=workdir, capture_output=True,
                                      timeout=900, check=False)
                if proc.returncode:
                    errors = []
                    for line in proc.stdout.splitlines():
                        message = cli_error(json.loads(line))
                        if message is not None:
                            errors.append(message)
                    raise TransportError(" ".join(errors)[-1000:] or proc.stderr[-700:] or f"Codex exit {proc.returncode}")
                result = parse_response(proc.stdout, count)
                return dict(**result, prompt_sha256=digest(prompt), elapsed_seconds=round(time.monotonic()-start, 3),
                            transport_retries=failures)
            except (TransportError, subprocess.TimeoutExpired) as exc:
                message = str(exc)
                failures.append(message[:800])
                hard = ("usage limit", "quota exceeded", "not supported", "not available", "invalid model", "unauthorized")
                if attempt == 3 or any(word in message.lower() for word in hard):
                    raise TransportError(message) from exc
        time.sleep(2 ** (attempt + 1))
