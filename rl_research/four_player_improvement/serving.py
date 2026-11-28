"""Bridge live simulator decisions to the same Qwen decoder during collection and play."""

import hashlib
import json
import time
from pathlib import Path

from rl_research.four_player import game, llm_panel
from rl_research.procedural.protocol import atomic, read

from . import roots

PARENT_RUN = "qwen3-trade257-e1-20261127"
PARENT_SHA = "6beeeda578072f4229326b8aa3b70659695629477c38f32f19036e36504a9378"


def public_input(match, menu):
    _, tools = llm_panel.decision_tools(match, menu)
    wire = [
        {"type": "function", "function": {k: tool[k] for k in ("name", "description", "parameters")}}
        for tool in tools
    ]
    return [{"role": "user", "content": match.prompt(menu)}], wire


class ModelClient:
    def __init__(self, directory, adapter_digest, timeout=1200):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.digest = adapter_digest
        self.timeout = timeout

    def request(self, body):
        body = dict(body, arm="tuned", adapter_digest=self.digest)
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        entry = self.directory / f"{key}.request"
        if not entry.exists():
            atomic(entry, body)
        reply = entry.with_suffix(".reply")
        deadline = time.monotonic() + self.timeout
        while not reply.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Model request {key} timed out")
            time.sleep(0.1)
        return key, read(reply)

    def decision(self, match, menu, seed):
        """Apply the archived tool loop and serialize the final move before restoring the menu."""
        final_messages = None

        def backend(messages, count, final, identity, out, settings, tools, *, direct_move=False, response_schema=None):
            nonlocal final_messages
            body = dict(messages=messages, tools=tools, count=count, last_round=final,
                        reasoning_budget=512, seed=game.seed(seed, *identity) % (2 ** 31))
            if response_schema is not None:
                body["response_schema"] = response_schema
            key, reply = self.request(body)
            kind, value = llm_panel.read_answer(reply["text"], count, direct_move)
            if kind == "calls":
                value = [(None, call) for call in value]
            final_messages = list(messages)
            return kind, value, dict(request=key, inference_seconds=reply["inference_seconds"],
                                     usage={k: reply[k] for k in ("input_tokens", "output_tokens")})

        old_options, old_gains = match.options, match.gains
        try:
            local = match.menu()
            if list(local) != list(menu):
                raise ValueError("Model needs an unmodified current menu")
            decision = llm_panel.decide("qwen", match, local, None, {}, qwen_backend=backend)
            action = roots.action_for(match, local, decision["action_id"])
        finally:
            match.options, match.gains = old_options, old_gains
        return action, decision, final_messages

    def proposal(self, match, menu, seed):
        action, _, messages = self.decision(match, menu, seed)
        return {"move": action, "messages": messages}

    def for_game(self, match, menu):
        seed = game.seed("four-player-improvement-live", match.episode, match.seat, len(match.history))
        action, decision, _ = self.decision(match, menu, seed)
        return action, decision

    def gate(self, match, menu, default, proposal):
        messages, tools = public_input(match, menu)
        _, output = self.request(dict(operation="gate", messages=messages, tools=tools,
                                      default=roots.wire_action(match, menu, default),
                                      proposal=roots.wire_action(match, menu, proposal)))
        return float(output["take_probability"])
