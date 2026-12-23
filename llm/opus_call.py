"""Run one LLMClient.opus_generate call in an env that has claude_agent_sdk.

Envs without the SDK (e.g. gvhmr, used by guided_motion/author.py) pipe a JSON
request here through the agent env's python, the way the codex backend shells
out to its CLI:

    {"prompt", "system", "images_b64", "max_new_tokens", "opus_model",
     "opus_effort", "opus_timeout", "claude_cli_path", "log_dir"} -> answer on stdout
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm.client import LLMClient  # noqa: E402


def main():
    req = json.load(sys.stdin)
    client = LLMClient("opus")
    client.opus_model = req["opus_model"]
    client.opus_effort = req["opus_effort"]
    client.opus_timeout = req["opus_timeout"]
    client.claude_cli_path = req["claude_cli_path"]
    client.codex_log_dir = req["log_dir"]
    answer = client.opus_generate(req["prompt"], req["system"], req["images_b64"],
                                  req["max_new_tokens"])
    sys.stdout.write(json.dumps({"answer": answer}))


if __name__ == "__main__":
    main()
