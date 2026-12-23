"""One switch for every model-driven workflow stage: Opus (default) or Astra.

    WORKFLOW_AGENT=astra   gpt-6-astra via `codex exec` (CODEX_MODEL / CODEX_REASONING_EFFORT)
    WORKFLOW_AGENT=opus    Claude Opus 5.5 via claude_agent_sdk (OPUS_MODEL / OPUS_EFFORT)

Both receive the identical prompt wrapper, images and no-tool policy, and write
per-call logs to the stage's model_calls folder. Set the variable in the job
script or prefix a command; nothing else changes.
"""
import json,os,socket,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
AGENTS={'astra':'codex','opus':'opus'}

def agent_name():
    name=os.environ.get('WORKFLOW_AGENT','opus').strip().lower()
    if name not in AGENTS:raise ValueError(f'WORKFLOW_AGENT must be one of {sorted(AGENTS)}, got {name!r}')
    return name

def build_agent_client(log_dir=None):
    sys.path.insert(0,str(ROOT))
    from llm.client import LLMClient
    client=LLMClient(AGENTS[agent_name()])
    if log_dir is not None:
        client.codex_log_dir=str(log_dir);Path(log_dir).mkdir(parents=True,exist_ok=True)
        (Path(log_dir)/'agent.json').write_text(json.dumps(agent_record(client),indent=2))
    return client

def agent_record(client):
    """Provenance of the model actually used for a stage."""
    if client.planner_backend=='opus':
        return dict(agent='opus',backend='claude_agent_sdk',model=client.opus_model,reasoning_effort=client.opus_effort,host=socket.gethostname())
    return dict(agent='astra',backend='codex exec',model=client.codex_model or 'CLI configured default',reasoning_effort=client.codex_reasoning_effort,host=socket.gethostname())
