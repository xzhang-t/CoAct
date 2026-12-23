#!/usr/bin/env python3
"""Select representative frames from video evidence, without draft frame inputs.

Run on a compute node. Coarse whole-clip review precedes a local frame review.
Reports describe visible contacts, not validated 3D contact constraints.
"""
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2)+'\n')


def invoke(folder,stage,prompt,images):
    sys.path.insert(0,str(ROOT))
    from hsi.agent_backend import build_agent_client
    from llm.image_utils import load_image,image_to_b64
    dest=folder/stage;dest.mkdir(exist_ok=True);(dest/'request.txt').write_text(prompt)
    client=build_agent_client(dest/'model_calls')
    raw=client.planner_generate(system='Analyze the attached current video images directly. Return English JSON only. No tools.',prompt=prompt,images_b64=[image_to_b64(load_image(i)) for i in images],max_new_tokens=int(os.environ.get('INVOKE_MAX_TOKENS','32000')))   # 13000 cut off 4/13 scene completions (high-effort thinking counts)
    (dest/'response.txt').write_text(raw);text=raw.strip()
    if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
    data=json.loads(text);dump(dest/'report.json',data);return data





