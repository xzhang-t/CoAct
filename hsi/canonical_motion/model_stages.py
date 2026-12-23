"""Current-plan geometry queries and numerical draft compilation; no old examples."""
import hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'hsi'))

def dump(path,data):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2)+'\n')
def close_json(text):
 """valid JSON whose ONLY defect is missing closing brackets at the end gets exactly those closers
 appended (string-aware bracket stack). Anything else is left to the normal strict parse and its retry."""
 stack=[];instr=esc=False
 for ch in text:
  if instr:
   if esc:esc=False
   elif ch=='\\':esc=True
   elif ch=='"':instr=False
  elif ch=='"':instr=True
  elif ch in '[{':stack.append(']' if ch=='[' else '}')
  elif ch in ']}':
   if not stack or stack.pop()!=ch:return None
 if instr or not stack:return None
 return text.rstrip().rstrip(',')+''.join(reversed(stack))

def loads(text):
 try:return json.loads(text,strict=False)
 except ValueError as e:
  fixed=close_json(text)
  if fixed is None:raise
  try:return json.loads(fixed,strict=False)
  except ValueError:raise e

def invoke(folder,prompt,images,validate,resume=False,max_new_tokens=18000,max_attempts=2,_repair_saved=True):
 if resume and folder.exists():
  previous=sorted(folder.glob('response_*.txt'))
  source=folder/'output.json' if (folder/'output.json').exists() else previous[-1] if previous else None
  if source:
   saved=source.read_text();raw=saved.strip();raw=raw.split('\n',1)[1].rsplit('```',1)[0] if raw.startswith('```') else raw
   try:data=loads(raw);validate(data)
   except (ValueError,KeyError,AssertionError,TypeError) as exc:
    if not _repair_saved or os.environ.get('MODEL_RESPONSE_REPAIR','1')=='0':raise
    # Resume the failed reply, not the original visual/authoring task. Keep raw
    # evidence and the same validator; a failed bounded repair is never a pass.
    error=str(exc);key=hashlib.sha256((prompt+'\n'+saved+'\n'+error).encode()).hexdigest()[:16]
    repair=folder/f'schema_repair_{key}'
    fix=('Repair ONLY the structure of this saved same-run response. Return English JSON only. '
         'Fix the named validation error; preserve all existing judgements, frame IDs, measurements and evidence. '
         'A missing evidence field may cite evidence already present in the response or supplied request; do not invent evidence or turn a failed quality verdict into a pass.\n'
         'VALIDATION ERROR:\n'+error+'\nSAVED RESPONSE:\n'+saved+'\nORIGINAL REQUEST:\n'+prompt)
    data=invoke(repair,fix,[],validate,resume=True,max_new_tokens=max_new_tokens,max_attempts=max_attempts,_repair_saved=False)
    if source.name=='output.json':(folder/f'output_before_schema_repair_{key}.json').write_text(saved)
    dump(folder/'output.json',data)
    dump(folder/'resume.json',dict(source=source.name,source_sha256=hashlib.sha256(saved.encode()).hexdigest(),schema_repair=str(repair),validation_error=error,reason='Repair saved response structure with the same validator; no new full review or motion authoring'))
    return data
   if source.name!='output.json':
    dump(folder/'output.json',data);dump(folder/'resume.json',dict(source=source.name,new_model_call=False,reason='Validate recorded same-run response with corrected structural adapter'))
   return data
 from hsi.agent_backend import build_agent_client
 from llm.image_utils import load_image,image_to_b64
 folder.mkdir(parents=True,exist_ok=resume);(folder/'request.txt').write_text(prompt)
 client=build_agent_client(folder/'model_calls');error='';raw=None
 imgs=[image_to_b64(load_image(p)) for p in images]
 SYSTEM='English JSON only. Use supplied current inputs. No tools, files, previous outputs or invented scene geometry.'
 def call(text,with_images=True,tokens=max_new_tokens):
  # a model-call exception (network, CLI exit, rate limit) is retried with backoff instead of failing the stage; the stop switch
  # (.opus_stop) and exhausted waits still raise.
  waits=[int(x) for x in os.environ.get('MODEL_CALL_RETRY_WAITS','20,60,180').split(',') if x];last=None
  for k in range(len(waits)+1):
   try:return client.planner_generate(system=SYSTEM,prompt=text,images_b64=imgs if with_images else [],max_new_tokens=tokens)
   except Exception as e:
    if 'paused by' in str(e) or k==len(waits):raise
    last=e;print(f'MODEL_CALL_RETRY {folder.name} in {waits[k]} s after {type(e).__name__}: {str(e)[-200:]}',flush=True)
    import time;time.sleep(waits[k])
  raise last
 def parse(text):
  text=text.strip();text=text.split('\n',1)[1].rsplit('```',1)[0] if text.startswith('```') else text
  # strict=False: accept raw newlines/tabs inside strings.
  return loads(text)
 for i in range(max_attempts):
  raw=call(prompt+error)
  (folder/f'response_{i+1}.txt').write_text(raw)
  try:
   data=parse(raw);validate(data);dump(folder/'output.json',data);return data
  except (ValueError,KeyError,AssertionError,TypeError) as e:
   error='\nReplace the invalid response completely. Structural validation error: '+str(e);dump(folder/f'failure_{i+1}.json',dict(error=str(e)))
 # after the full retries, ONE text-only repair call: the model sees its last reply and the exact validation error and returns the corrected
 # JSON (same validator). Content it cannot justify must not be invented; the call may only fix the structure / the error.
 if raw is not None and os.environ.get('MODEL_RESPONSE_REPAIR','1')!='0':
  fix=('Your previous reply to the request below failed validation. Return the corrected reply as English JSON only. Fix ONLY what the '
       'validation error names (structure, missing/extra fields, brackets, value ranges); keep every judgement and value otherwise unchanged.\n'
       'VALIDATION ERROR:'+error.split('Structural validation error:',1)[-1]+'\nPREVIOUS REPLY:\n'+raw[-30000:]+'\nORIGINAL REQUEST:\n'+prompt[-30000:])
  try:
   rep=call(fix,with_images=False,tokens=min(max_new_tokens,16000));(folder/'response_repair.txt').write_text(rep)
   data=parse(rep);validate(data);dump(folder/'output.json',data);dump(folder/'response_repair.json',dict(error=error,repaired=True));return data
  except (ValueError,KeyError,AssertionError,TypeError) as e:dump(folder/'response_repair.json',dict(error=error,repair_error=str(e)))
 raise ValueError(error)
