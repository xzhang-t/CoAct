"""One explicit model choice for the Director and all its child workflow stages."""
import argparse
import os
import time


def agent_name(value):
    value=str(value).strip().lower()
    if value=='opous':value='opus'
    if value not in ('opus','astra'):raise argparse.ArgumentTypeError('Choose opus or astra')
    return value


def configure(args, project):
    saved=project.s.get('workflow_agent')
    if not saved and hasattr(project,'ws') and (project.ws/'transcript.jsonl').exists():
        saved='opus'  # pre-option Director sessions used the Opus SDK exclusively
    explicit=getattr(args,'agent',None)
    chosen=agent_name(explicit or saved or os.environ.get('WORKFLOW_AGENT','opus'))
    if saved and chosen!=saved:
        project.s.setdefault('agent_changes',[]).append(dict(previous=saved,selected=chosen,
            changed_at=time.strftime('%Y-%m-%d %H:%M:%S'),reason='Explicit --agent selection; saved artifacts retain their original provenance'))
    os.environ['WORKFLOW_AGENT']=chosen
    if chosen=='astra':os.environ.setdefault('CODEX_MODEL','gpt-6-astra')
    os.environ['OPUS_EFFORT' if chosen=='opus' else 'CODEX_REASONING_EFFORT']=args.effort
    project.s.update(workflow_agent=chosen,director_agent=dict(agent=chosen,
        backend='claude_agent_sdk' if chosen=='opus' else 'codex exec structured tool decisions',
        model=os.environ.get('OPUS_MODEL','claude-opus-5-5') if chosen=='opus' else os.environ.get('CODEX_MODEL','gpt-6-astra'),
        effort=args.effort,selected_at=time.strftime('%Y-%m-%d %H:%M:%S')))
    project.save()
    return chosen
