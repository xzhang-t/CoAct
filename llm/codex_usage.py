"""Parse Codex JSON events without treating missing usage as zero consumption."""
import json


def parse_events(text):
    turns = []; messages = []
    for line in text.splitlines():
        try: event = json.loads(line)
        except (ValueError, TypeError): continue
        if not isinstance(event, dict): continue
        if event.get('type') == 'turn.completed' and isinstance(event.get('usage'), dict):
            turns.append(event['usage'])
        item = event.get('item') or {}
        if event.get('type') == 'item.completed' and item.get('type') == 'agent_message':
            messages.append(item.get('text', ''))
    keys = ('input_tokens', 'cached_input_tokens', 'output_tokens')
    usage = {k: sum(u[k] for u in turns) if turns and all(isinstance(u.get(k), int) for u in turns) else None for k in keys}
    usage['total_tokens'] = usage['input_tokens'] + usage['output_tokens'] if all(usage[k] is not None for k in ('input_tokens','output_tokens')) else None
    usage['uncached_input_tokens'] = usage['input_tokens'] - usage['cached_input_tokens'] if all(usage[k] is not None for k in ('input_tokens','cached_input_tokens')) else None
    return dict(usage=usage, reported_turns=len(turns), answer='\n'.join(messages))
