"""Write the Ref2VA prompt for ONE case with the workflow agent (WORKFLOW_AGENT=astra|opus).

The agent sees the original scene photo, the optimized keyframe renders (the references, in
order) and the plan context of each keyframe, and returns only the case-specific parts as
JSON. The fixed parts that made Ref2VA runs work (white body = coarse pose
proxy, weak references, locked-off camera, natural motion, silent) are assembled here, so
every case keeps the same structure and the number of <Picture k> always equals the refs.
    python -m hsi.video_gen.author_prompt --folder <hypothesis> [--duration 5]
      -> <hypothesis>/video_gen/prompt.txt, prompt.json, prompt_authoring/ (model call)
"""
import argparse,json,os,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from hsi.video_gen.case import load_case
from hsi.canonical_motion.model_stages import invoke,dump

FIELDS={
 'scene_kind':'short noun for the place, e.g. "hallway", "living room", "bedroom"',
 'scene_features':'one clause starting with "featuring": every salient object visible in the pictures (furniture, the interaction object, walls, floor, foreground items), concrete colours and materials, read from the photo and renders',
 'person':'one clause: an adult man (the body model is male) with hair, clothing and footwear suited to THIS activity and place; plain, non-branded clothing',
 'contact_shadows':'where his body touches the scene, e.g. "where he touches the shelves"',
 'weight_load':'what visibly takes his weight, e.g. "the saddle and the pedals"',
 'picture_stages':'list, one per picture IN ORDER, each starting "the stage where he ..." and describing what that render shows in plain words (position, posture, which hand/foot is on what); no frame numbers',
 'action_phrase':'gerund phrase for the whole shot, e.g. "climbing onto the lower shelves of the bookcase and reaching up for the storage box on top of it"',
 'retained_items':'comma list of the scene items that must stay exactly as pictured',
 'camera_view':'where the fixed camera looks from, e.g. "a view from down the hallway looking straight at the bookcase"',
 'lighting':'short phrase, e.g. "soft indoor daylight"',
 'shot':'one paragraph, present tense: the continuous movement through all picture stages, naming body parts, the surfaces they use and how weight transfers; must stay consistent with the pictures',
 'hands_and_feet':'one paragraph on what the proxy cannot show for THIS action: grip/finger and foot/toe behaviour on the specific surfaces, balance corrections, head direction',
 'scene_physics':'one sentence: which scene objects take his weight and stay firmly in place, what else stays where it is',
}

# Proxy body colour named in the prompt; must match the render (BODY_RGB in render_experiment.py). .
PROXY_COLOR=os.environ.get('PROXY_COLOR','white')

def build_request(case,duration):
    n=len(case['pictures'])
    pics='\n'.join(f"<Picture {p['picture']}> = image {p['picture']+1}: t={p['time_s']} s of the planned motion, phase \"{p['phase_name']}\" (goal: {p['phase_goal']}); draft action: {p['draft_action']}; active contacts: {', '.join(p['active_contacts']) or 'none'}" for p in case['pictures'])
    C=PROXY_COLOR
    return f'''You write the case-specific parts of a prompt for an omni-reference video model (MiniMax-H3 Ref2VA).
The model receives the {n} rendered pictures below as references and must realize the plain {C} SMPL-X body as a photographed real person moving naturally through the scene, as ONE continuous {duration:g}-second locked-off shot, silent.

Image 1 is the original photo of the scene (context only; it is not sent to the video model).
Images 2..{n+1} are <Picture 1>..<Picture {n}>: the optimized body renders, all from the same fixed camera, in temporal order.

Intended action: {case['action']}
{pics}

Describe what the pictures actually show; use the plan text only to name intentions. The white body is a coarse proxy: do not describe mesh artefacts, stiffness or small penetrations as part of the action. Cyan boxes in the renders are helper geometry, not real objects; never mention them.
The video model has no negative prompt and handles negations poorly, so write every field as positive, affirmative description of what happens and what is seen: avoid "no", "not", "never", "without", "instead of" and lists of things that do not happen.

Return JSON only with exactly these keys:
''' + json.dumps({k:v for k,v in FIELDS.items()},indent=1) + f'''
"picture_stages" must have exactly {n} entries.'''

def validate_for(n):
    def validate(d):
        assert set(d)==set(FIELDS),f'keys must be exactly {sorted(FIELDS)}'
        for k in FIELDS:
            if k=='picture_stages':continue
            assert isinstance(d[k],str) and d[k].strip(),f'{k} must be a non-empty string'
        st=d['picture_stages'];assert isinstance(st,list) and len(st)==n,f'picture_stages needs exactly {n} entries'
        assert all(isinstance(s,str) and s.startswith('the stage where') for s in st),'each stage starts with "the stage where"'
        neg=sorted({m.group(0) for m in re.finditer(r"\b(no|not|never|none|nothing|without|n't)\b",' '.join([d[k] for k in FIELDS if k!='picture_stages']+st),re.I)})
        assert not neg,f'positive phrasing only (the video model has no negative prompt): rewrite the sentences using {neg}'
        text=json.dumps(d).lower();assert 'cyan' not in text and not re.search(r'\bframe \d',text),'no helper boxes or frame numbers'
    return validate

def lower_first(t):
    return t[0].lower()+t[1:] if t[:2].istitle() and not t[:2].isupper() else t

def assemble(d,n,duration):
    C=PROXY_COLOR
    P=f'<Picture 1> through <Picture {n}>';secs={5:'five',6:'six',7:'seven',8:'eight',10:'ten'}.get(int(duration),f'{duration:g}')
    lines=['subject_definitions:',
     f"<Subject 1> is the {d['scene_kind']} shown in {P}, {d['scene_features'].rstrip('.')}.",
     f"<Subject 2> is the man. The smooth, hairless, plain {C} untextured figure in {P} is a coarse pose proxy: it supplies only where his body is in the room and roughly how it is posed. He is realized as a real person filmed on camera - {d['person'].rstrip('.')}, with real hair, a real face and gaze, real clothing, hands whose fingers wrap and grip, skin and clothing that compress where they press on surfaces, relaxed natural joint angles, real skin shading, soft contact shadows {d['contact_shadows'].rstrip('.')}, and body weight that visibly loads {d['weight_load'].rstrip('.')}."]
    lines+=[f'<Picture {i+1}> shows {s.rstrip(".")}.' for i,s in enumerate(d['picture_stages'])]
    # endpoint frames stated explicitly
    lines+=[f'<Picture 1> is the beginning frame of the target video and <Picture {n}> is its ending frame: the video opens with <Subject 2> in the position and posture of <Picture 1> and closes with him in the position and posture of <Picture {n}>.']
    lines+=['','summary:',
     f"[reference generation] The target video is a single continuous {secs}-second shot of <Subject 2> {d['action_phrase'].rstrip('.')} in <Subject 1>. {P} show the ordered stages the movement passes through, from <Picture 1> as the beginning frame to <Picture {n}> as the ending frame; they guide the route his body takes, while the timing between them is free. The movement between and through those stages is fluid, continuous natural human motion. The camera stays fixed in one position. The {C} proxy body is realized as a photographic human who is present and clearly visible from the first frame to the last.",
     '','retention_analysis:',
     f"<Subject 1> (appears throughout): fully_preserved - {d['retained_items'].rstrip('.')} are retained as pictured, seen from a fixed camera.",
     "<Subject 2> (appears throughout): transferred - his build and the route his body takes through the room come from the pictures; the plain {C} mesh surface is replaced by a photographed person whose face, hair and clothing stay the same throughout.",
     f"{P}: weak_reference - coarse position and posture guides. Follow them for where the body is and roughly how it is oriented; generate everything they cannot express, and move more naturally than they do wherever a picture looks stiff or physically awkward.",
     '','detailed_description:',
     f"The target video is live-action and photorealistic, lit by {d['lighting'].rstrip('.')}. The camera is completely static for the whole {secs} seconds: locked off on a tripod in the position from which {P} are rendered, {d['camera_view'].rstrip('.')}. The framing, focal length and every frame edge stay exactly as in {P} from the first frame to the last, in one continuous take, and the whole room holds the same screen position throughout. The room stays still; only <Subject 2> moves, and he stays in view for the whole shot.",
     f"[Shot 1] {d['shot'].strip()}",
     f"The pose proxy cannot show how the hands and feet work, so generate that: {lower_first(d['hands_and_feet'].strip())}",
     "Wherever a proxy pose looks stiff or physically awkward, he moves the way a real person actually moves. The proxy fixes where he is; his own body decides how he articulates.",
     f"The whole sequence is one continuous, natural human movement with real weight and balance: fluid transitions between positions, a varied human pace that speeds up and settles, a single forward progression through the action, feet planted firmly on the surfaces that carry them, relaxed flexible limbs, and every limb moving around the furniture along its surfaces. {d['scene_physics'].strip()}",
     '','overall_soundscape:',
     'Silent. The target video has a completely silent audio track.',
     '','non_diegetic_music:','N/A','']
    return '\n'.join(lines)

def main(folder,duration,resume):
    case=load_case(folder);n=len(case['pictures']);out=Path(case['folder'])/'video_gen';out.mkdir(exist_ok=True)
    d=invoke(out/'prompt_authoring',build_request(case,duration),[case['original_image'],*[p['reference'] for p in case['pictures']]],validate_for(n),resume=resume)
    text=assemble(d,n,duration);(out/'prompt.txt').write_text(text)
    dump(out/'prompt.json',dict(case=case,duration_s=duration,authored=d,references=[p['reference'] for p in case['pictures']]))
    print('VIDEO_PROMPT_WRITTEN',out/'prompt.txt',n,'pictures',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--duration',type=float,default=5.0)
    p.add_argument('--resume',action='store_true',help='reuse a recorded authoring response instead of calling the agent again')
    a=p.parse_args();main(a.folder,a.duration,a.resume)
