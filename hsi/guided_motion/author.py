"""Fresh executable procedural authorship, followed by the original FK/IK."""
import hsi_paths
import argparse,ast,copy,hashlib,json,os,re,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'hsi'))
from hsi.canonical_motion.model_stages import invoke,dump
from hsi.guided_motion.runtime import solve_pose
from hsi.guided_motion.limb_contacts import feature_locations,body_feature_offsets
# vetted helper library importable as `import author_lib`, and a pre-bake lint
from hsi.guided_motion import author_lib
sys.modules.setdefault('author_lib',author_lib)
ALLOWED_IMPORTS=['numpy','math','copy','author_lib','hsi.guided_motion.author_lib',
                 # pure-computation modules, no file/process access
                 'numpy.linalg','numpy.random','numpy.polynomial','cmath','itertools','functools','collections','typing','dataclasses','bisect',
                 'heapq','statistics','fractions','enum','numbers']
from hsi.fullbody_draft.anatomy import build_registry
from optimize_sparse_pose import load_body

BANNED_ATTRS=['load','save','savez','savez_compressed','fromfile','tofile','loadtxt','savetxt','memmap','ctypeslib']
BANNED_NAMES=['open','eval','exec','compile','__import__','globals','locals','getattr','setattr','breakpoint']
SANITIZER_ALIAS='_author_lib_sanitizer'
def sanitize_source(src):
    """Rewrites what validate_source would reject but has a safe equivalent, BEFORE the
    check, instead of sending the response back: getattr(x, <computed name>[, default]) -> author_lib.get(x, name[, default]) (dict lookup or
    public attribute, private / file-access names raise at run time). Exact text edits at the AST positions (comments and layout kept);
    returns (source, [change records]). Anything without a safe equivalent is left for validate_source to reject."""
    try:tree=ast.parse(src)
    except SyntaxError:return src,[]
    edits=[]
    for n in ast.walk(tree):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='getattr' and 2<=len(n.args)<=3 and not n.keywords:
            k=n.args[1]
            if isinstance(k,ast.Constant) and isinstance(k.value,str):continue   # a constant name is checked as an attribute by validate_source
            edits.append((n.func.lineno,n.func.col_offset,n.func.end_col_offset,'getattr -> author_lib.get (computed attribute name)'))
    if not edits:return src,[]
    lines=src.split('\n')
    for ln,c0,c1,_ in sorted(edits,reverse=True):lines[ln-1]=lines[ln-1][:c0]+SANITIZER_ALIAS+'.get'+lines[ln-1][c1:]
    changes=[dict(line=ln+1,change=w,code=lines[ln-1].strip()[:200]) for ln,_,_,w in sorted(edits)]   # +1: the import line below
    return f'import author_lib as {SANITIZER_ALIAS}\n'+'\n'.join(lines),changes

def validate_source(d):
    tree=ast.parse(d['python_source']);assert any(isinstance(n,ast.FunctionDef) and n.name=='author' for n in tree.body),'Define author(context)'
    # getattr(x, 'name'[, default]) with a string-constant name that passes the attribute rule is the same as x.name and is allowed; a
    # computed name still could bypass the attribute rule and is rejected (lib.get covers dict/attribute lookups).
    safe=set()
    for n in ast.walk(tree):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='getattr':
            a=n.args;assert 2<=len(a)<=3 and not n.keywords and isinstance(a[1],ast.Constant) and isinstance(a[1].value,str),f'line {n.lineno}: getattr needs a string-constant attribute name (use lib.get(obj, key, default) for a computed key)'
            assert not a[1].value.startswith('_') and a[1].value not in BANNED_ATTRS,f'line {n.lineno}: No file/runtime access: getattr(..., {a[1].value!r})'
            safe.add(id(n.func))
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            modules=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module]
            assert all(m in ALLOWED_IMPORTS for m in modules),f'line {n.lineno}: import {modules}: only these imports are allowed: {ALLOWED_IMPORTS}'
        if isinstance(n,ast.Attribute):assert not n.attr.startswith('__') and n.attr not in BANNED_ATTRS,f'line {n.lineno}: No file/runtime access: attribute .{n.attr}'
        if isinstance(n,ast.Name) and id(n) not in safe:assert n.id not in BANNED_NAMES,f'line {n.lineno}: No runtime/file access: {n.id} is not allowed'
    compile(tree,'authored_motion.py','exec')

CODE_RULES=(Path(__file__).with_name('author_prompt.md').read_text().split('CODE RULES (checked before the code runs)')[1].split('\n\n')[0]
            if 'CODE RULES (checked before the code runs)' in Path(__file__).with_name('author_prompt.md').read_text() else '')
SOURCE_FIX_PROMPT='''The Python source below was rejected by the pre-run code check. Fix ONLY the reported violation(s) with the smallest local edit that keeps
the behaviour; do not rewrite, reformat or change anything else. Return English JSON only: {"edits":[{"old":"<exact text copied from the source,
unique in it>","new":"<replacement>"}],"note":"..."}. Each old must occur exactly once in the source; keep edits to the offending lines.
CODE RULES (checked before the code runs)'''+CODE_RULES+'''
CHECK ERROR:
{error}
SOURCE (line numbers are for reference only and are NOT part of the text):
{numbered}'''

# A RUNTIME exception of author(context) also gets the small local edit first, with the traceback and the author_lib
# signatures; invoke's full retry only when that local fix does not run.
RUNTIME_FIX_PROMPT='''The Python source below raised an exception when author(context) was executed. Fix ONLY the cause with the smallest local edit
that keeps the behaviour; do not rewrite, reformat or change anything else. Return English JSON only: {"edits":[{"old":"<exact text copied
from the source, unique in it>","new":"<replacement>"}],"note":"..."}. Each old must occur exactly once in the source.
CODE RULES'''+CODE_RULES+'''
author_lib (imported as lib) signatures and return values:
{lib_api}
RUNTIME ERROR:
{error}
SOURCE (line numbers are for reference only and are NOT part of the text):
{numbered}'''

def lib_api():
    import inspect
    from hsi.guided_motion import author_lib as L
    rows=[]
    for n,f in inspect.getmembers(L,inspect.isfunction):
        if n.startswith('_') or f.__module__!=L.__name__:continue
        doc=(inspect.getdoc(f) or '').split('\n')[0][:220];rows.append(f'lib.{n}{inspect.signature(f)}: {doc}')
    return '\n'.join(rows)

def apply_edits(src,edits):
    for e in edits:
        assert isinstance(e.get('old'),str) and e['old'] and src.count(e['old'])==1,f"edit old text must occur exactly once (found {src.count(e.get('old') or chr(0))}): {str(e.get('old'))[:120]!r}"
        src=src.replace(e['old'],str(e.get('new','')))
    return src

def local_source_fix(folder,source,error,runtime=None):
    """a response that fails only the
    pre-run code check gets a SMALL repair call -- exact old->new edits of the offending lines, image-free, effort AUTHOR_FIX_EFFORT
    (default low) -- instead of a whole new author response. invoke's own retry gives the fixer one more try with the new check error.
    The folder is keyed by the source+error hash, so a resume replays it. Returns (fixed source, record); raises ValueError when the
    violation cannot be fixed locally (the author invoke then falls back to its usual full retry)."""
    from hsi.canonical_motion.model_stages import invoke as _invoke
    dest=folder/f'source_fix_{hashlib.sha256((source+chr(0)+error).encode()).hexdigest()[:10]}'
    numbered='\n'.join(f'{i+1:4d}| {l}' for i,l in enumerate(source.split('\n')))
    def fixed(p):
        new,_=sanitize_source(apply_edits(source,p['edits']));validate_source(dict(python_source=new))
        if runtime is not None:runtime(new)   # runtime fix: the edited code must also run (its new error goes back to the fixer)
        return new
    prompt=(RUNTIME_FIX_PROMPT.replace('{lib_api}',lib_api()) if runtime is not None else SOURCE_FIX_PROMPT).replace('{error}',error).replace('{numbered}',numbered)
    old_eff=os.environ.get('OPUS_EFFORT');os.environ['OPUS_EFFORT']=os.environ.get('AUTHOR_FIX_EFFORT','low')
    try:p=_invoke(dest,prompt,[],fixed,resume=True,max_new_tokens=8000)
    finally:
        if old_eff is None:os.environ.pop('OPUS_EFFORT',None)
        else:os.environ['OPUS_EFFORT']=old_eff
    return fixed(p),dict(error=error,edits=p['edits'],note=p.get('note'),folder=str(dest))

def normalize_frame_numbers(authored):
    """0-based frame numbering (frame 0..N-1) -> 1..N; events shift too if one is at frame 0."""
    frames=authored['frames']
    if not isinstance(frames,list) or not all(isinstance(p,dict) for p in frames):raise ValueError('author(context)["frames"] must be a list of pose dicts')
    nums=[p.get('frame') for p in frames]
    if nums!=list(range(len(frames))):return None
    for p in frames:p['frame']=int(p['frame'])+1
    shift=any(int(e.get('frame',1))==0 for e in authored.get('events',[]))
    if shift:
        for e in authored['events']:e['frame']=int(e['frame'])+1
    return dict(source='0-based frame numbers',frames_shifted=True,events_shifted=shift)

def check_frames(frames,n,phaseids,contactids,registry,normalize=True):
    """The per-frame structure checks of main, with messages the author can act on."""
    if normalize:normalize_frame_numbers(dict(frames=frames,events=[]))
    if len(frames)!=n:raise ValueError(f'author returned {len(frames)} frames; exactly {n} are required')
    bad=[(i,p.get('frame')) for i,p in enumerate(frames,1) if p.get('frame')!=i]
    if bad:raise ValueError(f'frame numbers must be 1..{n} in order; first mismatches (index, frame): {bad[:5]}')
    bad=sorted({str(p.get('phase_id')) for p in frames if p.get('phase_id') not in phaseids})
    if bad:raise ValueError(f'unknown phase_id {bad}; use exactly the plan phase ids {sorted(phaseids)}')
    for i,p in enumerate(frames,1):
        if [x.get('limb') for x in p['constraints']]!=['left_leg','right_leg','left_arm','right_arm']:raise ValueError(f'frame {i}: constraints must be left_leg,right_leg,left_arm,right_arm in that order')
        for k in ['pelvis_world','facing_xy','spine_angles','finger_curl']:
            if not np.isfinite(np.asarray(p[k],float)).all():raise ValueError(f'frame {i}: {k} is not finite')
        if np.linalg.norm(p['facing_xy'])<=.1:raise ValueError(f'frame {i}: facing_xy has (near) zero length')
        for c in p['contacts']:
            if c['id'] not in contactids:raise ValueError(f"frame {i}: contact id {c['id']} is not a plan contact id {sorted(contactids)}")
            if c['feature'] not in registry:raise ValueError(f"frame {i}: feature {c['feature']} is not a registry feature")

def normalize_controls(authored,context,registry):
    phaseids={x['id'] for x in context['plan']['phases']};contactids={x['id'] for x in context['plan']['contacts']}
    renumbered=normalize_frame_numbers(authored)
    frames=authored['frames'];events=authored['events'];assert len(frames)==context['frames'],f"{len(frames)} frames authored, {context['frames']} required"
    meta=authored.setdefault('metadata',{});moving=meta.get('moving_objects',[]);moving_ids=[x['id'] for x in moving]
    if renumbered:meta['frame_numbering_normalized']=renumbered
    if 'contact_surface_assets' in context:
        meta['contact_surface_assets_file']='contact_surface_assets.json'
        assets=context['contact_surface_assets']['parts']
        asset_controllers={p['motion']['controller_id'] for p in assets if p.get('motion')}
        if not asset_controllers <= set(moving_ids):
            raise ValueError('Author must supply transforms for every completed moving contact part')
    if len(moving_ids)!=len(set(moving_ids)):raise ValueError('Moving-object IDs must be unique')
    for obj in moving:
        if not obj.get('evidence'):raise ValueError('Moving object needs current-scene evidence: '+obj['id'])
        if 'bounds' in obj:
            bounds=obj['bounds'];lo=np.asarray(bounds['min'],float);hi=np.asarray(bounds['max'],float)
            if lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite([*lo,*hi]).all() or np.any(hi<=lo):
                raise ValueError('Moving scan fragment needs finite ordered bounds: '+obj['id'])
    # hand-held props (held_props.py): checked when the option is on, dropped when it is off
    from hsi import held_props as _HP
    if meta.get('held_props'):
        if _HP.enabled(context.get('run_config') if isinstance(context,dict) else None):
            for _p in meta['held_props']:_HP.validate(_p,len(authored['frames']))
        else:meta['held_props_dropped']=meta.pop('held_props')
    proxies=meta.get('proxy_parts',[]);proxy_ids=[x['id'] for x in proxies]
    if len(proxy_ids)!=len(set(proxy_ids)) or set(proxy_ids)&set(moving_ids):raise ValueError('Proxy and moving-object IDs must be unique')
    aliases=dict(type='primitive',shape='primitive',center='center_world',axis='axis_world',radius='radius_m',length='length_m')
    for proxy in proxies:
        renamed={k:v for k,v in aliases.items() if k in proxy and v not in proxy}
        for k,v in renamed.items():proxy[v]=proxy.pop(k)
        if renamed:proxy['normalized_field_names']=renamed
    for proxy in proxies:
        if proxy.get('parent_moving_object_id') not in moving_ids or proxy.get('geometry_status')!='inferred' or not proxy.get('evidence'):
            raise ValueError('Each proxy needs a moving parent, inferred status and current-scene evidence: '+proxy['id'])
        if proxy.get('primitive')=='box':
            lo=np.asarray(proxy['bounds']['min'],float);hi=np.asarray(proxy['bounds']['max'],float)
            if lo.shape!=(3,) or hi.shape!=(3,) or np.any(hi<=lo):raise ValueError('Invalid proxy box bounds: '+proxy['id'])
        elif proxy.get('primitive')=='cylinder':
            axis=np.asarray(proxy['axis_world'],float);center=np.asarray(proxy['center_world'],float)
            if axis.shape!=(3,) or center.shape!=(3,) or not np.isfinite([*axis,*center]).all() or np.linalg.norm(axis)<1e-6 or proxy['radius_m']<=0 or proxy['length_m']<=0:
                raise ValueError('Invalid proxy cylinder dimensions: '+proxy['id'])
        else:raise ValueError('Unsupported proxy primitive (use box or cylinder): '+proxy['id'])
    # Normalize event milestones: sorted, one per frame, in range, and always covering the first/last frame.
    events=sorted([e for e in events if 1<=int(e['frame'])<=len(frames)],key=lambda e:int(e['frame']))
    events=[dict(e,frame=int(e['frame'])) for i,e in enumerate(events) if i==0 or int(e['frame'])!=int(events[i-1]['frame'])]
    for f,label in [(1,'Clip start'),(len(frames),'Clip end')]:
        if f not in [e['frame'] for e in events]:events.append(dict(frame=f,phase_id=frames[f-1]['phase_id'],action=label+' (added to cover the clip boundary)'))
    events.sort(key=lambda e:e['frame']);authored['events']=events
    assert events[0]['frame']==1 and events[-1]['frame']==len(frames)
    assert [e['frame'] for e in events]==sorted({e['frame'] for e in events})
    check_frames(frames,len(frames),phaseids,contactids,registry,normalize=False)
    for i,p in enumerate(frames,1):
        transforms=p.get('object_transforms',{})
        if set(transforms)!=set(moving_ids):raise ValueError(f'Frame {i} object_transforms must cover exactly the declared moving objects')
        for oid,t in transforms.items():
            axis=np.asarray(t['axis'],float);origin=np.asarray(t['origin'],float);translation=np.asarray(t['translation'],float)
            if axis.shape!=(3,) or origin.shape!=(3,) or translation.shape!=(3,) or not np.isfinite([*axis,*origin,*translation,t['angle_degrees']]).all() or abs(np.linalg.norm(axis)-1)>.01:
                raise ValueError(f'Frame {i} has invalid transform for moving object {oid}')
    return authored

def main(b,attempt,resume=False):
    assert hsi_paths.on_compute();cfg=json.loads((b/'run_config.json').read_text());scene=b/'draft'/cfg['example'];plan=json.loads((b/'planner/interaction_plan.json').read_text())
    saved_call=b/'authoring'/f'attempt_{attempt:02d}'
    if resume and not (saved_call/'output.json').exists() and not list(saved_call.glob('response_*.txt')):
        raise ValueError('No saved author response to replay; local-stage resume cannot silently request a new whole-motion source.')
    archive=np.load(Path(hsi_paths.smplx('male')),allow_pickle=True);model={k:archive[k] for k in ['v_template','f','J_regressor','kintree_table','posedirs','weights']};J=model['J_regressor']@model['v_template']
    from hsi import body_contact_registry as bcr
    if bcr.enabled():
        # the per-hypothesis patches come from the ONE body contact registry (legacy keys identical to build_registry + right_index_tip; new
        # parts added)
        registry=bcr.patch_definitions()
    else:
        body,_=load_body(Path(hsi_paths.BODY_MODELS)/'smplx','male','npz','cpu');registry=build_registry(body)
        registry['right_index_tip']=dict(vertices=[7669],definition='Existing canonical right index fingertip')
    dump(b/'anatomical_patch_definitions.json',registry)
    measurements=json.loads((scene/'scene_measurements.json').read_text());samples=measurements['uniform_view_samples'];samples=[dict(sample_id=i,**s) for i,s in enumerate(samples)];measurements['uniform_view_samples']=samples[::max(1,len(samples)//650)]
    if (scene/'object_scene_samples.json').exists():
        # this hypothesis' plan objects + the sparse background layer; same dict keys (+object_id, visible), so
        # author_lib.samples/surface_point are unchanged
        osamp=json.loads((scene/'object_scene_samples.json').read_text());own={o['id'] for o in plan['objects']}|{'nearby','background'}
        measurements['uniform_view_samples']=[s for s in osamp['samples'] if s['object_id'] in own]
        measurements['sample_mode']=osamp['sample_mode']+': samples on the plan objects (object_id; visible=false = mesh surface hidden from the reference camera, geometry only, no image evidence) + \'nearby\' (other scan surfaces within 0.5 m of them: obstacles to keep clear of) + a sparse background layer'
    dimensions=dict(height=float(np.ptp(model['v_template'][:,1])),pelvis_above_soles=float(J[0,1]-model['v_template'][registry['left_sole']['vertices'],1].mean()),thigh=float(np.linalg.norm(J[4]-J[1])),shin=float(np.linalg.norm(J[7]-J[4])),upper_arm=float(np.linalg.norm(J[18]-J[16])),forearm=float(np.linalg.norm(J[20]-J[18])))
    context=dict(frames=cfg['draft_frames'],fps=cfg['fps'],plan=plan,measurements=measurements,body_dimensions=dimensions,contact_features=list(registry))
    # where each limb feature sits
    context['contact_feature_locations']=feature_locations(model,registry)
    # template feature offsets for author_lib (endpoint_for_feature / pelvis_for_feature / hook_under / seat_support)
    context['body_feature_offsets']=body_feature_offsets(model,registry)
    # body contact registry: the planner's part per plan contact (registry id; old free-text plans: compatibility map, a hint only)
    context['plan_contact_parts']=bcr.plan_parts(plan,registry)
    surface_path=scene/'contact_surface_assets.json'
    if surface_path.exists():
        from hsi.contact_surface_assets import validate as validate_assets
        context['contact_surface_assets']=validate_assets(json.loads(surface_path.read_text()))
    # compact sample table in the prompt only; run_author still gets the full context the HELD_PROPS section (hand-held props,
    # hsi/held_props.py) is shown only when the option is on
    from hsi import held_props as _HP
    _ap=Path(__file__).with_name('author_prompt.md').read_text()
    if not _HP.enabled(cfg):_ap=re.sub(r'<!--HELD_PROPS-->.*?<!--/HELD_PROPS-->\n*','',_ap,flags=re.S)
    else:_ap=_ap.replace('<!--HELD_PROPS-->\n','').replace('<!--/HELD_PROPS-->\n','')
    request=_ap+'\nREQUEST:\n'+json.dumps(author_lib.prompt_context(context),separators=(',',':'))
    if attempt>1:
        # the latest earlier attempt that produced code (a crashed call or a redraft may leave gaps)
        earlier=[p for p in sorted((b/'authoring').glob('attempt_[0-9][0-9]')) if int(p.name[8:])<attempt and (p/'output.json').exists()]
        if earlier:request+='\nCURRENT-RUN AUTHOR CODE TO CORRECT:\n'+json.dumps(json.loads((earlier[-1]/'output.json').read_text()))
        for p in [b/'validation.json',b/'draft_error.json']:
            if p.exists():request+='\nCURRENT-RUN FAILURE:\n'+p.read_text()
    if (b/'redraft_evidence.json').exists():
        # redraft_hypothesis passes every earlier failure of this hypothesis
        request+='\nREDRAFT: earlier drafts of THIS hypothesis failed. Evidence (verification findings, limb drift / contact conflicts, crashes). Fix the causes; do not repeat them:\n'+(b/'redraft_evidence.json').read_text()
    for crash in sorted((b/'authoring').glob(f'attempt_{attempt:02d}_crashed*')):
        # a crashed authoring call is retried once without consuming an attempt (run.py); show the crash
        if (crash/'crash.json').exists():request+='\nTHE PREVIOUS CALL OF THIS ATTEMPT CRASHED; avoid this error:\n'+(crash/'crash.json').read_text()[-4000:]
    phaseids={x['id'] for x in plan['phases']};contactids={x['id'] for x in plan['contacts']};ran={}
    def run_author(source):
        namespace={};exec(compile(source,'authored_motion.py','exec'),namespace)
        out=namespace['author'](copy.deepcopy(context))
        return json.loads(json.dumps(out,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))
    def validate(d):
        # run the code and the frame checks INSIDE invoke's retry loop, so a crash or a structural error is sent back to the author instead
        # of costing an attempt rewrite safely fixable violations first (sanitize_source); the record goes into output.json
        d['python_source'],fixed=sanitize_source(d['python_source'])
        if fixed:d['source_sanitized']=fixed
        try:validate_source(d)
        except AssertionError as e:   # pre-run check violation -> local edit of the offending lines, not a whole re-author
            d['python_source'],rec=local_source_fix(b/'authoring'/f'attempt_{attempt:02d}',d['python_source'],str(e))
            d['source_fixes']=d.get('source_fixes',[])+[rec]
        from hsi.guided_motion.plan_check import validate_author_infeasibility
        validate_author_infeasibility(d.get('plan_infeasibility'), contactids)
        try:authored=run_author(d['python_source'])
        except Exception as e:
            import traceback;err=f'author(context) raised {type(e).__name__}: {e}; '+traceback.format_exc()[-1200:]
            def runs(src):
                try:run_author(src)
                except Exception as e2:raise AssertionError(f'author(context) still raised {type(e2).__name__}: {e2}; '+traceback.format_exc()[-800:])
            try:d['python_source'],rec=local_source_fix(b/'authoring'/f'attempt_{attempt:02d}',d['python_source'],err,runtime=runs)
            except Exception as e3:raise ValueError(err+f' [local runtime fix failed: {str(e3)[-400:]}]')
            d['source_fixes']=d.get('source_fixes',[])+[dict(rec,kind='runtime')];authored=run_author(d['python_source'])
        check_frames(copy.deepcopy(authored['frames']),cfg['draft_frames'],phaseids,contactids,registry)
        ran[d['python_source']]=authored
    # resume: validate the recorded response of this attempt again instead of a new model call. author calls can hit
    # ServerOutputLimitError at the 18000-token default (high-effort thinking counts against it; the 11-03 responses were 25-37 KB and only
    # just fitted). AUTHOR_MAX_TOKENS (default 48000) is a cap, not a target.
    d=invoke(b/'authoring'/f'attempt_{attempt:02d}',request,[ROOT/cfg['original_image']],validate,resume=resume,max_new_tokens=int(os.environ.get('AUTHOR_MAX_TOKENS','48000')))
    code=b/'authoring'/f'attempt_{attempt:02d}'/'authored_motion.py';code.write_text(d['python_source'])
    saved=code.parent/'authored_data.json'
    authored=json.loads(saved.read_text()) if saved.exists() else ran.get(d['python_source']) or run_author(d['python_source'])
    if not saved.exists():dump(saved,authored)
    from hsi.guided_motion.local_content_repair import repair_authored
    authored=repair_authored(b,attempt,authored,context,registry,model)
    frames=authored['frames'];events=authored['events'];meta=authored.setdefault('metadata',{})
    meta['author_lib_imported']=bool(re.search(r'author_lib',d['python_source']))
    if 'contact_surface_assets' in context:
        from hsi.contact_surface_assets import bind_frame_contacts
        bindings=bind_frame_contacts(context['contact_surface_assets'],frames)
        dump(scene/'surface_contact_bindings.json',bindings)
    results=[];errors=[];contacterrors=[]
    for p in frames:
        r=solve_pose(model,p,registry);results.append(r);errors.extend(dict(frame=p['frame'],**e) for e in r['constraint_errors']);contacterrors.extend(dict(frame=p['frame'],**e) for e in r['anatomical_contact_errors'])
        if p['frame']%20==0:print('PROCEDURAL_FRAME',p['frame'],flush=True)
    for event in events:
        p=frames[event['frame']-1];event.update(pelvis_world=p['pelvis_world'],pelvis_pitch=p['pelvis_pitch'],spine_angles=p['spine_angles'],occurrence=event.get('occurrence',1),active_contact_ids=[c['id'] for c in p['contacts']],body_contacts=[dict(feature=c['feature'],contact_id=c['id'],surface=c.get('surface','inferred_'+c['id'])) for c in p['contacts']],checks=[],source_requirements=[p['phase_id']])
    arrays=dict(local_rotations=np.array([r['local'] for r in results],np.float32),global_rotations=np.array([r['global_rotations'][0] for r in results],np.float32),world_joints=np.array([r['joints'] for r in results],np.float32),vertices_world=np.array([r['vertices'] for r in results],np.float32),corrected_template=np.array([r['corrected_template'] for r in results],np.float32),pelvis_world=np.array([r['joints'][0] for r in results],np.float32),parents=results[0]['parents'],rest_joints=J,faces=model['f'],fps=cfg['fps'])
    np.savez_compressed(scene/'planned_motion.npz',**arrays)
    meta['anatomical_clothing']=True
    dump(scene/'motion_spec.json',dict(frames=len(frames),fps=cfg['fps'],events=events,metadata=meta,method='Guidance plan, fresh executable full-body procedural authorship, original FK/IK with skin-contact feedback'))
    dump(scene/'anchors.json',authored['anchors']);dump(scene/'frame_specs.json',frames);dump(scene/'compiled_controls.json',dict(events=events,axes=authored['axes'],source='Executable procedural authored motion; this is an export, not numerical plan compilation'))
    dump(scene/'motion_report.json',dict(frames=len(frames),fps=cfg['fps'],max_target_error_m=max([e['error_m'] for e in errors] or [0]),contact_max_error_m=max([e['error_m'] for e in contacterrors] or [0]),endpoint_drift_max_m=max([e['drift_m'] for r in results for e in r.get('endpoint_drift',[])] or [0]),all_constraint_errors=errors,anatomical_contact_errors=contacterrors,inferred_supports=[k for k,v in authored['anchors'].items() if v['geometry_status']=='inferred'],limitations=d['uncertainties']))
    dump(b/'planner/adaptation_report.json',dict(rationale=d['rationale'],adaptations=d['adaptations'],uncertainties=d['uncertainties'],plan_infeasibility=d.get('plan_infeasibility')))
    inputs=json.loads((scene/'inputs.json').read_text());inputs.update(planner_used=True,plan_json_used=True,plan_source=str(b/'planner/interaction_plan.json'),previous_targets_used=False,previous_poses_used=False,author_source_sha256=hashlib.sha256(code.read_bytes()).hexdigest(),method='Fresh executable procedural authoring');dump(scene/'inputs.json',inputs)
    dump(b/'case.json',dict(scope='draft preview only; fitting keyframes not yet extracted',frames=[],surfaces={}))
    review_ids=sorted(set([e['frame'] for e in events]+np.linspace(1,len(frames),12).round().astype(int).tolist()));entries=[]
    for f in review_ids:
        path=b/'draft_preview_poses'/f'frame_{f:04d}.npz';path.parent.mkdir(exist_ok=True);np.savez_compressed(path,vertices=arrays['vertices_world'][f-1:f],faces=model['f']);entries.append(dict(stage='draft',frame=f,path=str(path),targets={}))
    dump(b/'draft_review_entries.json',entries);print('AUTHORED_COMPLETE',len(frames),len(events),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--attempt',type=int,default=1);p.add_argument('--resume',action='store_true');a=p.parse_args()
    try:main(a.folder.resolve(),a.attempt,a.resume)
    except Exception as e:dump(a.folder/'draft_error.json',dict(error=str(e),attempt=a.attempt));raise
