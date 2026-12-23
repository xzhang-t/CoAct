"""Shared FK/IK realization, five-point VPoser fit and A/B/C replay.
Restoring input rotations and freezing optimizer joints are separate explicit options.
"""
import os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from .common import ROOT, JOINTS, BODY_JOINTS, read, dump, solver_environment

from .common import POLICY
VARIANTS = {k: v for k, v in POLICY['b_variants'].items() if k != 'sources'}  # B variants; provenance in policy.json


def realize_proposal(case, attempt_dir, proposal):
    """author_pose_reinitialization.py (astra_initialization profile) on a root prepared like a repair row."""
    from .fixed_contacts import validate_revisions
    validate_revisions(case, proposal)
    shutil.copy2(case.selected, attempt_dir / 'baseline.npz'); shutil.copy2(case.contacts_path, attempt_dir / 'contacts.json')
    dump(attempt_dir / 'render_manifest.json', dict(frame=case.frame, scene=case.scene_mesh, poses=dict(baseline=str(attempt_dir / 'baseline.npz'))))
    spec = dict(proposal, joint_names=JOINTS, model_path=str(case.model_path), gender=case.gender)
    dump(attempt_dir / 'authored_proposal.json', spec)
    cmd = [sys.executable, str(ROOT / 'hsi/author_pose_reinitialization.py'), '--root', str(attempt_dir), '--pose-profile', 'astra_initialization']
    with open(attempt_dir / 'initialization.log', 'w') as f: subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, cwd=ROOT, env=solver_environment(case))
    return attempt_dir / 'candidate_0000/initial.npz'


def naturalize(case, attempt_dir, init_path, keep_joints, model, *, keep_root=False):
    """Original five-point fit, optionally restoring explicitly requested rotations."""
    from hsi.vposer_fit_keep_joints import vposer_fit_keep_joints
    init = dict(np.load(init_path, allow_pickle=True))
    if type(case).__name__ in ('Case','FrameCase'):
        from hsi.vposer_fit_keep_joints import expand
        keep_joints=[j for j in expand(keep_joints) if j not in ('left_wrist','right_wrist')]
    # the repair's VPoser fit gets the arm polish (draft = this attempt's authored pose); draft keyframes only -- a VideoCase frame is a
    # video frame, and a FrameCase non-keyframe has no plan contacts (context None)
    polish = None
    if type(case).__name__ in ('Case','FrameCase') and getattr(case, 'hypothesis', None):
        from hsi.arm_polish import context as polish_context
        polish = polish_context(case.hypothesis, case.frame, attempt_dir/'naturalize/arm_polish', draft=init_path)
    out, report = vposer_fit_keep_joints(init, keep_joints, str(case.model_path), case.gender, case.vposer, keep_root=keep_root, arm_polish=polish)
    nat = dict(init, **out)  # retain the raw fit, fitted latent and actual output geometry
    np.savez_compressed(attempt_dir / 'natural.npz', **nat); dump(attempt_dir / 'naturalize/report.json', report)
    if model is not None:
        from hsi.vposer_fit_diagnostics import inspect
        try:
            # Explicit composite calls are compared as such; never called a pure fit.
            diagnostics=inspect(init_path,attempt_dir/'natural.npz',model,case.scene_mesh,case.scene_sdf,
                case.contacts_path,attempt_dir/'naturalize/fit_regression.json',floor_z=case.floor_z)
            diagnostics['output_kind']=report['output_kind'];dump(attempt_dir/'naturalize/fit_regression.json',diagnostics)
        except Exception as e:
            dump(attempt_dir/'naturalize/fit_regression.json',dict(status='needs_numeric_retry',error=f'{type(e).__name__}: {e}',whole_draft_retry_allowed=False))
    return attempt_dir / 'natural.npz'


def contact_sets(case, attempt_dir, proposal):
    from .fixed_contacts import validate_revisions
    sets = {'original': case.contacts_path}
    from . import contact_semantics as semantics
    if semantics.context(case) is not None:
        if not proposal.get('contact_revisions'): return sets
        try:
            validate_revisions(case, proposal)
            report = semantics.review(case, attempt_dir, proposal)
            dump(attempt_dir / 'target_revision_review.json', report)
            doc = semantics.apply(case, proposal, report)
            dump(attempt_dir / 'contacts_revised.json', doc)
            sets['revised'] = attempt_dir / 'contacts_revised.json'
        except Exception as e:
            dump(attempt_dir / 'target_revision_rejected.json', dict(error=str(e), original_targets_retained=True))
        return sets
    validate_revisions(case, proposal)
    if proposal.get('contact_revisions'):
        doc = read(case.contacts_path)
        drop = {r['body_part']: r for r in proposal['contact_revisions'] if r.get('action') == 'drop'}   # video repair drops a contact
        if drop:
            doc.setdefault('excluded_contacts', []).extend(dict(c, exclusion_reason='dropped by the video keyframe repair: ' + drop[c['body_part']]['reason']) for c in doc['contacts'] if c['body_part'] in drop)
            doc['contacts'] = [c for c in doc['contacts'] if c['body_part'] not in drop]
        for r in proposal['contact_revisions']:
            if r.get('action') == 'drop': continue
            for c in doc['contacts']:
                if c['body_part'] == r['body_part']:
                    c['original_target_position_world'] = c['target_position_world']; c['target_position_world'] = list(map(float, r['new_target_world']))
                    if 'target_world' in c: c['target_world'] = c['target_position_world']
                    if c.get('allowed_surface_region'):  # video contacts carry a tangent disk centred on the target (contact_target_region checks it)
                        c['allowed_surface_region']['center_world'] = c['target_position_world']
                    c['revision'] = dict(source='draft author (keyframe repair)', reason=r['reason'])
        dump(attempt_dir / 'contacts_revised.json', doc); sets['revised'] = attempt_dir / 'contacts_revised.json'
    return sets


LIVE = ROOT / 'align3d/optimize_frame_pose.py'


def _env(case, live=False):
    """live: the live align3d optimizer replaces an old snapshot: align3d goes BEFORE the snapshot on the path."""
    env = solver_environment(case)
    if live: env['PYTHONPATH'] = str(ROOT / 'align3d') + ':' + env['PYTHONPATH']
    return env


def _run(case, cmd, log, live=False):
    from hsi.compute_pool import run
    run(case,cmd,log,_env(case,live))


def _remove_once(cmd, sub):
    sub = list(map(str, sub))
    if not sub: return list(cmd)
    for i in range(len(cmd) - len(sub), -1, -1):
        if list(map(str, cmd[i:i + len(sub)])) == sub: return list(cmd[:i]) + list(cmd[i + len(sub):])
    raise ValueError(f'recorded extra flags {sub} not found in the stage command')


def config_command(case, src):
    """the keyframe's own stage command with the extras recorded in
    its run's stageab_settings.json replaced by the abc_config.json defaults (A or B; C inherits B). An optimizer snapshot that predates a
    config flag is replaced by the live align3d optimizer (returned live=True, recorded in the command file)."""
    import abc_config
    conf = abc_config.load(abc_config.path() or abc_config.DEFAULT); a_def, b_def = abc_config.default_flags(conf)
    cmd = read(case.kf / src); st = case.kf.parent / 'stageab_settings.json'; is_a = 'stage_A' in src
    rec = read(st) if st.exists() else {}
    cmd = _remove_once(cmd, rec.get('a_extra' if is_a else 'b_extra', [])) + (a_def if is_a else b_def)
    if not is_a and conf.get('self_collision',{}).get('policy')=='cross_body_v1':
        cleaned=[];i=0
        while i<len(cmd):
            if cmd[i]=='--self_collision':i+=2
            else:cleaned.append(cmd[i]);i+=1
        cmd=cleaned
        for pair in abc_config.cross_body_pairs():cmd+=['--self_collision',pair]
    known = Path(cmd[1]).read_text(); need = [f for f in a_def + b_def + ['--support_root_shift', '--w_scene_in_body'] if f.startswith('--')]
    live = 'body_contact_surface_v1' not in known or any(f"'{f}'" not in known and f'"{f}"' not in known for f in need)
    if live: cmd[1] = str(LIVE)
    return cmd, live


def video_body_input(case, inp, out):
    """a VIDEO keyframe is always optimized on
    the video body. An input pose with other betas (the re-authoring agent writes the draft body's) gets the keyframe's own betas
    (abc/vf_N/aligned_input.npz) and its vertices recomputed before any stage runs; -> the path to feed the stage."""
    if type(case).__name__ != 'VideoCase' or not (case.kf / 'aligned_input.npz').exists(): return inp
    ref = np.load(case.kf / 'aligned_input.npz', allow_pickle=True); z = dict(np.load(inp, allow_pickle=True))
    if 'betas' not in z or 'betas' not in ref.files or np.allclose(np.asarray(z['betas']).ravel()[:10], np.asarray(ref['betas']).ravel()[:10], atol=1e-5): return inp
    from .common import body_model, realize
    z['betas'] = np.asarray(ref['betas'], np.float32).reshape(np.asarray(z['betas']).shape)
    V, _ = realize(body_model(case), z); z['verts_world'] = V[None].astype(np.float32)
    fixed = Path(out).with_name(Path(out).stem + '_input_video_body.npz'); np.savez_compressed(fixed, **z)
    print('VIDEO_BODY', case.frame, 'input betas replaced by the video body', fixed, flush=True); return fixed


def _replay(case, src, inp, out, contacts, add=()):
    from .common import unified
    inp = video_body_input(case, inp, out)
    cmd, live = config_command(case, src) if unified() else (read(case.kf / src), False)
    cmd[cmd.index('--input_npz') + 1] = str(inp); cmd[cmd.index('--output_npz') + 1] = str(out)
    cmd[cmd.index('--rich_contacts') + 1] = str(contacts)
    if src=='stage_B_command.json' and (case.kf/'arm_protect.json').exists():
        # the kf's polished-arm protection belongs to ITS input; a replayed candidate brings its own (fit_candidates.protection)
        ap=read(case.kf/'arm_protect.json');drop={f"{j}={ap['weight']:g}" for j in ap['joints']};clean=[];i=0
        while i<len(cmd):
            if cmd[i]=='--joint_reg_weight' and i+1<len(cmd) and cmd[i+1] in drop:i+=2
            else:clean.append(cmd[i]);i+=1
        cmd=clean
    cmd += list(add)
    # a search variant flag the snapshot optimizer does not know switches this replay to the live optimizer instead of failing
    flags = [f for f in map(str, add) if f.startswith('--')]   # only when flags are added and the solver file exists (tests use stub commands)
    if flags and Path(cmd[1]).is_file():
        known = Path(cmd[1]).read_text()
        if any(f"'{f}'" not in known and f'"{f}"' not in known for f in flags): cmd[1] = str(LIVE); live = True
    if src=='stage_B_command.json':
        # Free-root experiment was declined. Restore the ordinary B/C policy,
        # even if a saved command contains an experimental orientation unlock.
        cmd=[x for x in cmd if x not in ('--free_global_orient','--rigid_translation_only')]
        if '--freeze_transl' not in cmd:cmd+=['--freeze_transl']
    dump(Path(out).with_name(Path(out).stem + '_command.json'), cmd)
    _run(case, cmd, Path(out).with_suffix('.log'), live)
    return live


def stage_a(case, cset_dir, natural, contacts, add=()):
    """Collision-first A replayed from the kf's stage_A_command.json (shared by the B variants of one contact set).
    add: A flags of a search-space variant (rigid caps), appended after the defaults (last wins)."""
    cset_dir.mkdir(parents=True, exist_ok=True); _replay(case, 'stage_A_command.json', natural, cset_dir / 'stage_A.npz', contacts, add)
    return cset_dir / 'stage_A.npz'


def agent_flags(b):
    """The author's B variant (b_params, ranges in policy.json b_param_space) as optimize_frame_pose flags (freeze handled by stage_bc)."""
    f = ['--w_pen', str(float(b['w_pen']))]
    if b.get('w_self') is not None:f+=['--w_self',str(float(b['w_self']))]
    if float(b['support_root_shift_m']) > 0: f += ['--support_root_shift', str(float(b['support_root_shift_m'])), '--support_far_m', '0']
    if float(b['w_scene_in_body']) > 0: f += ['--scene_in_body', '--w_scene_in_body', str(float(b['w_scene_in_body']))]
    return f


def supported(case, flags):
    """drop B flags the case's optimizer snapshot does not know (older stages, e.g. bike v4 h0 keyframe_abc, predate
    --support_root_shift / --scene_in_body: their agent B variants failed with 'unrecognized arguments'). Returns (kept, dropped).
    with ABC_UNIFIED_METRIC=1 nothing is dropped -- config_command switches an old snapshot to the live optimizer."""
    from .common import unified
    if unified(): return list(flags), []
    src = (case.kf.parent / 'source_snapshot/optimize_frame_pose.py').read_text(); kept, dropped, i = [], [], 0
    takes = {'--w_self':1, '--w_pen': 1, '--support_root_shift': 1, '--support_far_m': 1, '--w_scene_in_body': 1, '--scene_in_body': 0}
    while i < len(flags):
        f = flags[i]; n = takes.get(f, 0); grp = flags[i:i + 1 + n]
        (kept if f"'{f}'" in src or f'"{f}"' in src else dropped).extend(grp); i += 1 + n
    return kept, dropped


def stage_bc(case, run_dir, a_npz, contacts, freeze_joints, extra, *, preserve_joints=(), preserve_weight=600., resume=False, arm_protect=None):
    """kf stage_B command + --freeze_joints + variant flags, then C from the kf's post_b_request (inherits the B command).
    arm_protect: polished free-arm joints to soft-preserve; None = the keyframe's own (case.kf/arm_protect.json, written by the main A/B/C),
    so every repair / parameter-search B/C keeps them; [] = none."""
    run_dir.mkdir(parents=True, exist_ok=True)
    if arm_protect is None:
        ap=case.kf/'arm_protect.json'
        arm_protect=read(ap)['joints'] if ap.exists() and os.environ.get('ARM_PROTECT_BC','1')!='0' else []
    preserve_joints=list(dict.fromkeys(list(preserve_joints)+[j for j in arm_protect if j not in freeze_joints]))
    if any(j not in BODY_JOINTS for j in preserve_joints):raise ValueError('preserve_joints requires named body joints')
    if not np.isfinite(preserve_weight) or not 0<=preserve_weight<=1000:raise ValueError('preserve_weight must be 0..1000')
    preservation=None;extra=list(extra)
    if preserve_joints:
        import hashlib
        preservation=dict(joints=preserve_joints,weight=float(preserve_weight),reference_npz=str(Path(a_npz).resolve()),
            reference_sha256=hashlib.sha256(Path(a_npz).read_bytes()).hexdigest(),reference='Original B input local rotations; unchanged through C')
        extra+=['--pose_reg_reference_npz',str(a_npz)]
        for joint in preserve_joints:extra+=['--joint_reg_weight',f'{joint}={preserve_weight}']
        dump(run_dir/'joint_preservation.json',preservation)
    # An empty list must also clear freezes inherited from the saved B command.
    # resume is used only by the common fit-candidate runner after checking its
    # input/contact/config receipt. A score/C failure must not repeat B.
    if resume and all((run_dir/n).exists() for n in ('stage_B.npz','stage_B.metrics.json','stage_B_command.json')):
        live = read(run_dir/'stage_B_command.json')[1] == str(LIVE)
    else:
        live = _replay(case, 'stage_B_command.json', a_npz, run_dir / 'stage_B.npz', contacts, ['--freeze_joints', ','.join(freeze_joints)] + list(extra))
    if not read(contacts).get('contacts'):
        dump(run_dir/'post_b_skipped.json',dict(reason='No operational contacts; retain collision-only B, skip post-B correction.'))
        return {'B': run_dir/'stage_B.npz'}
    req = read(case.kf / 'post_b_request.json')
    req.update(input_npz=str(run_dir / 'stage_B.npz'), contacts=str(contacts), baseline_report=str(run_dir / 'stage_B.metrics.json'),
               stage_b_command=str(run_dir / 'stage_B_command.json'), output_npz=str(run_dir / 'stage_C.npz'), output_dir=str(run_dir / 'post_b_vposer'))
    req.pop('joint_preservation',None);req.pop('free_root',None)
    if preservation:req['joint_preservation']=preservation
    dump(run_dir / 'post_b_request.json', req)
    script=ROOT/'hsi/post_b_vposer.py' if preservation or freeze_joints else case.kf.parent/'source_snapshot/post_b_vposer.py'
    if not (resume and all((run_dir/n).exists() for n in ('stage_C.npz','stage_C.metrics.json','post_b_vposer/run.json'))):
        _run(case, [sys.executable, str(script), '--request', str(run_dir / 'post_b_request.json')], run_dir / 'post_B.log', live)
    return {'B': run_dir / 'stage_B.npz', 'C': run_dir / 'stage_C.npz'}
