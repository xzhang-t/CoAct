"""Director tools: every module of the pipeline as an independently callable tool, in five categories.
The planner is always first: every other tool refuses to run on a project without a plan. Tools wrap the existing code unchanged
(motion_tools ops, keyframe_repair, motion_score, video_chain, the RUN scripts); this file only resolves the project layout,
runs the step and records outputs as artifacts.
  python -m director.tools --ws WS [--new KEY EXAMPLE] TOOL '{"hypothesis": "hypothesis_0000", ...}'      (compute node, scripts/exec.sh)
Every call gets WS/calls/NNN_TOOL/ (request.json, logs, result.json). Draft pose/motion tools run through motion_tools.call.Caller
(its own call folders under WS/motion_tools/<hypothesis>/).
"""
import hsi_paths
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from director.project import Project, ROOT, read, LOCK
from hsi.guided_motion.fixed_pose_policy import local_repair, require_redraft_allowed, repair_status, repair_queue, queue_key, diagnosis_key, repair_scope_sha256

PY = {'gvhmr': hsi_paths.python('gvhmr'), 'agent': hsi_paths.python('agent'),
}
CATEGORIES = {'planner': 'Interaction planner. Always the first step.',
              'initialization': '1. Pose / motion initialization: procedural motion draft, draft-agent re-draft of a keyframe pose.',
              'pose_refine': '2. Pose refine: VPoser fitting (optional fixed joints), A/B/C pose optimization (contact + collision), diagnosis, keyframe repair recipe.',
              'motion_generation': '3. Motion generation: Ref2VA video + GVHMR + video chain.',
              'motion_refine': '4. Motion refine: keyframe-based motion adjustment, contact anchoring + collision removal.',
              'evaluation': 'Scores: GEO/100 (collision + contact) of a motion, four-dimensional score of a pose.'}

HYP = {'type': 'string', 'description': 'hypothesis id, e.g. "hypothesis_0000"'}
CASE = {'type': 'string', 'enum': ['draft', 'video'], 'description': 'draft = draft keyframes (keyframe_abc, draft frames 1-based); video = GVHMR video chain (video frames 0-based)'}
SOURCE = {'type': 'object', 'description': 'A pose: {"keyframe": f} | {"draft": f} | {"motion": npz, "frame": f} | {"pose": npz} (draft frames, 1-based)'}
OVR = {'type': 'object', 'additionalProperties': {'type': 'string'}, 'description': 'keyframe frame (string) -> pose npz replacing it'}
MT = lambda extra: {'type': 'object', 'properties': {'hypothesis': HYP, **extra}, 'required': ['hypothesis']}


SPECS = {
    'score_poses': dict(category='evaluation',case=['draft'],description='Shared four-dimensional score for candidates of one frame: penetration, contact, VPoser deviation and batched cached VLM score. No pose edits.',
                       schema=MT({'candidates':{'type':'array','items':{'type':'object','properties':{'id':{'type':'string'},'source':SOURCE,'contacts':{'type':'string'}},'required':['id','source']}},'vlm':{'type':'boolean','default':True}})),
    'plan': dict(category='planner', case=[], description='Run the interaction planner (selected workflow agent) on the example: scene observations, interaction modes '
                 '(= hypotheses), contact assignments, phase plan. Writes planner/interaction_plan.json + PLAN.md. Refuses if a plan exists (use a new key).',
                 schema={'type': 'object', 'properties': {}}),
    'check_plan': dict(category='planner', case=['draft'], description='Inspect the shared author + numerical plan check automatically run after draft measurements, before visual review and first fit. '
                      'Returns reject, not_rejected (not a quality/feasibility pass), or pending, with the author declaration and matching raw measurements. '
                      'No model call or new threshold. Read-only for the hypothesis, including rejected branches; missing historical checks remain pending.', schema=MT({})),
    'replan_hypothesis': dict(category='planner', case=['draft'], description='Return the saved rejection evidence to the planner once for an original rejected hypothesis. '
                             'All other plans and previous replacements are supplied to avoid duplicates. The planner may abandon if no supported distinct alternative remains. '
                             'Retains the rejected branch, drafts one separate replacement and runs the normal first-fit/repair path. A replacement cannot replan again; retries reuse the saved response. '
                             'New draft_motion runs this automatically. Use this tool to resume its recorded work.', schema=MT({})),
    'draft_motion': dict(category='initialization', case=['draft'], description='Procedural motion draft for every hypothesis of the plan: scene completion, '
                         'draft agent authoring, procedural IK draft + draft video, verification, keyframe selection, first VPoser fit, keyframe renders. '
                         'Target-to-surface failures first receive local completion/grounding and pose realization; unresolved dependencies retain the draft without whole-motion retry or best-effort fit. '
                         'Recorded insufficient-scene-evidence exceptions permit unchanged off-surface targets and normal continuation, with surface uncertainty reported; other checks remain active. '
                         'Fixed-contact pose failures retain the draft and automatically enter A/B/C + affected-keyframe repair; unresolved errors remain reported. '
                         'The shared check_plan rejects corroborated author-declared infeasibility, then returns the evidence to the planner for at most one distinct replacement or abandonment. '
                         'Refuses if drafts exist.', schema={'type': 'object', 'properties': {}}),
    'repair_draft': dict(category='initialization',case=['draft'],description='Resume a retained draft local execution/content repair. Reuses saved motion source and completed stages; no whole-motion author attempt. Use for bake, render, video, verifier or author execution failures and unresolved local controls.',schema=MT({})),
    'redraft_hypothesis': dict(category='initialization', case=['draft'], description='Re-author ONE hypothesis only when next_action=redraft_strategy and whole_draft_retry_allowed=true after local repair and an independent strategy-conflict review. '
                               'Failed/best_effort status or an execution crash alone does not authorize it. Use repair_draft for stage/control failures. Fixed-contact pose errors alone are REFUSED: repair the poses first. '
                               'Unresolved target-to-surface errors are also REFUSED: inspect surface_repairs and fix the local geometry/grounding dependency. '
                               'Also REFUSED for a draft that passed: a later-stage failure (A/B/C, video) never redrafts the whole motion; repair the single keyframe (keyframe_repair / redraft_keyframe) instead. Same plan; every earlier failure (verification findings, limb drift / contact conflicts, '
                               'crashes) goes to the draft agent; the old draft and its first fit move to failed_draft_attempts/ (numbering continues), '
                               'stale contacts / stageabc / video-chain folders are moved aside and the auto-repairs of the old keyframes are dropped. '
                               'Then author -> bake -> video -> verify up to "attempts" times (default 2); on pass the first VPoser fit + keyframe renders '
                               'run, so abc_keyframes etc. work as after draft_motion. If nothing passes and no other hypothesis passed / holds '
                               'best_effort, the best attempt (incl. the old draft) is fitted as best_effort. "hint" adds a request for the author.',
                               schema=MT({'attempts': {'type': 'integer', 'default': 2}, 'hint': {'type': 'string'}})),
    'redraft_keyframe': dict(category='initialization', case=['draft', 'video'], description='The draft agent re-drafts ONE pose from its diagnosis and '
                             'renders. draft case: ANY draft frame - at a non-keyframe the nearest keyframe supplies the A/B/C setup, the pose is '
                             '"source" (default the draft at that frame) and the contacts are the keyframe '
                             'contacts active at the frame. video case: keyframes only. '
                             'renders (author proposal -> FK/IK -> VPoser fit -> one A/B/C pass). The VPoser fit is always applied; keep_joints chooses the '
                             'input local rotations restored after it (joint names or @left_leg @right_leg @left_arm @right_arm @spine @head), '
                             'default = none; keep_root=false by default. modified_joints never implies keep or freeze. Only use explicit keeps after '
                             'a substantial numerical fit regression and a plan-supported source rotation; no routine initial VLM review. Draft candidates use the shared four-dimensional score; '
                             'joint movement remains diagnostic. optimize=false skips A/B/C. '
                             'Scoring uses the same common tool. "hint" passes a request to the agent.',
                             schema=MT({'frame': {'type': 'integer'}, 'case': CASE, 'hint': {'type': 'string'}, 'keep_joints': {'type': 'array', 'items': {'type': 'string'}, 'default': []}, 'keep_root': {'type': 'boolean', 'default': False}, 'source': SOURCE, 'optimize': {'type': 'boolean', 'default': True}})),
    'context_photos': dict(category='initialization', case=['draft'], description='Target-repair evidence: other real ScanNet++ DSLR photos that see the given contact targets '
                           '(COLMAP pose + occlusion test, bursts deduplicated; hsi/context_views.py), with the targets projected as labelled marks. '
                           'Geometry only, no model call, no edits. Use before moving / grounding a target or when the main image crops or hides the contact area '
                           '(local completion/grounding inside draft_motion and keyframe_repair already attach these photos automatically). '
                           'Default targets: every scene contact of the representative keyframes; "points" adds world xyz points (marked P0, P1, ...).',
                           schema=MT({'frames': {'type': 'array', 'items': {'type': 'integer'}}, 'contact_ids': {'type': 'array', 'items': {'type': 'string'}},
                                      'points': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}}, 'mark': {'type': 'boolean', 'default': True}})),
    'vposer_fit': dict(category='pose_refine', case=['draft'], description='VPoser fit of a pose with optional fixed joints (motion_tools.vposer_fit).',
                       schema=MT({'source': SOURCE, 'keep_joints': {'type': 'array', 'items': {'type': 'string'}, 'default': []}, 'keep_root': {'type': 'boolean', 'default': False}, 'reuse_fit': {'type':'string'}})),
    'abc_optimize': dict(category='pose_refine', case=['draft'], description='A/B/C pose optimization (contact + collision) of one pose at any frame, replaying '
                         'the nearest draft keyframe\'s A/B/C commands (motion_tools.abc_optimize: collision-first A, B with freeze_joints / w_pen / '
                         'support_root_shift_m / w_scene_in_body, C VPoser).', schema=MT({'source': SOURCE, 'stages': {'type': 'string'}, 'freeze_joints': {'type': 'array', 'items': {'type': 'string'}},
                         'w_pen': {'type': 'number'}, 'support_root_shift_m': {'type': 'number'}, 'w_scene_in_body': {'type': 'number'}, 'contacts': {'type': 'string'},
                         'preserve_joints': {'type':'array','items':{'type':'string'}}, 'preserve_weight': {'type':'number','minimum':0,'maximum':1000},
                         'w_self': {'type':'number','minimum':0,'maximum':0.05},
                         'drop_contacts': {'type': 'array', 'items': {'type': 'string'}}, 'contact_revisions': {'type': 'array', 'items': {'type': 'object'}}})),
    'abc_keyframes': dict(category='pose_refine', case=['draft'], description='A/B/C of ALL draft keyframes of a hypothesis with the current settings: '
                          'full-mesh crop -> contact labels -> A/B/C -> optimized keyframe renders (the video input); then the keyframe_repair gate on EVERY keyframe and, '
                          'unless auto_repair=false, keyframe_repair of every failing keyframe (in parallel); the repaired poses become the final keyframes '
                          'of the hypothesis. fresh_optimization=true preserves the draft and recomputes first fit and A/B/C with current tools.',
                          schema=MT({'case': {'type': 'string', 'enum': ['draft']}, 'auto_repair': {'type': 'boolean', 'default': True}, 'fresh_optimization': {'type':'boolean','default':False}, 'search_mode': {'type':'string','enum':['efficient','high'],'description':'Draft repair search: efficient defaults to batches of at least two parallel parameter groups; high retains exhaustive presets.'}})),
    'diagnose_pose': dict(category='pose_refine', case=['draft'], description='Diagnosis of one pose (penetration per part, contact errors, VPoser deviation, '
                          'gate failures); render=true adds an evidence sheet.', schema=MT({'source': SOURCE, 'render': {'type': 'boolean'}})),
    'keyframe_repair': dict(category='pose_refine', case=['draft', 'video'], description='Full repair recipe for one pose (draft case: any frame, as redraft_keyframe; '
                            'video: keyframes). Draft uses bounded A/B/C choices and the common score, then at most one '
                            'keyframe re-authoring attempt. Video retains its historical recipe. Returns repaired.npz and contacts.',
                            schema=MT({'frame': {'type': 'integer'}, 'case': CASE, 'source': SOURCE, 'search_mode': {'type':'string','enum':['efficient','high'],'description':'Default efficient: >=2 parallel parameter groups per batch; high: exhaustive presets.'}})),
    'video_gvhmr': dict(category='motion_generation', case=['video'], description='Video + GVHMR motion of a hypothesis (retry_new_view=true: reject the current video, next distinct ranked camera + seed+1): optimized keyframe renders (if missing) '
                        '-> video keyframe selection (<= 8 of the draft keyframes, keyframe_selection_v2.json; A/B/C keeps all) '
                        '-> automatic view selection before the first video (view_select.sh: view rules, least blank wall; the chosen camera re-renders the keyframes, reference renders kept in keyframe_renders/reference_view; VIDEO_VIEW_SELECT=0 = reference camera) '
                        '-> Ref2VA prompt + video (H3 server) -> GVHMR Astra flow + keyframe calibration -> video chain (VLM contact review, aligned keyframes, '
                        'keyframe A/B/C, motion fit with contact anchoring + collision removal, scores). Hours; fully automatic. Plan contact locks: a video that '
                        'grossly violates a fixed or forbidden plan contact (check_plan_locks: e.g. the standing-pedaling hypothesis sits on the saddle) is reported '
                        '(plan_lock_check) and fixed by the refine, not regenerated (env LOCK_REGEN=N re-enables up to N new seeds).', schema=MT({'retry_new_view': {'type': 'boolean', 'default': False}, 'stop_after': {'type': 'string', 'enum': ['gvhmr'], 'description': 'stop after GVHMR + keyframe calibration (no video chain)'}})),
    'keyframe_adjust': dict(category='motion_refine', case=['video'], description='Keyframe-based motion adjustment of a video chain: corrections from the '
                            'GVHMR motion to the keyframe poses at each keyframe, cross-faded (cosine, 8 frames) so every keyframe is reproduced exactly; no collision '
                            'step. keyframe_overrides (video frame -> pose, e.g. repaired.npz) and keyframe_contacts replace single keyframes.',
                            schema=MT({'case': {'type': 'string', 'enum': ['video']}, 'chain': {'type': 'string'}, 'keyframe_overrides': OVR,
                                       'keyframe_contacts': {'type': 'object', 'additionalProperties': {'type': 'string'}}})),
    'anchor_collision': dict(category='motion_refine', case=['video'], description='Contact anchoring + collision removal of a keyframe_adjust output '
                             '(root + body pose, keyframes pinned, smooth corrections). Returns the refined motion and its scores.',
                             schema={'type': 'object', 'properties': {'hypothesis': HYP, 'case': {'type': 'string', 'enum': ['video']}, 'motion': {'type': 'string'}}, 'required': ['hypothesis', 'motion']}),
    'score_motion': dict(category='evaluation', case=['video'], description='GEO/100 (50*(1 - share of frames > 2 cm) + contact%/2) with its collision and '
                         'contact parts, for every motion of the chain the given motion lies in (gvhmr / fit / refined).',
                         schema={'type': 'object', 'properties': {'hypothesis': HYP, 'case': {'type': 'string', 'enum': ['video']}, 'motion': {'type': 'string'}}, 'required': ['hypothesis', 'motion']}),
}



def sync_render_inputs(H, V, keep):
    """view selection / a view
    retry renders the keyframes (WITH the repair overrides) into <key>_view*; the director copied only those images back, so
    <hyp>/optimized_render_inputs kept the poses of the first keyframe render (before the auto repairs) and the GVHMR keyframe calib
    (run_gvhmr.sh calib_hyp/initial) and the video chain's draft-pose candidate read stale poses. The pose inputs of the rendered view
    replace them; the old ones move to <keep>/optimized_render_inputs."""
    VI = V.parent / 'optimized_render_inputs'; HI = H / 'optimized_render_inputs'
    if not VI.is_dir(): raise RuntimeError(f'view renders without pose inputs: {VI}')
    if HI.exists():
        if (keep / 'optimized_render_inputs').exists(): shutil.rmtree(HI)
        else: shutil.move(str(HI), str(keep / 'optimized_render_inputs'))
    shutil.copytree(VI, HI)
    print('RENDER_INPUTS_SYNCED', HI, '<-', VI, flush=True)

class Caller:
    def __init__(self, ws):
        self.P = Project(ws); (self.P.ws / 'calls').mkdir(exist_ok=True); self._mt = {}

    def env(self, **k):
        e = dict(os.environ, HF_HOME=hsi_paths.HF_HOME, PYTHONDONTWRITEBYTECODE='1', WORKFLOW_AGENT=self.P.s.get('workflow_agent') or os.environ.get('WORKFLOW_AGENT', 'opus'), **k)
        e['RENDER_PROJECT'] = str(self.P.f)
        from hsi.keyframe_repair.search_policy import resolve
        e['ABC_SEARCH_MODE']=resolve(k.get('ABC_SEARCH_MODE'),self.P.s.get('search_mode'))
        choice=self.P.s.get('director_agent') or {}
        if choice.get('agent')==e['WORKFLOW_AGENT']:
            model_key,effort_key=('OPUS_MODEL','OPUS_EFFORT') if choice['agent']=='opus' else ('CODEX_MODEL','CODEX_REASONING_EFFORT')
            if choice.get('model'):e[model_key]=choice['model']
            if choice.get('effort'):e[effort_key]=choice['effort']
        if not e.get('CLAUDE_CLI_PATH'):   # Opus 5.5 needs the installed CLI; the agent SDK's bundled one (2.1.150) is refused
            cli = sorted(Path.home().glob('.nvm/versions/node/*/bin/claude'))
            if cli: e['CLAUDE_CLI_PATH'] = str(cli[-1])
        e.pop('ANTHROPIC_API_KEY', None); return e

    def sh(self, cmd, log, cwd=ROOT, **env):
        started=time.time()
        with open(log, 'a') as f:
            f.write(f'$ {cmd if isinstance(cmd, str) else " ".join(map(str, cmd))}\n'); f.flush()
            r = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd, env=self.env(**env), stdout=f, stderr=subprocess.STDOUT, executable='/bin/bash' if isinstance(cmd, str) else None)
        with Path(str(log)+'.execution.jsonl').open('a') as f:
            f.write(json.dumps(dict(command=cmd,returncode=r.returncode,seconds=round(time.time()-started,3)))+'\n')
        if r.returncode: raise RuntimeError(f'exit {r.returncode}; tail of {log}:\n' + ''.join(Path(log).read_text().splitlines(True)[-20:]))

    def __call__(self, tool, args):
        if tool not in SPECS: raise ValueError(f'unknown tool {tool}; tools: {list(SPECS)}')
        n = len(list((self.P.ws / 'calls').iterdir())) + 1
        while True:
            d = self.P.ws / 'calls' / f'{n:03d}_{tool}'
            try:d.mkdir(parents=True);break
            except FileExistsError:n+=1
        (d / 'request.json').write_text(json.dumps(dict(tool=tool, args=args), indent=1)); t0 = time.time()
        try:
            from director.scope import require_allowed
            require_allowed(self.P,tool,args)
            if tool != 'plan' and not self.P.planned(): raise RuntimeError('no plan yet: the planner is always the first step (call plan)')
            case = args.get('case') or (SPECS[tool]['case'][0] if SPECS[tool]['case'] else None)
            if SPECS[tool]['case'] and case not in SPECS[tool]['case']: raise ValueError(f"{tool} supports case {SPECS[tool]['case']}, not {case}")
            if args.get('hypothesis') and args['hypothesis'] not in self.P.hypotheses(): raise ValueError(f"unknown hypothesis {args['hypothesis']}: {self.P.hypotheses()}")
            if args.get('hypothesis') and tool not in ('check_plan', 'replan_hypothesis', 'diagnose_pose', 'score_poses', 'score_motion'):
                from hsi.guided_motion.fixed_pose_policy import require_not_rejected
                verdict = self.P.hyp(args['hypothesis']) / 'validation.json'
                if verdict.exists(): require_not_rejected(read(verdict))
            res = getattr(self, 't_' + tool)(args, d)
        except Exception as e: res = dict(error=f'{type(e).__name__}: {e}')
        res.update(call_dir=str(d), seconds=round(time.time() - t0)); (d / 'result.json').write_text(json.dumps(res, indent=1, default=str)); return res

    def t_check_plan(self, a, d):
        # The verifier already ran the tool on the actual draft measurements.
        # Expose that exact result; never reclassify a historical draft here.
        path = self.P.hyp(a['hypothesis']) / 'validation.json'
        validation = read(path) if path.exists() else {}
        report = validation.get('plan_check') or dict(decision='pending',
            reason='No saved check_plan result. New draft verification runs it automatically; historical validations are unchanged.')
        dest = d / 'plan_check.json'
        dest.write_text(json.dumps(report, indent=2))
        return dict(report, report_path=str(dest), validation_path=str(path), recorded_next_action=validation.get('next_action'))

    # ---- motion_tools (draft cases) -------------------------------------------------------------------------------------------
    def mt(self, hid, a, tool, d):
        from motion_tools.call import Caller as MC, make_session
        if hid not in self._mt:
            st = self.P.stage(hid)
            if not (st / 'optimization').exists(): raise RuntimeError(f'{hid}: no draft keyframe A/B/C yet (abc_keyframes case=draft)')
            self._mt[hid] = MC(make_session(st, self.P.ws / 'motion_tools' / hid))
        res = self._mt[hid](tool, {k: v for k, v in a.items() if k not in ('hypothesis', 'case', '_tool')})
        (d / 'motion_tools_call.txt').write_text(res.get('call_dir', '')); return res

    def t_vposer_fit(self, a, d):
        r = self.mt(a['hypothesis'], a, 'vposer_fit', d)
        if r.get('pose'): r['artifact'] = self.P.add('pose', r['pose'], 'vposer_fit', d, hypothesis=a['hypothesis'], case='draft', frame=r.get('frame'))
        return r

    def t_abc_optimize(self, a, d):
        r = self.mt(a['hypothesis'], a, 'abc_optimize', d)
        if r.get('pose'): r['artifact'] = self.P.add('pose', r['pose'], 'abc_optimize', d, hypothesis=a['hypothesis'], case='draft', frame=r.get('frame'))
        return r

    def t_diagnose_pose(self, a, d): return self.mt(a['hypothesis'], a, 'diagnose_pose', d)
    def t_score_poses(self, a, d): return self.mt(a['hypothesis'], a, 'score_poses', d)

    def default_overrides(self, h):
        """keyframes auto-repaired by abc_keyframes (gate failed, repair returned a pose) -> {frame: pose}."""
        return dict((self.P.s.get('auto_repairs') or {}).get(h) or {})

    def fixed_pose_route(self, h):
        p = self.P.hyp(h) / 'validation.json'
        v = read(p) if p.exists() else {}
        return v if local_repair(v) else None

    def require_surface_ready(self, h):
        from hsi.guided_motion.surface_repair_policy import require_fit_allowed
        p = self.P.hyp(h) / 'validation.json'
        if p.exists(): require_fit_allowed(read(p))

    def ensure_fixed_pose_repairs(self, h, d, resume_errors=False):
        """One automatic A/B/C + affected-pose repair pass per reviewed draft.
        The saved unresolved result is retained; failure never escalates to redraft.
        """
        v = self.fixed_pose_route(h)
        if not v: return None
        sha = repair_queue(v)['draft_sha256']; key = queue_key(v)
        old = (self.P.s.get(key) or {}).get(h) or {}
        scope=repair_scope_sha256(v)
        matched=old.get('repair_scope_sha256')==scope
        # Legacy saved passes remain reusable unless the current reviewed draft
        # explicitly adds collision work that they never checked.
        if not old.get('repair_scope_sha256') and not (repair_queue(v).get('scene_collision') or {}).get('frames'): matched=True
        if old.get('draft_sha256') == sha and old.get('attempted') and matched and (not (old.get('error') or old.get('technical_incomplete')) or not resume_errors): return old
        rd = d / key; rd.mkdir(exist_ok=True)
        try:
            result = self.t_abc_keyframes(dict(hypothesis=h, case='draft', auto_repair=True, _reuse_stage=True), rd)
            return result[key]
        except Exception as e:
            result = repair_status(repair_queue(v)['frames'], {}, {}, v)
            error=str(e); error=error if len(error)<=1000 else error[:300]+'\n...\n'+error[-650:]
            result.update(draft_sha256=sha, repair_scope_sha256=scope, attempted=True, error=error, call_dir=str(rd))
            with LOCK:self.P.s.setdefault(key, {})[h] = result; self.P.save()
            (rd / (key + '_status.json')).write_text(json.dumps(result, indent=1))
            return result

    # ---- planner / initialization ---------------------------------------------------------------------------------------------
    def t_plan(self, a, d):
        if self.P.planned(): raise RuntimeError(f'{self.P.plan} exists; a new plan needs a new project key')
        out = self.P.run / self.P.s['key']
        self.sh(f"source scripts/set_cuda.sh >/dev/null 2>&1; {PY['agent']} -u hsi/guided_motion/plan_batch.py {out} {self.P.s['example']}", d / 'plan.log')
        if not self.P.planned(): raise RuntimeError(f'planner wrote no {self.P.plan}; see {d}/plan.log and {self.P.example_dir}/logs/planner.log')
        return dict(plan=str(self.P.plan), plan_md=str(self.P.example_dir / 'planner/PLAN.md'), brief=self.P.brief(plan_chars=3000))

    def t_replan_hypothesis(self, a, d):
        h=a['hypothesis']
        cmd=[PY['agent'],'-u','hsi/guided_motion/run.py','--output-dir',str(self.P.run/self.P.s['key']),
             '--example',self.P.s['example'],'--hypothesis',h,'--replan']
        import shlex
        self.sh('source scripts/set_cuda.sh >/dev/null 2>&1; '+' '.join(map(shlex.quote,cmd)),d/'replan.log')
        from hsi.interaction_planner.replan import report
        rp=report(self.P.hyp(h))
        child=rp.get('replacement_hypothesis') if (rp or {}).get('status')=='replacement_planned' else None
        if child:
            outcome=read(self.P.hyp(child)/'outcome.json')
            if outcome.get('status') in ('completed_first_fit','draft_passed','draft_pose_repair_pending','draft_best_effort') and not outcome.get('first_fit_error'):   # the first fit is the optimization stage's first step
                if self.fixed_pose_route(child):self.ensure_fixed_pose_repairs(child,d)
                elif self.P.s.get('stop_after')=='optimized_keyframes':self.t_abc_keyframes(dict(hypothesis=child,case='draft',auto_repair=True),d)
        return dict(plan_replan=rp,hypothesis_state=self.P.hyp_state(h),
                    replacement_state=self.P.hyp_state(child) if child else None)

    def t_draft_motion(self, a, d):
        if any((self.P.hyp(h)/'outcome.json').exists() or (self.P.hyp(h)/'authoring').exists() or self.P.hyp_state(h)['draft'] for h in self.P.hypotheses()):
            raise RuntimeError('Draft work already exists; use repair_draft to resume saved source/stages. A new independent draft needs a new project key.')
        self.sh(f"source scripts/set_cuda.sh >/dev/null 2>&1; {PY['agent']} -u hsi/guided_motion/run.py --output-dir {self.P.run / self.P.s['key']}", d / 'draft.log')
        hs = {h: self.P.hyp_state(h) for h in self.P.hypotheses()}
        def finish_hypothesis(item):
            h,s=item
            if s['draft']: self.P.add('draft', self.P.hyp(h) / 'draft' / self.P.s['example'] / 'planned_motion.npz', 'draft_motion', d, hypothesis=h, case='draft')
            outcome = read(self.P.hyp(h) / 'outcome.json') if (self.P.hyp(h) / 'outcome.json').exists() else {}
            if outcome.get('status') in ('completed_first_fit','draft_passed','draft_pose_repair_pending','draft_best_effort') and not outcome.get('first_fit_error') and (self.fixed_pose_route(h) or self.P.s.get('stop_after')=='optimized_keyframes'):
                rd = d / h; rd.mkdir(exist_ok=True)
                if self.fixed_pose_route(h): self.ensure_fixed_pose_repairs(h, rd)
                else: self.t_abc_keyframes(dict(hypothesis=h,case='draft',auto_repair=True),rd)
        # one hypothesis' optimization error is recorded, the others continue
        errors={}
        def guarded(item):
            try:finish_hypothesis(item)
            except Exception as e:errors[item[0]]=str(e)[-1500:]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max(1,min(len(hs),int(os.environ.get('HYPOTHESIS_PARALLEL','3'))))) as pool:
            list(pool.map(guarded,hs.items()))
        return dict(hypotheses={h: self.P.hyp_state(h) for h in hs},**({'optimization_errors':errors} if errors else {}))

    def t_redraft_hypothesis(self, a, d):
        # re-author one hypothesis (guided_motion/run.py --redraft)
        h = a['hypothesis']; H = self.P.hyp(h); n = max(1, min(2, int(a.get('attempts', 2))))   # attempts <= 2
        # a whole-hypothesis redraft is allowed ONLY when the draft itself failed (outcome failed / draft_failed, verification failed, or
        # best_effort). A draft that passed is never re-authored because A/B/C or the video failed: those stages fall back, a bad
        # keyframe gets keyframe_repair / redraft_keyframe. A passed draft whose first fit crashed (draft_passed + first_fit_error) gets the
        # fit rerun here instead.
        dc = self.P.hyp_state(h).get('draft_check') or {}; o0 = read(H / 'outcome.json') if (H / 'outcome.json').exists() else {}
        if o0.get('status') in ('draft_passed', 'draft_pose_repair_pending') and o0.get('first_fit_error'):
            self.sh(f"source scripts/set_cuda.sh >/dev/null 2>&1; {PY['agent']} -u hsi/guided_motion/run.py --output-dir {self.P.run / self.P.s['key']} --example {self.P.s['example']} --hypothesis {h} --first-fit", d / 'first_fit.log')
            o = read(H / 'outcome.json')
            fixed_result = self.ensure_fixed_pose_repairs(h, d) if not o.get('first_fit_error') else None
            # a rerun fit (or its draft-pose fallback) continues into A/B/C + gate + repair like draft_motion does
            if o.get('status')=='completed_first_fit' and not fixed_result and self.P.s.get('stop_after')=='optimized_keyframes':
                self.t_abc_keyframes(dict(hypothesis=h,case='draft',auto_repair=True),d)
            return dict(status=o.get('status'), first_fit_rerun=True, note='the draft was retained; only its first fit was rerun (no whole-motion redraft)', **{queue_key(fixed_result or {}):fixed_result}, hypothesis_state=self.P.hyp_state(h))
        if (H / 'validation.json').exists():require_redraft_allowed(read(H / 'validation.json'))
        draft_bad = dc.get('outcome') in ('failed', 'draft_failed', 'planner_failed') or dc.get('verification_passed') is False or dc.get('best_effort')
        if not draft_bad:
            raise RuntimeError(f'{h}: the draft passed verification (outcome {dc.get("outcome")}); a later-stage failure is not a reason to redraft the whole motion. '
                               'Continue with the existing draft: abc_keyframes falls back per keyframe, keyframe_repair / redraft_keyframe fix ONE keyframe.')
        # (roman overnight: 4 redrafts, each one moving A/B/C / contacts / video aside): at most REDRAFT_CAP (default 2) per hypothesis
        done = (self.P.s.get('redrafts') or {}).get(h, 0); cap = int(os.environ.get('REDRAFT_CAP', '2'))
        if done >= cap: raise RuntimeError(f'{h}: redraft cap reached ({done}/{cap}); continue with the existing draft (abc_keyframes, keyframe_repair) instead of redrafting')
        self.P.s.setdefault('redrafts', {})[h] = done + 1; self.P.save()
        cmd = [PY['agent'], '-u', 'hsi/guided_motion/run.py', '--output-dir', str(self.P.run / self.P.s['key']), '--example', self.P.s['example'],
               '--hypothesis', h, '--redraft', '--attempts', str(n)] + (['--hint', a['hint']] if a.get('hint') else [])
        import shlex; self.sh('source scripts/set_cuda.sh >/dev/null 2>&1; ' + ' '.join(map(shlex.quote, cmd)), d / 'redraft.log')   # as draft_motion
        o = read(H / 'outcome.json')
        if (self.P.s.get('auto_repairs') or {}).pop(h, None) is not None: self.P.save()   # repairs of the old draft's keyframes are stale
        if (self.P.s.get('auto_repair_contacts') or {}).pop(h, None) is not None: self.P.save()
        v = read(H / 'validation.json') if (H / 'validation.json').exists() else {}
        out = dict(status=o.get('status'), best_effort=o.get('best_effort', False), attempts=o.get('attempts'), passed_attempt=o.get('passed_attempt'),
                   verification=dict(passed=v.get('passed'), attempt=v.get('attempt'), failed_checks=[k for k, x in (v.get('numerical_checks') or {}).items() if not x],
                                     summary=(v.get('visual') or {}).get('summary'), contact_conflicts=v.get('contact_conflicts')),
                   archived_previous=o.get('archived_previous'), moved_aside=o.get('moved_aside'), outcome=str(H / 'outcome.json'), hypothesis_state=self.P.hyp_state(h))
        if out['hypothesis_state']['draft']:
            out['artifact'] = self.P.add('draft', H / 'draft' / self.P.s['example'] / 'planned_motion.npz', 'redraft_hypothesis', d, hypothesis=h, case='draft',
                                         status=o.get('status'), best_effort=o.get('best_effort', False), attempts=o.get('attempts'))
        return out

    def t_context_photos(self, a, d):
        from hsi.context_views import for_hypothesis
        return for_hypothesis(self.P.hyp(a['hypothesis']), d / 'photos', a.get('frames'), a.get('contact_ids'), a.get('points'), a.get('mark', True))

    def t_repair_draft(self, a, d):
        h=a['hypothesis']
        cmd=[PY['agent'],'-u','hsi/guided_motion/run.py','--output-dir',str(self.P.run/self.P.s['key']),
             '--example',self.P.s['example'],'--hypothesis',h,'--repair-draft']
        import shlex
        self.sh('source scripts/set_cuda.sh >/dev/null 2>&1; '+' '.join(map(shlex.quote,cmd)),d/'local_draft_repair.log')
        o=read(self.P.hyp(h)/'outcome.json')
        from hsi.interaction_planner.replan import report
        if o.get('status')=='plan_rejected' and report(self.P.hyp(h)):
            return self.t_replan_hypothesis(a,d)
        repairs=self.ensure_fixed_pose_repairs(h,d,resume_errors=True) if o.get('status') in ('completed_first_fit','draft_passed','draft_pose_repair_pending','draft_best_effort') else None
        return dict(outcome=o,local_repair=repairs,hypothesis_state=self.P.hyp_state(h),whole_motion_author_calls=0)

    def repair_target(self, a):
        if a.get('case', 'draft') == 'video':
            ch = Path(a.get('chain') or self.P.chain(a['hypothesis']))
            if not (ch / 'abc').exists(): raise RuntimeError(f'{ch}: no video keyframe A/B/C')
            return ch
        return self.P.stage(a['hypothesis'])

    def t_redraft_keyframe(self, a, d):
        x = (['--hint', a['hint']] if a.get('hint') else []) + (['--keep-joints', ','.join(a['keep_joints'])] if a.get('keep_joints') else []) + \
            (['--keep-root'] if a.get('keep_root', False) else []) + \
            (['--source', json.dumps(a['source'])] if a.get('source') else []) + ([] if a.get('optimize', True) else ['--no-optimize'])
        self.sh(['bash', 'hsi/keyframe_repair/run.sh', str(self.repair_target(a)), str(a['frame']), str(d / 'redraft'), '--author-only', *x], d / 'redraft.log')
        s = read(d / 'redraft/summary.json'); f = lambda k: (s.get(k) or {}).get('failures')
        out = dict(pose=s['pose'], chosen=s['chosen'], reason=s['reason'], kept_joints=s['kept_joints'], author_modified_joints=s['author_modified_joints'],
                   failures_before=f('diagnosis_before'), failures_redraft=f('diagnosis_redraft'), failures_optimized=f('diagnosis_optimized'),
                   key_joint_move_cm=s.get('key_joint_move_cm'), key_joint_rot_deg=s.get('key_joint_rot_deg'), root_move=s.get('root_move'),
                   redraft_pose=s['natural'], optimized_pose=s.get('optimized'), summary=str(d / 'redraft/summary.json'))
        numeric=Path(s['natural']).parent/'naturalize/fit_regression.json'
        if numeric.exists():
            from hsi.vposer_fit_diagnostics import summary as fit_summary
            out['fit_regression']=dict(fit_summary(read(numeric)),report=str(numeric))
        out['artifact'] = self.P.add('pose', s['pose'], 'redraft_keyframe', d, hypothesis=a['hypothesis'], case=a.get('case', 'draft'), frame=a['frame'], chosen=s['chosen']); return out

    # ---- pose refine ----------------------------------------------------------------------------------------------------------
    def t_keyframe_repair(self, a, d):
        from hsi.keyframe_repair.search_policy import resolve
        mode = resolve(a.get('search_mode'), self.P.s.get('search_mode'))
        # with ABC_UNIFIED_METRIC=1 the repair first runs the bounded A/B/C parameter search (keyframe_repair/param_search.py,
        # abc_config.json); off by default
        ps = ['--param-search'] if __import__('os').environ.get('ABC_UNIFIED_METRIC', '1') == '1' and not a.get('source') else []
        rv = []   # score_poses is the ONLY VLM; the separate naturalness VLM (naturalness.check / agents.natural_check) is retired; the gate's score_poses result is reused through the shared pose_score_cache
        self.sh(['bash', 'hsi/keyframe_repair/run.sh', str(self.repair_target(a)), str(a['frame']), str(d / 'repair'), '--search-mode', mode] + (['--source', json.dumps(a['source'])] if a.get('source') else []) + (['--reuse-from', str(a['reuse_from'])] if a.get('reuse_from') else []) + ps + rv, d / 'repair.log')
        s = read(d / 'repair/summary.json'); ch = s.get('chosen') or {}
        out = dict(status=s['status'], search_mode=mode, chosen=ch.get('id'), failures_before=s.get('selected_before', {}).get('failures'), failures_after=ch.get('failures'),
                   pose=str(d / 'repair/repaired.npz') if (d / 'repair/repaired.npz').exists() else None, contacts=ch.get('contacts'), report=str(d / 'repair/report.md'))
        if out['pose'] and out['status'] in ('best_effort','failed_best_effort','kept_original'):
            out.update(status='best_effort',execution_status='completed',quality_passed=False,continue_pipeline=True,
                       remaining_issues=s.get('remaining_issues') or ch.get('failures') or [])
        elif out['status'] in ('repaired','repaired_params','pass_no_repair'):
            out.update(execution_status='completed',quality_passed=s.get('quality_passed',True),continue_pipeline=True)
        if s['status'] in ('needs_score_retry','needs_fit_candidate_retry','needs_search_retry'):
            out['error']=s.get('error') or 'Fit candidate decision/comparison incomplete; resume local work only'
        out['fixed_contacts'] = s.get('fixed_contacts') or (s.get('diagnosis') or {}).get('fixed_contacts')
        out['contact_pose_contacts'] = s.get('contact_pose_contacts') or (s.get('diagnosis') or {}).get('contact_pose_contacts')
        from hsi.vposer_fit_diagnostics import summary as fit_summary
        reports={p.parent.parent.name:dict(fit_summary(read(p)),report=str(p))
                 for p in (d/'repair').glob('attempt_*/naturalize/fit_regression.json')}
        if reports:out['fit_regressions']=reports
        choices={p.parents[1].name:dict(report=str(p),decision=read(p).get('decision'),
                    candidates=read(p).get('candidates')) for p in (d/'repair').glob('attempt_*/fit_candidates/prepared.json')}
        if choices:out['fit_candidates']=choices
        if out['pose']: out['artifact'] = self.P.add('pose', out['pose'], 'keyframe_repair', d, hypothesis=a['hypothesis'], case=a.get('case', 'draft'), frame=a['frame'], contacts=out['contacts'])
        return out

    def reset_optimization(self, h, d):
        """Explicit public-tool restart: preserve draft, archive derived outputs."""
        import hashlib
        branch=self.P.hyp(h);draft=branch/'draft'/self.P.s['example']/'planned_motion.npz'
        before=hashlib.sha256(draft.read_bytes()).hexdigest()
        history=d/'previous_optimization';history.mkdir(parents=True,exist_ok=False)
        moved={}
        paths=[('stageabc',self.P.stage(h))]+[(name,branch/name) for name in
            ('vposer_fit','a','initial_pose','case.json','first_fit_status.json','pose_render_entries.json','keyframe_renders')]
        for name,path in paths:
            if path.exists():
                # Run outputs and the Director workspace can be on different mounts.
                shutil.move(str(path), str(history/name));moved[str(path)]=str(history/name)
        old={}
        for name in ('auto_repairs','auto_repair_contacts','abc_keyframe_passes','contact_pose_repairs','fixed_pose_repairs'):
            if h in (self.P.s.get(name) or {}):old[name]=self.P.s[name].pop(h)
        self.P.save()
        (history/'provenance.json').write_text(json.dumps(dict(draft=str(draft),draft_sha256=before,moved=moved,old_state=old),indent=2))
        self.sh([PY['agent'],'-u',str(ROOT/'hsi/guided_motion/run.py'),'--output-dir',str(self.P.run/self.P.s['key']),
                 '--example',self.P.s['example'],'--hypothesis',h,'--first-fit'],d/'first_fit.log')
        if hashlib.sha256(draft.read_bytes()).hexdigest()!=before:raise RuntimeError('Draft changed during optimization-only restart')
        result=read(branch/'outcome.json')
        if result.get('status')!='completed_first_fit':raise RuntimeError('Fresh first fit incomplete; resume only the failed stage')

    def t_abc_keyframes(self, a, d):
        from hsi.keyframe_repair.search_policy import resolve
        mode = resolve(a.get('search_mode'), self.P.s.get('search_mode'))
        h, key, ex = a['hypothesis'], self.P.s['key'], self.P.s['example']; R = self.P.run
        if a.get('case', 'draft') == 'draft': self.require_surface_ready(h)
        if a.get('fresh_optimization'):
            if a.get('case','draft')!='draft':raise ValueError('fresh_optimization is a draft-only option')
            self.reset_optimization(h,d)
        st0 = self.P.stage(h)
        # A resumed Director keeps this same-run completed pass, including an
        # honest unresolved quality result. Technical failures can resume locally.
        import hashlib
        draft_sha=hashlib.sha256((self.P.hyp(h)/'draft'/ex/'planned_motion.npz').read_bytes()).hexdigest()
        pending0=self.fixed_pose_route(h)
        scope_sha=repair_scope_sha256(pending0) if pending0 else None
        saved=(self.P.s.get('abc_keyframe_passes') or {}).get(h) or {}
        reuse=(st0/'optimization/validation.json').exists() and (st0/'optimization/optimized_keyframes.npz').exists()
        # the kept A/B/C must come from the CURRENT first fit (a re-fit / draft-pose fallback changes it); prepare_keyframe_abc.py records
        # each fit file's sha256 and the fallback in inputs.json. Legacy passes without it stay reusable.
        if reuse and (st0/'inputs.json').exists():
            rec=read(st0/'inputs.json');fb=self.P.hyp(h)/'vposer_fit/fallback.json'
            same=(rec.get('first_fit_fallback') or None)==(read(fb) if fb.exists() else None) and all(Path(r['source']).exists() and hashlib.sha256(Path(r['source']).read_bytes()).hexdigest()==r['sha256'] for r in rec.get('sources',[]))
            if not same:reuse=False;print('ABC_STALE_FIRST_FIT',h,'A/B/C inputs differ from the current first fit; rerunning the chain',flush=True)
        # the pass is also keyed on the gate/score configs; a change re-runs the gate + repairs on the kept A/B/C poses (gate_all / repair
        # caches are fingerprinted on the same files), never the A/B/C itself fingerprint = SEMANTIC content (abc_config.semantic: no
        # explanation fields), so a reworded 'why' keeps a finished pass; a pass saved with the old whole-file hash still matches while the
        # files are byte-identical
        from hsi import abc_config as _abc
        cfg_files=[ROOT/'hsi/abc_config.json',ROOT/'hsi/keyframe_repair/policy.json']
        config_sha=hashlib.sha256(''.join(_abc.semantic_sha256(f) for f in cfg_files).encode()).hexdigest()
        legacy_config_sha=hashlib.sha256(b''.join(f.read_bytes() for f in cfg_files)).hexdigest()
        same_config=lambda s:s in (config_sha,legacy_config_sha)
        if reuse and self.P.hyp_state(h)['optimized_renders'] and saved.get('draft_sha256')==draft_sha and saved.get('repair_scope_sha256')==scope_sha and same_config(saved.get('config_sha256')) and saved.get('search_mode','high')==mode and saved.get('complete') and (saved.get('auto_repair') or not a.get('auto_repair',True)):
            return dict(saved['result'],reused_completed_pass=True)
        if not reuse:
            if st0.exists(): (st0.parent / '_before_rerun').mkdir(exist_ok=True); st0.rename(st0.parent / '_before_rerun' / f"{h}_{time.strftime('%m%d_%H%M%S')}")
            self.sh(f'bash hsi/pipeline/run_draft_keyframes.sh {key} {ex} {h}', d / 'abc.log')   # full-mesh crop -> contact labels -> export -> A/B/C v3 -> optimized renders
        elif not self.P.hyp_state(h)['optimized_renders']:
            # Rendering has its own failure boundary; never repeat optimization
            # merely because its downstream image generation failed.
            self.sh([PY['agent'],str(ROOT/'hsi/pipeline/render_optimized.py'),key,ex,h],d/'optimized_render.log')
        # The numeric Director choice is made before ABC by the shared adapter.
        # Resume only unfinished candidate/score work here, BEFORE gate/repair.
        # Historical runs without recorded requests are left unchanged.
        if any((self.P.stage(h)/'optimization').glob('kf_*/fit_candidates/request.json')):
            self.sh([hsi_paths.EXEC,PY['gvhmr'],'-m','hsi.keyframe_repair.fit_candidates',
                     '--stage',str(self.P.stage(h))],d/'fit_candidates.log')
            comparisons=read(self.P.stage(h)/'optimization/fit_candidates_status.json')
            if not comparisons['complete']:
                raise RuntimeError('First-fit candidate work needs local continuation before repair: '+json.dumps(comparisons['frames']))
            if comparisons['changed']:
                self.sh([hsi_paths.EXEC,PY['agent'],str(ROOT/'hsi/pipeline/render_optimized.py'),key,ex,h],d/'fit_candidate_render.log')
        st = self.P.hyp_state(h); out = dict(search_mode=mode, stage_dir=str(self.P.stage(h)), keyframes=(st['draft_keyframes_abc'] or {}).get('keyframes'), optimized_renders=st['optimized_renders'])
        comparison_status=self.P.stage(h)/'optimization/fit_candidates_status.json'
        if comparison_status.exists():out['first_fit_candidates']=read(comparison_status)
        if st.get('first_fit_numeric_comparison'):out['first_fit_numeric_comparison']=st['first_fit_numeric_comparison']
        val = self.P.stage(h) / 'optimization/validation.json'   # keyframes whose A/B/C fell back to an earlier stage, and soft-check warnings
        if val.exists(): v = read(val); out.update(abc_fallbacks=v.get('fallbacks') or {}, abc_warnings=v.get('warnings') or {})
        # gate every keyframe; repair every failing one, not only the worst
        gate_dir=d
        prior=(self.P.s.get(queue_key(pending0)) or {}).get(h,{}) if pending0 else {}
        if prior.get('search_mode','high')==mode and same_config(prior.get('config_sha256')) and prior.get('draft_sha256')==draft_sha and prior.get('repair_scope_sha256')==scope_sha and (prior.get('error') or prior.get('technical_incomplete')) and prior.get('call_dir'):
            previous=Path(prior['call_dir'])
            if previous.exists(): gate_dir=previous
        elif saved.get('search_mode','high')==mode and same_config(saved.get('config_sha256')) and saved.get('draft_sha256')==draft_sha and saved.get('repair_scope_sha256')==scope_sha and not saved.get('complete') and saved.get('call_dir'):
            previous=Path(saved['call_dir'])
            if previous.exists(): gate_dir=previous
        # resting hands of the first-fit arm polish are placed back on their surface (same style, arm-only IK) when A/B/C moved the body
        # under them; before the gate so it scores the final arms (ARM_REPLACE=0 off)
        if os.environ.get('ARM_REPLACE','1')!='0':
            self.sh([hsi_paths.EXEC,PY['gvhmr'],'-m','hsi.arm_polish','replace','--hypothesis',str(self.P.hyp(h)),'--stage',str(self.P.stage(h)),
                     '--report',str(gate_dir/'arm_replace.json')],gate_dir/'arm_replace.log')
            if any(r.get('changed') for r in read(gate_dir/'arm_replace.json').values()):
                self.sh([hsi_paths.EXEC,PY['agent'],str(ROOT/'hsi/pipeline/render_optimized.py'),key,ex,h],gate_dir/'arm_replace_render.log')
            out['arm_replace']={k:v.get('arms') or v.get('reason') or v.get('error') for k,v in read(gate_dir/'arm_replace.json').items()}
        self.sh(f'bash hsi/keyframe_repair/gate_all.sh {self.P.stage(h)} {gate_dir}/gate.json', gate_dir / 'gate.log')
        # frames whose gate ended in an EXECUTION error (VLM score crash, killed worker) get one more gate pass right away; the checkpoint
        # keeps every finished frame, so only the error frames run again
        if any(v.get('error') for v in read(gate_dir / 'gate.json').values()):
            self.sh(f'bash hsi/keyframe_repair/gate_all.sh {self.P.stage(h)} {gate_dir}/gate.json', gate_dir / 'gate_retry.log')
        # (gate_all fallbacks): gate_skipped 'no contacts' (preserved keyframe, passed) and error rows (passed False -> repaired) are shown
        # as such
        gate = read(gate_dir / 'gate.json'); out['gate_path']=str(gate_dir/'gate.json')
        out['gate'] = {k: v.get('failures') or v.get('error') or (f"skipped: {v['gate_skipped']}" if v.get('gate_skipped') else None) or 'PASS' for k, v in gate.items()}
        # gate_all's only VLM is score_poses (row pose_score: dimensions, visual_pass); no separate naturalness verdicts
        vis = {k: dict(vlm=(v['pose_score'].get('dimensions') or {}).get('vlm'), visual_pass=v['pose_score'].get('visual_pass')) for k, v in gate.items() if v.get('pose_score')}
        if vis: out['pose_scores'] = vis
        pending = self.fixed_pose_route(h)
        frames = repair_queue(pending)['frames'] if pending else []
        bad = sorted({int(k) for k, v in gate.items() if v.get('passed') is False and not v.get('error')} |
                     {f for f in frames if not gate.get(str(f),{}).get('error') and not (gate.get(str(f), {}).get(diagnosis_key(pending)) or {}).get('passed')})
        out['gate_execution_pending']={k:v['error'] for k,v in gate.items() if v.get('error')}
        reps = {}
        if bad and a.get('auto_repair', True):
            from concurrent.futures import ThreadPoolExecutor
            sel_path=self.P.hyp(h)/'draft_review_selection.json'
            redundant={int(k):int(v['duplicate_of']) for k,v in ((read(sel_path).get('redundant') or {}) if sel_path.exists() else {}).items()}
            second=[f for f in bad if f in redundant and redundant[f] in bad]; first=[f for f in bad if f not in second]
            def rep(f):
                import fcntl
                rd = gate_dir / f'repair_kf{f:04d}'; rd.mkdir(exist_ok=True)
                from hsi.keyframe_repair.gate_execution import fingerprint
                with (rd/'worker.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    signature=fingerprint(self.P.stage(h),f); cache=rd/'repair_result.json'
                    if cache.exists():
                        previous=read(cache)
                        if previous.get('fingerprint')==signature and previous.get('search_mode','high')==mode and not previous['result'].get('error'):
                            result=previous['result']
                            if result.get('pose') and not result.get('artifact'):
                                result['artifact']=self.P.add('pose',result['pose'],'keyframe_repair',rd,hypothesis=h,case='draft',frame=f,contacts=result.get('contacts'))
                            return f,result
                    try:
                        result=self.t_keyframe_repair(dict(hypothesis=h, case='draft', frame=f, search_mode=mode, **({'reuse_from': str(gate_dir/f'repair_kf{redundant[f]:04d}'/'repair')} if f in second else {})), rd)
                        cache.write_text(json.dumps(dict(fingerprint=signature,search_mode=mode,result=result),indent=1))
                        return f,result
                    except Exception as e: return f, dict(error=str(e)[-400:])
            # at most REPAIR_PARALLEL (default 2) keyframe repairs run at the same time
            from hsi.compute_pool import config_for
            pool_config=config_for(self.P.s['key']) or {}
            parallel=int(pool_config.get('repair_parallel',os.environ.get('REPAIR_PARALLEL','2')))
            with ThreadPoolExecutor(max(1,min(len(first),parallel))) as ex_: reps=dict(ex_.map(rep,first))
            # a REDUNDANT keyframe (draft_review_selection redundant: near-duplicate of another keyframe, kept for phase coverage) is
            # repaired AFTER the keyframe it duplicates and reuses that repair (winning preset first, chosen rewrite proposal instead of an
            # author call)
            if second:
                with ThreadPoolExecutor(max(1,min(len(second),parallel))) as ex_: reps.update(dict(ex_.map(rep,second)))
                out['redundant_reuse']={str(f):dict(duplicate_of=redundant[f],reuse_from=str(gate_dir/f'repair_kf{redundant[f]:04d}'/'repair')) for f in second}
            out['repairs'] = {f: {k: r.get(k) for k in ('status', 'chosen', 'failures_before', 'failures_after', 'pose', 'error', 'fixed_contacts', 'contact_pose_contacts','execution_status','quality_passed','remaining_issues','continue_pipeline','fit_regressions')} for f, r in reps.items()}
            # repaired_params: param search. (verified): kept_original / pass_no_repair / error rows stay in out['repairs'] (status or
            # error) and never override the keyframe; the gate failures of such a keyframe are left to the later motion scores
            use = {str(f): r['pose'] for f, r in reps.items() if r.get('pose') and r.get('status') in ('repaired','best_effort','failed_best_effort','kept_original','repaired_params')}
            # the same resting-hand placement on each repair pose (in place, backup *_before_arm_replace.npz), then score_poses on the
            # changed ones so the recorded score matches the final arms
            if use and os.environ.get('ARM_REPLACE','1')!='0':
                cmd=[hsi_paths.EXEC,PY['gvhmr'],'-m','hsi.arm_polish','replace','--hypothesis',str(self.P.hyp(h)),'--report',str(gate_dir/'arm_replace_repairs.json')]
                for f_,p_ in use.items(): cmd+=['--frame',str(f_),'--pose',p_]
                self.sh(cmd,gate_dir/'arm_replace_repairs.log')
                rr_=read(gate_dir/'arm_replace_repairs.json'); out['arm_replace_repairs']={}
                for f_,r_ in rr_.items():
                    row_=dict(change=r_.get('arms') or r_.get('reason') or r_.get('error'))
                    if r_.get('changed'):
                        try:
                            c_=(reps.get(int(f_)) or reps.get(f_) or {}).get('contacts')
                            sc_=self.t_score_poses(dict(hypothesis=h,candidates=[dict(id=f'kf{f_}_arms_replaced',source=dict(pose=use[f_],frame=int(f_)),**({'contacts':c_} if c_ else {}))]),gate_dir/f'arm_replace_score_kf{int(f_):04d}')
                            row_['score']=sc_
                        except Exception as e_: row_['score_error']=str(e_)[-400:]
                    out['arm_replace_repairs'][f_]=row_
            with LOCK:self.P.s.setdefault('auto_repairs', {})[h] = use; self.P.save()
            out['keyframe_overrides'] = use
            revised = {str(f): r['contacts'] for f, r in reps.items() if str(f) in use and r.get('contacts')}
            with LOCK:self.P.s.setdefault('auto_repair_contacts', {})[h] = revised; self.P.save()
            out['keyframe_contacts'] = revised
        technical=any(r.get('error') for r in reps.values()) or any(v.get('error') or v.get('natural_error') for v in gate.values())
        if pending:
            status = repair_status(frames, gate, reps, pending); key = queue_key(pending)
            status.update(search_mode=mode,config_sha256=config_sha,draft_sha256=repair_queue(pending)['draft_sha256'], repair_scope_sha256=repair_scope_sha256(pending), attempted=a.get('auto_repair', True), technical_incomplete=technical, call_dir=str(gate_dir))
            with LOCK:self.P.s.setdefault(key, {})[h] = status; self.P.save()
            (d / (key + '_status.json')).write_text(json.dumps(status, indent=1))
            out[key] = status
        if not technical and not (self.P.hyp(h) / 'view_search/applied.json').exists():
            self.ensure_current_renders(h, d)
        with LOCK:
            self.P.s.setdefault('abc_keyframe_passes',{})[h]=dict(search_mode=mode,draft_sha256=draft_sha,repair_scope_sha256=scope_sha,config_sha256=config_sha,
                complete=not technical,auto_repair=a.get('auto_repair',True),result=out,call_dir=str(gate_dir))
            self.P.save()
        return out

    # ---- motion generation ----------------------------------------------------------------------------------------------------
    def ensure_current_renders(self, h, d):
        from hsi.director.render_sources import overrides_for, render_status
        opt = self.P.stage(h) / 'optimization'
        frames = [r['draft_frame'] for r in read(opt / 'summary.json')['keyframes']]
        overrides = overrides_for(self.P.run, self.P.s['key'], h, self.P.f)
        states = {f: render_status(self.P.hyp(h), opt, f, overrides) for f in frames}
        if any(s != 'current' for s in states.values()):
            if (self.P.hyp(h) / 'view_search/applied.json').exists():
                raise RuntimeError('Selected-view renders have stale/unverified pose sources; regenerate that view before video generation')
            backup = d / 'previous_selected_pose_renders'
            if not backup.exists():
                backup.mkdir()
                for source in (self.P.hyp(h) / 'keyframe_renders/optimized', self.P.hyp(h) / 'optimized_render_inputs'):
                    if source.exists(): shutil.copytree(source, backup / source.name)
            self.sh([hsi_paths.EXEC, PY['agent'], str(ROOT / 'hsi/pipeline/render_optimized.py'),
                     self.P.s['key'], self.P.s['example'], h], d / 'selected_pose_render.log')
            states = {f: render_status(self.P.hyp(h), opt, f, overrides) for f in frames}
        if any(s != 'current' for s in states.values()):
            raise RuntimeError(f'Render pose provenance unresolved: {states}')
        return states

    def t_video_gvhmr(self, a, d):
        h = a['hypothesis']; H = self.P.hyp(h)
        self.require_surface_ready(h)
        self.ensure_fixed_pose_repairs(h, d)
        if not (H / 'video_gen/ref2va_silent.mp4').exists():
            self.ensure_current_renders(h, d)
        if not self.P.hyp_state(h)['optimized_renders']: raise RuntimeError('no optimized keyframe renders: run abc_keyframes case=draft first')
        if not (H / 'video_gen/ref2va_silent.mp4').exists():   # the server matters only when a video has to be generated
            from hsi.video_gen import generate as video_generate
            urls = video_generate.servers()
            if not any(video_generate.healthy(u) for u in urls):
                raise RuntimeError(f'No healthy Ref2VA server ({urls or "H3_SERVER_URLS is empty"}); start scripts/serve_h3.sh before continuing')
        # before the first video of a hypothesis, view_select.sh (search_view -> rank_blank_views -> render_view, view rules in
        # memory/video-view-selection-rules) renders the keyframes from the chosen camera into <key>_view; those renders replace this
        # hypothesis's keyframe_renders/optimized* (the reference-camera renders move to keyframe_renders/reference_view/), so Ref2VA and
        # GVHMR use the chosen view. Recorded in view_search/applied.json; VIDEO_VIEW_SELECT=0 keeps the reference camera. the Ref2VA input
        # keyframes = at most VIDEO_MAX_KEYFRAMES (default 8) of the draft keyframes (select_keyframes_contact.video_subset: redundant
        # first, then repeated contact steps, then phase representatives, each by the smallest remaining gap; first / last / required action
        # frames and plan-contact coverage kept) -> keyframe_selection_v2.json, which video_gen/case.py reads. A/B/C keeps all
        # keyframes. Runs before the view selection (the view serves these frames). retry_new_view=true moves the current video / GVHMR
        # aside, renders the next distinct camera of the ranked view search and regenerates with seed + 1.
        if a.get('retry_new_view'): self.video_retry(h, d)
        if not (H / 'video_gen/ref2va_silent.mp4').exists() and not (H / 'keyframe_selection_v2.json').exists():
            self.video_keyframes(h)
        if os.environ.get('VIDEO_VIEW_SELECT', '1') != '0' and not (H / 'video_gen/ref2va_silent.mp4').exists() and not (H / 'view_search/applied.json').exists() \
                and not self.P.s['key'].endswith('_view'):   # a <key>_view project already renders from its chosen camera
            self.view_select(h, d)
        ch = self.P.chain(h)
        if ch.exists() and not (ch / 'motion_fit').exists():   # (roman 022: a crashed run_chain left an empty chain dir that blocked every retry)
            moved = ch.parent / f"{ch.name}_failed_{time.strftime('%m%d_%H%M%S')}"; shutil.move(str(ch), str(moved)); print('MOVED_ASIDE incomplete chain', moved, flush=True)
        if ch.exists(): raise RuntimeError(f'{ch} exists; use keyframe_adjust / keyframe_repair case=video on it')
        # a video that grossly violates a FIXED or FORBIDDEN plan contact (h1 standing pedaling sitting on the saddle;
        # video_chain/check_plan_locks.py) is regenerated with a new seed (the old video / GVHMR / chain move to *_lockviolation_seed<N>,
        # logged in the project state) instead of being forced in refine; at most LOCK_REGEN (env, default 1) times, the last chain is kept
        # either way. PLAN_CONTACT_LOCKS=0 = no check. default LOCK_REGEN=0 = report only; the refine (forbidden clearance, strict saddle,
        # unpinned violating keyframes) fixes the contacts.
        regen = []; nmax = int(os.environ.get('LOCK_REGEN', '0'))
        while True:
            if not (H / 'video_gen/ref2va_silent.mp4').exists():
                self.ensure_current_renders(h, d)
                if regen and (H / 'video_gen/prompt.json').exists(): self.sh(f"{PY['agent']} -u -m hsi.video_gen.generate --folder {H} --seed {regen[-1]['new_seed']}", d / 'video.log')
                else: self.sh(f'bash hsi/video_gen/run_video_gen.sh {H}', d / 'video.log')
            # a video without a person (check_video_person.py: YOLO on 16 frames incl. 90/270 deg rotations, >= 60 % of frames) is rejected
            # -> NEW view + NEW seed (video_retry), at most VIDEO_RETRY (env, default 2) times per call
            if (H / 'video_gen/ref2va_silent.mp4').exists() and not (H / 'video_gen/person_check.json').exists():
                self.sh(f"{PY['gvhmr']} {ROOT / 'hsi/pipeline/check_video_person.py'} {H / 'video_gen'}", d / 'person_check.log', OMP_NUM_THREADS='2')
            pc = read(H / 'video_gen/person_check.json') if (H / 'video_gen/person_check.json').exists() else {}
            if pc and not pc.get('passed'):
                if len(regen) >= int(os.environ.get('VIDEO_RETRY', '2')): raise RuntimeError(f'no person in the video after {len(regen)} new view + seed retries (person fraction {pc.get("person_fraction")})')
                r = self.video_retry(h, d); regen.append(dict(reason='no_person', person_fraction=pc.get('person_fraction'), **r)); (d / 'video_retries.json').write_text(json.dumps(regen, indent=1, default=str)); continue
            if not any((H / 'video_gen').glob('gvhmr_astra*/calib/keyframe_calib.json')): self.sh(f'bash hsi/video_gen/run_gvhmr.sh {H}', d / 'gvhmr.log')
            # a video whose camera does not match the reference is rejected and regenerated with a new seed (old files ->
            # video_gen/rejected_camera_seed<N>), at most VIDEO_CAMERA_RETRY (env, default 2) times per call; then the error says so.
            rf = H / 'video_gen/reframe.json'; rf = rf.read_text() if rf.exists() else ''
            gl = (d / 'gvhmr.log').read_text() if (d / 'gvhmr.log').exists() else ''
            # the log is appended across video retries -> judge only the latest run_gvhmr.sh call (a stale GVHMR_FAILED / GVHMR_WRONG_PERSON
            # of a rejected video must not reject the new one)
            gl = gl[gl.rfind('$ bash hsi/video_gen/run_gvhmr.sh'):][-4000:] if '$ bash hsi/video_gen/run_gvhmr.sh' in gl else gl[-4000:]
            from hsi.video_gen.camera_policy import report_action
            try: camera_report = json.loads(rf)
            except (ValueError, TypeError): camera_report = {}
            camera_action = report_action(camera_report, H / 'video_gen/ref2va_silent.mp4')
            # GVHMR_WRONG_PERSON (gvhmr_workflow_astra.py: a distractor that masking did not remove, nothing placed) arrives here as
            # GVHMR_FAILED -> the same new seed + new view retry. every camera / GVHMR failure of the video is a failed video -> the same
            # NEW seed + NEW view retry (VIDEO_CAMERA_RETRY, default 2).
            unresolved = (camera_action == 'unresolved' and 'CAMERA_VIEW_MISMATCH' not in gl) or any(t in gl for t in ('CAMERA_CHECK_FAILED', 'GVHMR_FAILED', 'NO_VIDEO'))
            bad = (['camera_moving'] if camera_action == 'reject' else []) + (['CAMERA_VIEW_MISMATCH'] if 'CAMERA_VIEW_MISMATCH' in gl else []) + (['camera_unresolved'] if unresolved else [])
            if bad:  # A stale completed calibration cannot override a current camera rejection.
                rf = rf.strip() or bad[0]
                ncam = sum(1 for r in regen if r.get('reason') == 'camera')
                seed = int(read(H / 'video_gen/generation.json').get('seed', 0))
                if ncam >= int(os.environ.get('VIDEO_CAMERA_RETRY', '2')):
                    raise RuntimeError(f'video camera does not match the reference view after {ncam} new seeds ({rf.strip()}); retain the rejected video and choose another view for a later explicit retry; no motion redraft')
                # (rule: a failed video -> NEW seed AND NEW view): the next distinct ranked camera when one exists, else the old same-view
                # seed change below
                try:
                    r = self.video_retry(h, d); regen.append(dict(reason='camera', reframe=rf.strip(), **r))
                    self.P.s.setdefault('camera_regenerations', {}).setdefault(h, []).append(regen[-1]); self.P.save()
                    (d / 'camera_regenerations.json').write_text(json.dumps(regen, indent=1, default=str)); continue
                except RuntimeError as e: print('VIDEO_RETRY_SAME_VIEW', h, str(e)[:200], flush=True)
                rej = H / 'video_gen' / f"rejected_camera_seed{seed}_{time.strftime('%H%M%S')}"; rej.mkdir()
                for f in list((H / 'video_gen').iterdir()):   # CAMERA_VIEW_MISMATCH = the renders changed after the prompt: the prompt goes too (re-authored)
                    if f.name.startswith(('ref2va', 'generation.json', 'reframe.json', 'gvhmr_astra', 'calib_hyp') + (('prompt',) if 'CAMERA_VIEW_MISMATCH' in bad else ())): shutil.move(str(f), str(rej / f.name))
                regen.append(dict(reason='camera', old_seed=seed, new_seed=seed + 1, reframe=rf.strip(), rejected_video=str(rej), time=time.strftime('%Y-%m-%d %H:%M:%S')))
                self.P.s.setdefault('camera_regenerations', {}).setdefault(h, []).append(regen[-1]); self.P.save()
                (d / 'camera_regenerations.json').write_text(json.dumps(regen, indent=1)); continue
            # stop_after='gvhmr' ends after GVHMR + keyframe calibration
            if a.get('stop_after') == 'gvhmr':
                g = sorted((H / 'video_gen').glob('gvhmr_astra*/calib/keyframe_calib.json'))
                return dict(video=str(H / 'video_gen/ref2va_silent.mp4'), gvhmr=str(g[-1].parents[1]) if g else None, stopped_after='gvhmr', camera_regenerations=regen,
                            view=read(H / 'view_search/applied.json') if (H / 'view_search/applied.json').exists() else None, state=self.P.hyp_state(h))
            self.sh(f'bash hsi/video_chain/run_chain.sh {H} {self.P.contacts(h)} {ch}', d / 'chain.log')
            try: chk = self.lock_check(ch, d)
            except Exception as e: chk = dict(error=str(e)[-300:], gross=False); print('LOCK_CHECK_FAILED', chk['error'], flush=True)   # diagnostic only
            if not chk or not chk['gross'] or sum(1 for r in regen if r.get('reason') != 'camera') >= nmax: break
            seed = int(read(H / 'video_gen/generation.json').get('seed', 0)); tag = f'lockviolation_seed{seed}'; rej = H / 'video_gen' / f'rejected_{tag}'; rej.mkdir()
            for f in list((H / 'video_gen').iterdir()):
                if f.name.startswith(('ref2va', 'generation.json', 'reframe.json', 'gvhmr_astra', 'calib_hyp')): shutil.move(str(f), str(rej / f.name))
            moved = ch.parent / f'{ch.name}_{tag}'; shutil.move(str(ch), str(moved))
            regen.append(dict(old_seed=seed, new_seed=seed + 1, reasons=chk['reasons'], rejected_video=str(rej), rejected_chain=str(moved), time=time.strftime('%Y-%m-%d %H:%M:%S')))
            self.P.s.setdefault('lock_regenerations', {}).setdefault(h, []).append(regen[-1]); self.P.save()
            (d / 'lock_regenerations.json').write_text(json.dumps(regen, indent=1))
        out = dict(video=str(H / 'video_gen/ref2va_silent.mp4'), chain=str(ch), state=self.P.hyp_state(h), artifact=self.P.add('chain', ch, 'video_gvhmr', d, hypothesis=h, case='video'),
                   plan_lock_check=chk, lock_regenerations=regen)
        for k in ('motion_fit', 'motion_refined'):
            if (ch / f'motion_fit/{k}.npz').exists(): self.P.add('motion', ch / f'motion_fit/{k}.npz', 'video_gvhmr', d, hypothesis=h, case='video', source='gvhmr')
        return out

    def video_keyframes(self, h):
        from hsi.canonical_motion.select_keyframes_contact import video_subset
        H = self.P.hyp(h); sel = read(H / 'draft_review_selection.json'); fs = read(H / 'draft' / self.P.s['example'] / 'frame_specs.json')
        kept, dropped = video_subset(sel, fs, int(os.environ.get('VIDEO_MAX_KEYFRAMES', '8')))
        doc = dict(selected_frames=kept, original_frames=[int(e['frame']) for e in sel['events']], dropped={str(k): v for k, v in dropped.items()},
                   rule='select_keyframes_contact.video_subset (video input keyframes, <= VIDEO_MAX_KEYFRAMES)', source_selection=str(H / 'draft_review_selection.json'),
                   draft_sha256=sel.get('draft_sha256'), time=time.strftime('%Y-%m-%d %H:%M:%S'))
        (H / 'keyframe_selection_v2.json').write_text(json.dumps(doc, indent=1))
        print('VIDEO_KEYFRAMES', h, kept, 'dropped', sorted(dropped), flush=True)
        return doc

    def video_retry(self, h, d):
        key, ex = self.P.s['key'], self.P.s['example']; H = self.P.hyp(h); R = self.P.run; kr = H / 'keyframe_renders'; vs = H / 'view_search'
        hist = read(vs / 'retries.json') if (vs / 'retries.json').exists() else []; n = len(hist) + 1
        gen = read(H / 'video_gen/generation.json') if (H / 'video_gen/generation.json').exists() else {}; seed = int(gen.get('seed', n - 1)) + 1
        self.sh(f'bash hsi/pipeline/view_select_alt.sh {key} {ex} {h} {n}', d / f'view_retry_r{n}.log')
        log = (d / f'view_retry_r{n}.log').read_text(); V = R / f'{key}_view_r{n}' / ex / 'hypotheses' / h / 'keyframe_renders'
        if 'VIEW_EXHAUSTED' in log or not (V / 'optimized/camera.json').exists(): raise RuntimeError(f'no further distinct view for retry r{n} ({log.strip()[-300:]})')
        tag = f'r{n - 1}_seed{gen.get("seed", "na")}_{time.strftime("%m%d_%H%M%S")}'
        if (H / 'video_gen').exists(): shutil.move(str(H / 'video_gen'), str(H / f'video_gen_rejected_{tag}'))
        old = kr / f'view_{tag}'; old.mkdir()
        for p in list(kr.iterdir()):
            if p.name.startswith('optimized'): shutil.move(str(p), str(old / p.name))
        for p in V.iterdir():
            if p.name.startswith('optimized'): (shutil.copytree if p.is_dir() else shutil.copy2)(p, kr / p.name)
        sync_render_inputs(H, V, old)
        (H / 'video_gen').mkdir(); (H / 'video_gen/seed.json').write_text(json.dumps(dict(seed=seed, retry=n)))
        hist.append(dict(retry=n, seed=seed, view_key=f'{key}_view_r{n}', chosen=read(vs / f'chosen_r{n}.json') if (vs / f'chosen_r{n}.json').exists() else None,
                         rejected_video=str(H / f'video_gen_rejected_{tag}'), rejected_renders=str(old), time=time.strftime('%Y-%m-%d %H:%M:%S')))
        (vs / 'retries.json').write_text(json.dumps(hist, indent=1, default=str)); print('VIDEO_RETRY', h, f'r{n}', 'seed', seed, f'{key}_view_r{n}', flush=True)
        return hist[-1]

    def view_select(self, h, d):
        key, ex = self.P.s['key'], self.P.s['example']; H = self.P.hyp(h); R = self.P.run; kr = H / 'keyframe_renders'
        self.sh(f'bash hsi/pipeline/view_select.sh {key} {ex} {h}', d / 'view_select.log')
        log = (d / 'view_select.log').read_text() if (d / 'view_select.log').exists() else ''
        V = R / f'{key}_view' / ex / 'hypotheses' / h / 'keyframe_renders'
        if not (V / 'optimized/camera.json').exists(): raise RuntimeError(f'view selection produced no renders ({V}); see {d / "view_select.log"}')
        ref = kr / 'reference_view'; ref.mkdir(exist_ok=True)
        for p in list(kr.iterdir()):
            if p.name.startswith('optimized') and not (ref / p.name).exists(): shutil.move(str(p), str(ref / p.name))
        for p in V.iterdir():
            if p.name.startswith('optimized'): (shutil.copytree if p.is_dir() else shutil.copy2)(p, kr / p.name)
        sync_render_inputs(H, V, ref)
        chosen = H / 'view_search/chosen.json'
        info = dict(view_key=f'{key}_view', renders_from=str(V), reference_renders=str(ref), chosen=read(chosen) if chosen.exists() else None,
                    fallback='VIEW_FALLBACK' in log, compromise='VIEW_COMPROMISE' in log, time=time.strftime('%Y-%m-%d %H:%M:%S'))
        (H / 'view_search').mkdir(exist_ok=True); (H / 'view_search/applied.json').write_text(json.dumps(info, indent=1, default=str))
        print('VIEW_APPLIED', h, info['view_key'], 'fallback' if info['fallback'] else 'compromise' if info['compromise'] else 'chosen', flush=True)
        return info

    def lock_check(self, ch, d):
        """plan contact locks: gross fixed / forbidden violation of the chain's video (None when switched off)."""
        if os.environ.get('PLAN_CONTACT_LOCKS', '1') in ('0', 'off', 'false') or not (ch / 'audit_config.json').exists(): return None
        self.sh(f"source scripts/set_cuda.sh >/dev/null 2>&1; {PY['gvhmr']} -m hsi.video_chain.check_plan_locks {ch}", d / 'lock_check.log')
        return read(ch / 'plan_lock_check.json')

    # ---- motion refine --------------------------------------------------------------------------------------------------------
    def video_chain(self, d, src, overrides, contacts):
        """<d>/chain: links to src except abc/vf_X of every override (stage_C.npz -> the pose, contacts.json -> keyframe_contacts[X])."""
        N = d / 'chain'; N.mkdir(); (N / 'abc').mkdir()
        for f in src.iterdir():
            if f.name not in ('abc', 'keyframe_repair', 'motion_fit') and not f.name.startswith('motion_fit_old'): os.symlink(f, N / f.name)
        ov = {int(k): v for k, v in (overrides or {}).items()}; cn = {int(k): v for k, v in (contacts or {}).items()}
        for f in (src / 'abc').iterdir():
            vf = int(f.name[3:]) if f.name.startswith('vf_') else None
            if vf not in ov: os.symlink(f, N / 'abc' / f.name); continue
            (N / 'abc' / f.name).mkdir()
            # the motion fit reads selected_pose.json -> optimized.npz (since the selection record), so an override must replace
            # optimized.npz / its metrics / selected_pose.json too, not only stage_C.npz
            SWAP = ('stage_C.npz', 'contacts.json', 'optimized.npz', 'optimized.metrics.json', 'selected_pose.json')
            for g in f.iterdir():
                if g.name not in SWAP: os.symlink(g, N / 'abc' / f.name / g.name)
            o = Path(ov[vf]).resolve(); om = o.with_suffix('.metrics.json')
            os.symlink(o, N / 'abc' / f.name / 'stage_C.npz'); os.symlink(o, N / 'abc' / f.name / 'optimized.npz')
            os.symlink(om if om.exists() else (f / 'optimized.metrics.json').resolve(), N / 'abc' / f.name / 'optimized.metrics.json')
            (N / 'abc' / f.name / 'selected_pose.json').write_text(json.dumps(dict(path='optimized.npz', final_stage='C', stage_c_executed=True, execution_status='optimized', override=str(o)), indent=2))
            os.symlink(Path(cn.get(vf) or f / 'contacts.json').resolve(), N / 'abc' / f.name / 'contacts.json')
        bad = set(ov) - {int(f.name[3:]) for f in (src / 'abc').glob('vf_*')}
        if bad: raise ValueError(f'keyframe_overrides {sorted(bad)} are not video keyframes of {src}')
        (N / 'README.md').write_text(f'director keyframe_adjust: links to {src}; overrides {ov}; contacts {cn}\n'); return N

    def t_keyframe_adjust(self, a, d):
        h = a['hypothesis']; src = Path(a.get('chain') or self.P.chain(h))
        N = self.video_chain(d, src, a.get('keyframe_overrides'), a.get('keyframe_contacts'))
        self.sh(f'bash hsi/video_chain/motion_fit_chain.sh {N}', d / 'fit.log', FIT_ONLY='1', FIT_EXTRA=f"--base-shift {src / 'align_B/motion_B.npz'}")
        m = N / 'motion_fit/motion_fit.npz'; met = read(N / 'motion_fit/metrics.json')
        out = dict(motion=str(m), chain=str(N), keyframes=met.get('keyframes'), keyframe_err_m=met.get('keyframe_reproduction_max_err_m'))
        out['artifact'] = self.P.add('motion', m, 'keyframe_adjust', d, hypothesis=h, case='video', overrides=a.get('keyframe_overrides')); return out

    def t_anchor_collision(self, a, d):
        h = a['hypothesis']; m = Path(a['motion']); N = m.parents[1]
        if m.name != 'motion_fit.npz' or not (N / 'abc').exists(): raise ValueError('motion must be a keyframe_adjust output (<chain>/motion_fit/motion_fit.npz)')
        self.sh(f'bash hsi/video_chain/motion_fit_chain.sh {N}', d / 'refine.log', SKIP_FIT='1')
        r = N / 'motion_fit/motion_refined.npz'; sc = read(N / 'motion_fit/scores.json')['scores'] if (N / 'motion_fit/scores.json').exists() else {}
        out = dict(motion=str(r), scores={k: summary(v) for k, v in sc.items()})
        out['artifact'] = self.P.add('motion', r, 'anchor_collision', d, hypothesis=h, case='video', score=out['scores'].get('refined'))
        return out

    # ---- evaluation -----------------------------------------------------------------------------------------------------------
    def t_score_motion(self, a, d):
        m = Path(a['motion']); N = m.parents[1]
        if not (N / 'audit_config.json').exists(): raise ValueError('motion must lie in a video chain (<chain>/motion_fit/*.npz)')
        self.sh(f"source scripts/set_cuda.sh >/dev/null 2>&1; {PY['gvhmr']} -m hsi.video_chain.score_motion {N}", d / 'score.log')
        sc = read(N / 'motion_fit/scores.json')['scores']; names = {'fit': 'motion_fit.npz', 'refined': 'motion_refined.npz', 'gvhmr': 'motion_gvhmr.npz'}
        k = {v: x for x, v in names.items()}.get(m.name)
        for x, v in sc.items():
            if x in names and (N / 'motion_fit' / names[x]).exists(): self.P.add('score', N / 'motion_fit' / names[x], 'score_motion', d, hypothesis=a['hypothesis'], case='video', score=summary(v))
        return dict(motion=str(m), score=summary(sc[k]) if k else None, chain_scores={x: summary(v) for x, v in sc.items()}, scores_json=str(N / 'motion_fit/scores.json'))


def summary(s): return {k: s.get(k) for k in ('geo_100', 'collision_frames_over_2cm_pct', 'collision_worst_cm', 'collision_mean_cm', 'contact_pct') if k in s}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--ws', required=True); p.add_argument('--new', nargs=2, metavar=('KEY', 'EXAMPLE'))
    p.add_argument('--parallel',type=int,default=3,help='Worker limit when args is a JSON array of calls to the same public tool')
    p.add_argument('tool', nargs='?'); p.add_argument('args', nargs='?', default='{}'); a = p.parse_args()
    if a.new: Project.create(a.ws, *a.new)
    if a.tool:
        args=json.loads(a.args);caller=Caller(a.ws)
        if isinstance(args,list):
            from concurrent.futures import ThreadPoolExecutor
            fresh=[r.get('hypothesis') for r in args if r.get('fresh_optimization')]
            if len(fresh)!=len(set(fresh)):raise ValueError('Only one fresh optimization call per hypothesis in a batch')
            with ThreadPoolExecutor(max_workers=max(1,a.parallel)) as pool:
                result=list(pool.map(lambda row:caller(a.tool,row),args))
        else:result=caller(a.tool,args)
        print(json.dumps(result,indent=1,default=str))
    else: print(json.dumps(Project(a.ws).brief(plan_chars=800), indent=1, default=str))
