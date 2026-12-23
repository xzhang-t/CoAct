"""Director project: one example of one run, rooted at its interaction plan. The planner is always the first
step; every other tool needs the plan. The project keeps no copies of results: it finds each hypothesis's stage folders in the run
layout and records every tool output as an artifact with its provenance.

Run layout (RUN = $HSI_RUN_DIR):
  RUN/<key>/<example>/planner/interaction_plan.json, PLAN.md         plan (tool `plan`)
  RUN/<key>/<example>/hypotheses/hypothesis_NNNN/                    draft, first fit, keyframe renders, video_gen/ (draft_motion, video_gvhmr)
  RUN/contacts/<key>/<hid>/                                          draft contact labels (abc_keyframes)
  RUN/keyframe_abc/<key>/<hid>/optimization/kf_NNNN/             draft keyframe A/B/C (abc_keyframes)
  RUN/video_chains/<key>/<hid>/                                video chain (video_gvhmr)
Workspace (WS): project.json (this state), calls/NNN_TOOL/ (every call), transcript.jsonl (director).
"""
import hsi_paths
import json, os, threading, time
LOCK = threading.RLock()   # abc_keyframes repairs keyframes in parallel threads that all add artifacts
from pathlib import Path

RUN = Path(hsi_paths.RUN_DIR)
ROOT = Path(hsi_paths.ROOT)


def read(p): return json.loads(Path(p).read_text())


class Project:
    def __init__(self, ws):
        self.ws = Path(ws).resolve(); self.f = self.ws / 'project.json'; self.s = read(self.f)

    @classmethod
    def create(cls, ws, key, example, run=RUN):
        ws = Path(ws).resolve(); ws.mkdir(parents=True, exist_ok=True)
        if not (Path(run) / key / example).exists() and not (Path(hsi_paths.EXAMPLES) / example).exists(): raise ValueError(f'unknown example {example}')
        if not (ws / 'project.json').exists():
            (ws / 'project.json').write_text(json.dumps(dict(key=key, example=example, run=str(run), created=time.strftime('%Y-%m-%d %H:%M:%S'), artifacts=[]), indent=1))
        return cls(ws)

    def save(self):   # atomic (tmp + rename): a crash mid-write used to leave a truncated project.json that broke every later call
        # several PROCESSES share one workspace (e.g. two chains): under a file lock, artifacts another process added
        # since our snapshot are merged in (by id) instead of being dropped by this process' stale list.
        import fcntl
        with LOCK, open(self.f.with_suffix('.json.lock'), 'a') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                disk = read(self.f).get('artifacts') or []; mine = {a.get('id') for a in self.s.get('artifacts') or []}
                extra = [a for a in disk if a.get('id') not in mine]
                if extra: self.s['artifacts'] = list(self.s.get('artifacts') or []) + extra
            except Exception: pass
            t = self.f.with_suffix(f'.json.tmp{os.getpid()}'); t.write_text(json.dumps(self.s, indent=1, default=str)); t.replace(self.f)

    # ---- layout ----------------------------------------------------------------------------------------------------------------
    @property
    def run(self): return Path(self.s['run'])
    @property
    def example_dir(self): return self.run / self.s['key'] / self.s['example']
    @property
    def plan(self): return self.example_dir / 'planner/interaction_plan.json'
    def planned(self): return self.plan.exists()
    def hypotheses(self): return sorted(p.name for p in (self.example_dir / 'hypotheses').glob('hypothesis_*')) if (self.example_dir / 'hypotheses').exists() else []
    def hyp(self, hid): return self.example_dir / 'hypotheses' / hid
    def contacts(self, hid): return self.run / 'contacts' / self.s['key'] / hid
    def stage(self, hid): return self.run / 'keyframe_abc' / self.s['key'] / hid
    def chain(self, hid, variant=''): return self.run / 'video_chains' / self.s['key'] / (hid + variant)

    def hyp_state(self, hid):
        h, st, ch = self.hyp(hid), self.stage(hid), self.chain(hid)
        kf = sorted(int(p.name[3:]) for p in (st / 'optimization').glob('kf_*') if (p / 'optimized.npz').exists()) if st.exists() else []
        vk = sorted(int(p.name[3:]) for p in (ch / 'abc').glob('vf_*') if (p / 'stage_C.npz').exists()) if ch.exists() else []
        out = dict(hypothesis_dir=str(h), draft=(h / 'draft' / self.s['example'] / 'planned_motion.npz').exists(), first_fit=(h / 'vposer_fit').exists(),
                   draft_keyframes_abc=dict(stage_dir=str(st), keyframes=kf) if kf else None,
                   optimized_renders=(h / 'keyframe_renders/optimized/camera.json').exists(), video=(h / 'video_gen/ref2va_silent.mp4').exists(),
                   gvhmr=any((h / 'video_gen').glob('gvhmr_astra*/calib')) if (h / 'video_gen').exists() else False,
                   video_chain=dict(chain_dir=str(ch), video_keyframes=vk, motion_fit=(ch / 'motion_fit/motion_fit.npz').exists()) if ch.exists() else None,
                   chain_variants=[p.name for p in ch.parent.glob(hid + '_*') if p.is_dir()] if ch.parent.exists() else [])
        from hsi.vposer_fit_diagnostics import summary as fit_summary
        reports={p.parent.name:dict(fit_summary(read(p)),report=str(p)) for p in (st/'optimization').glob('kf_*/fit_regression.json')}
        if reports:out['first_fit_numeric_comparison']=reports
        choices={p.parents[1].name:read(p) for p in (st/'optimization').glob('kf_*/fit_candidates/status.json')}
        if choices:out['first_fit_candidates']=choices
        try:   # draft verdict for the redraft policy (redraft_hypothesis when failed or best_effort)
            o = read(h / 'outcome.json') if (h / 'outcome.json').exists() else {}; v = read(h / 'validation.json') if (h / 'validation.json').exists() else {}
            out['draft_check'] = dict(outcome=o.get('status'), verification_passed=v.get('passed'), best_effort=(h / 'best_effort.json').exists(),
                                      redrafted=bool(o.get('redraft')), attempts=o.get('attempts'))
            if v.get('plan_check'):out['draft_check']['plan_check_decision']=v['plan_check']['decision']
            from hsi.interaction_planner.replan import report, required
            rp=report(h)
            if rp:out['plan_replan']=rp
            if v.get('next_action')=='reject_hypothesis':
                out['draft_check']['replan_required']=required(h) and (rp or {}).get('status') not in ('abandoned','replacement_planned')
            config=read(h/'run_config.json') if (h/'run_config.json').exists() else {}
            if config.get('replan_parent'):out['replanned_from']=config['replan_parent'];out['plan']=str(h/'planner/interaction_plan.json')
            from hsi.guided_motion.fixed_pose_policy import local_repair, queue_key, repair_queue
            from hsi.guided_motion.surface_repair_policy import pending as surface_pending
            if v.get('policy') or v.get('surface_repair_policy') or v.get('local_first_policy'):
                out['draft_check'].update(next_action=v.get('next_action'), whole_draft_retry_allowed=v.get('whole_draft_retry_allowed'),
                    fixed_pose_repair_required=local_repair(v), fixed_pose_frames=(v.get('fixed_pose_repairs') or {}).get('frames'),
                    strategy_conflict=v.get('strategy_conflict'))
                if v.get('plan_rejection'):out['draft_check']['plan_rejection']=v['plan_rejection']
                out['draft_check']['surface_repair_required'] = surface_pending(v)
                out['surface_repairs'] = v.get('surface_repairs')
                out['draft_check']['surface_quality_status'] = v.get('surface_quality_status')
                out['draft_check'].update(scene_in_body_check_enabled=v.get('scene_in_body_check_enabled'),scene_collision_status=v.get('scene_collision_status'),severe_scene_collision_frames=v.get('severe_scene_collision_frames',[]))
                out['surface_distance_exceptions'] = v.get('surface_distance_exceptions') or []
                out['fixed_pose_repairs'] = (self.s.get('fixed_pose_repairs') or {}).get(hid)
                if local_repair(v):
                    out['draft_check'].update(contact_pose_repair_required=True, contact_pose_frames=repair_queue(v)['frames'])
                    out[queue_key(v)] = (self.s.get(queue_key(v)) or {}).get(hid)
        except Exception as e: out['draft_check'] = dict(error=str(e)[:200])
        return out

    def brief(self, plan_chars=6000):
        """What the director sees: the plan (PLAN.md), the action, every hypothesis's stage state, the artifacts so far."""
        pm = self.example_dir / 'planner/PLAN.md'; act = self.example_dir / 'action.txt'
        modes = [dict(id=m.get('id'), name=m.get('name'), mechanism=str(m.get('mechanism', ''))[:400]) for m in read(self.plan).get('interaction_modes', [])] if self.planned() else []
        return dict(key=self.s['key'], example=self.s['example'], planned=self.planned(), workflow_agent=self.s.get('workflow_agent'), search_mode=self.s.get('search_mode'), stop_after=self.s.get('stop_after'), action=act.read_text().strip() if act.exists() else None,
                    plan_md=(pm.read_text()[:plan_chars] if pm.exists() else None), interaction_modes=modes,
                    hypotheses={h: self.hyp_state(h) for h in self.hypotheses()}, artifacts=self.s['artifacts'][-40:],
                    scores=self.scores()[-30:], rule_pick=self.rule_pick())   # a resumed run sees its scores and the current pick

    def add(self, kind, path, tool, call_dir, **meta):
        import fcntl
        with LOCK, open(self.f.with_suffix('.json.lock'), 'a') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)   # the id is numbered from the on-disk list, so the read-number-write must be one critical section
            try: self.s['artifacts'] = read(self.f)['artifacts']   # every Caller holds its own snapshot; re-read so no concurrent add is lost
            except Exception: pass
            a = dict(id=f"{kind}{len(self.s['artifacts']) + 1}", kind=kind, path=str(path), tool=tool, call_dir=str(call_dir), **meta)
            self.s['artifacts'].append(a)
            t = self.f.with_suffix(f'.json.tmp{os.getpid()}'); t.write_text(json.dumps(self.s, indent=1, default=str)); t.replace(self.f); return a

    # ---- scores and the rule pick -------------------
    def scores(self):
        """every scored motion: [{hypothesis, motion, geo_100, source, tool, case}] from 'score' artifacts and scored motion artifacts"""
        out = {}
        for a in self.s['artifacts']:
            sc = a.get('score') if a.get('kind') in ('score', 'motion') else None
            if not isinstance(sc, dict) or sc.get('geo_100') is None: continue
            out[a['path']] = dict(hypothesis=a.get('hypothesis'), motion=a['path'], geo_100=sc.get('geo_100'), tool=a.get('tool'),
                                  case=a.get('case'), source=a.get('source'), artifact=a.get('id'))   # the last score of a motion wins
        return list(out.values())

    def rule_pick(self):
        """per hypothesis: the motion with the highest GEO/100. Written by agent.py at the end of every run (final_auto.json)."""
        pick = {}
        for h in sorted({s['hypothesis'] for s in self.scores() if s.get('hypothesis')}):
            c = [s for s in self.scores() if s['hypothesis'] == h]; top = max(c, key=lambda s: s['geo_100'])
            pick[h] = dict(motion=top['motion'], geo_100=top['geo_100'], tool=top['tool'], case=top['case'], candidates=len(c), rule='highest GEO')
            if h in (self.s.get('fixed_pose_repairs') or {}):pick[h]['fixed_pose_repairs'] = self.s['fixed_pose_repairs'][h]
            if h in (self.s.get('contact_pose_repairs') or {}):pick[h]['contact_pose_repairs'] = self.s['contact_pose_repairs'][h]
            vpath = self.hyp(h) / 'validation.json'
            if vpath.exists():
                exceptions = read(vpath).get('surface_distance_exceptions')
                if exceptions:pick[h]['surface_distance_exceptions'] = exceptions
        return pick
