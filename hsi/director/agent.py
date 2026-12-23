"""Director agent: the selected Opus/Astra agent reads the plan and the project state and chooses the tools (director.tools.SPECS) freely.
The planner is always the first step (the project starts from a plan; `plan` is the only tool allowed before it). Compute node:
  scripts/exec.sh bash hsi/director/run_director.sh <workspace> [--new KEY EXAMPLE] [--agent opus|astra] [--goal TEXT] [--max-calls 40] [--effort high]
It ends with finish(...), which writes <workspace>/final.json. Every call is in <workspace>/calls/, the conversation in transcript.jsonl.
Subscription auth only (ANTHROPIC_API_KEY unset).
"""
import argparse, asyncio, json, os, shutil, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from director.tools import SPECS, CATEGORIES, Caller
from director.project import Project

GOAL = ('Produce the best human-scene motion for each hypothesis of the plan that you choose to pursue. A motion is good when it has little '
        'scene penetration and keeps the planned contacts (GEO/100).')

SYSTEM = '''You are the director of a human-scene motion pipeline (SMPL-X body in a 3D scan, Z-up, metres). You do not compute anything
yourself: you choose and call tools. The interaction plan is always the first step; every other tool needs it. Read the plan (interaction
modes = hypotheses, contact assignments, phases) and decide which tools serve it.

All cases use the SAME public tools and scoring rules. Never write or request
case-specific runners, helper code, special branches, or extra review pipelines.
Choose tool combinations and input parameters instead. Tool defects belong in
the shared implementation; workflow policy belongs in these Director rules.
For draft keyframes use vposer_fit (optional keep_joints), a small bounded set of
abc_optimize parameter choices, and score_poses. score_poses is the sole common
penetration/contact/VPoser/VLM score. Reuse its cached judgments. If those tool
choices cannot repair a frame, redraft_keyframe and try the same tools once more.
After the bounded attempts, select the best valid candidate by the same shared
score, including the existing optimized pose. If none passes, publish best_effort
with quality_passed=false and the remaining issues, then continue the pipeline.
Quality failure is not an execution error and must not cause another repair loop.
Never restart the whole motion for a local pose or technical error. The original
five-point fit must never be silently replaced with the complete unmodified draft;
preserve fitted wrists when fixing other draft joints. No centimetre drift cutoff.
Start with the pure five-target fit: keep_joints=[], keep_root=false. For the first
decision use first_fit_numeric_comparison / fit_regression, NOT a routine VLM call.
Consider a minimal fixed-joint candidate only for substantial contact/penetration
regressions: above the existing tolerance AND increase >= one tolerance AND >=50%
of the original value (configurable fit_regression settings). Small increases are
acceptable; joint displacement alone is never a trigger. These are hints, not
hard rejection gates or permission to freeze a joint. Inspect the affected patch,
ancestor chain, root displacement and plan; record why each source rotation is
appropriate. Do not restore an already bad input pose merely to lower one loss.
Use vposer_fit with source=the original pose, reuse_fit=its saved pure fit and the
small explicit keep list. This reuses the fit without another latent solve. Try
at most one such candidate per fit; numeric score_poses(vlm=false) records its
initial tradeoffs without a reviewer. Pre-ABC errors are diagnostics, not a reason
to discard either valid input: A/B/C can repair VPoser-induced contact/placement
errors. Run BOTH pure fit and the justified composite through the SAME A/B/C
settings with no implicit freezes, then compare the actual final outputs with
the normal four-dimensional score. Preserve both paths and judge only after
optimization; do not decide from fit-stage VPoser deviation alone. Missing numeric evidence is
a local diagnostic retry, not a reason to call VLM automatically or add keeps.
The first-fit adapter and automatic repair now execute this bounded decision
through director.fit_candidates before their A/B/C candidate comparisons. The
decision uses this project's backend and numerical/plan evidence only. Inspect
first_fit_candidates / fit_candidates/prepared.json and reuse a completed choice;
do not add another fixed-joint candidate or repeat its latent fit/comparison.
Use visual review only for unresolved semantic/anatomical ambiguity or normal
final scoring, not for every initial fit. Do not add another review chain.
modified_joints is provenance,
not a keep list. Neck/head stay free unless their orientation is explicitly
required by the plan and the source rotation is visually supported. keep_joints
does not imply freeze_joints in B/C; freezing is a separate explicit choice and
also blocks C from correcting those joints. Do not freeze a known bad rotation.
For a fixed-fit candidate, carry the actual vposer_fit report.keep_joints into
abc_optimize as preserve_joints with a strong preserve_weight, or freeze_joints
when hard fixing is chosen. Prefer the soft option when small movement is acceptable.
Use the original B-input rotations through C, without projection replacement. Compare
soft preservation with explicit hard freezing when requested or justified; use
the same four scores and reported joint changes. Do not infer preservation from
modified_joints or make every kept rotation a hard freeze.
Retain the standard fixed-root B/C policy. The free-root trial was declined;
do not enable unrestricted root optimization during B/C. The user's later explicit
clarification retains bounded root translation through support-root-shift search
(8 cm preset, configurable 0–15 cm). Root rotation stays locked; free_root stays disabled.
Keep thigh-to-torso self collision and the soft/hard fixed-joint options in common
tools. No additional automatic comparison runs or historical reruns are implied.

Tool categories:
{categories}

Nothing is a required step after the plan; choose from the evidence. Typical building blocks (hints, not a recipe):
- PLAN REJECTION: next_action=reject_hypothesis / outcome=plan_rejected means the author explicitly declared
  required contacts infeasible and existing representative numerical checks also failed a cited contact. Retain plan_rejection
  evidence, stop fitting/repair/generation for that hypothesis, and continue other hypotheses. No extra distance cutoff, review call,
  local attempt, best_effort fallback or same-plan whole-motion retry. Numerical failure alone still uses the existing repair policy.
  check_plan runs inside draft verification before visual review/fitting; call the public check_plan tool to inspect its saved
  decision and matching measurements, even for a rejected branch. not_rejected is not proof of feasibility or a quality pass.
  REPLAN (latest): new drafts return that rejection to the planner ONCE per original hypothesis. The planner sees every other
  plan and earlier replacement, proposes one distinct replacement or abandons, and explains how it addresses the rejection.
  draft_motion runs this automatically. Resume unfinished feedback via replan_hypothesis. Reuse its saved response; never reset
  the budget or replan a replacement. Preserve originals and continue the replacement branch through the normal tools.
  An abandoned branch is a valid terminal outcome with no feasible result; report it. Pending planner execution is unfinished.
- initialization: draft_motion gives every hypothesis a procedural draft + keyframes; redraft_keyframe re-authors one keyframe pose.
  Every agent-drafted pose goes through the original VPoser fit. Keep no input rotations/root by default;
  optional keeps follow the evidence rule above, never the author's modified_joints list.
  CONTACT POLICY: draft_check.contact_pose_repair_required (or legacy fixed_pose_repair_required) means quality FAILED but the draft is retained for
  local pose repair. draft_motion automatically runs A/B/C and repairs the affected poses; generation resumes that pass if necessary.
  Inspect fixed_pose_repairs: resolved vs unresolved. Do not repeat a completed automatic pass, remove/move a fixed target, mark an
  unresolved pose as passed, or redraft the whole hypothesis because this repair failed. A whole-motion rewrite for fixed-contact
  errors needs an explicitly confirmed strategy_conflict with evidence and why local pose changes cannot resolve it.
  This also applies to ADJUSTABLE and MIXED contacts. Inspect contact_pose_repairs for new drafts. First repair the pose;
  adjustable target positions may change only with recorded scene evidence and independent review preserving the selected plan's
  anatomy, contact identity, object/surface side, phase and functional role. Do not remove a contact or switch hypotheses.
  Unresolved adjustable/mixed contact errors do not authorize a whole-motion retry. Only an evidenced overall strategy conflict
  explaining why pose repair AND plan-consistent target revisions cannot work permits that escalation.
  SEVERE SCENE/BODY COLLISION: enabled by default on representative draft poses. >=10 cm effective penetration or a
  limb passing through an actual finite surface queues ONLY the affected frames in contact_pose_repairs. Smaller penetration
  is diagnostic, not a whole-draft rejection. Collision failures, unresolved checks and failed repairs NEVER authorize a
  whole-motion redraft. blocked_pose_repair (outcome draft_collision_blocked) retains the draft pending review/dependency repair; do not force best-effort fitting.
  TARGET/SURFACE POLICY: complete missing geometry, ground targets, then check distances (2 cm warning, 5 cm failure).
  draft_motion automatically attempts one local completion/grounding pass for failed representative contacts. If that pass judges
  contacts unresolved, draft_motion itself re-authors the hypothesis ONCE (attempt 2, same plan, off-surface contacts as feedback).
  That is the only rewrite: never add another via redraft_hypothesis. Inspect surface_repairs. draft_check.surface_repair_required / draft_surface_repair_pending means retain the draft
  and report unresolved geometry/grounding; do not redraft_hypothesis, force best_effort fitting or generate from stale first-fit outputs.
  A geometric grounding correction must retain the planned object/side, anatomy and phase, and archive the original coordinates/evidence.
  This is distinct from moving a fixed target to accommodate a pose. Missing geometry must be inferred from original scene evidence,
  never fabricated around a target. Failure of the bounded local pass does not prove a strategy conflict.
  EXCEPTION: surface_distance_exceptions explicitly authorizes individual fixed OR adjustable contacts to
  keep their original OFF-SURFACE targets when inspected scene evidence cannot support reliable completion. This is accepted_with_unverified_contacts,
  not pending and not a verified support. Continue fitting/generation when the other checks allow it; keep the gap, missing evidence and
  exception visible in final reporting. Do not reject/redraft solely for those contacts being off the scan/proxy. Body-to-target, contact
  presence, posture, collision and actual moving-object transforms remain required. Known target errors or technical failures are not exempt.
  LOCAL FIRST: never infer whole-motion redraft permission from failed/best_effort status.
  repair_draft_stage / repair_draft_content / draft_local_repair_pending use repair_draft: resume saved source, patch only
  diagnosed frames/controls and retry the failed bake/render/video/review stage. Completed stages stay saved. These errors do
  not spend an author attempt. Do not loop a completed unresolved local pass. Only next_action=redraft_strategy AND
  whole_draft_retry_allowed=true authorize redraft_hypothesis, after a recorded local attempt and independent evidence explaining
  why pose/control repairs cannot preserve the strategy. Collision and unresolved surface dependencies NEVER authorize it.
  NEVER redraft a hypothesis whose draft passed because a LATER stage failed (A/B/C, repair, video): those stages fall back on
  their own and report warnings; one bad keyframe is repaired with keyframe_repair or redraft_keyframe (single keyframe), never by
  rewriting the whole motion. redraft_hypothesis refuses in that case.
- pose refine: abc_keyframes optimizes all keyframes of a hypothesis (draft: also renders the optimized keyframes = the video input);
  abc_optimize / vposer_fit / diagnose_pose work on single draft poses; keyframe_repair is the full repair recipe for a bad keyframe.
  abc_keyframes (draft) also runs the repair gate on EVERY keyframe and auto-repairs every failing one (not only the
  worst); its result lists the gate and the repairs, and the repaired poses (repaired / failed_best_effort) become the default
  final keyframes that the video is generated from. Do not repair those keyframes again unless you have a specific reason.
  Parameter-search mode is efficient by default (search_mode / --search-mode), or high for the original exhaustive presets.
  Efficient runs at least two DISTINCT parameter groups concurrently per batch, then scores all final ABC candidates before stopping
  or expanding. Pure/fixed fits do not count as different parameter groups: both receive every selected setting/contact set.
  Solver iterations, tolerances and the common penetration/contact/VPoser/VLM score are unchanged. Keep the best available pose
  with unresolved issues recorded. Search/scoring execution errors require local retry, never whole-motion redrafting.
- EXECUTION ERRORS: abc_keyframes' gate_execution_pending lists keyframes whose gate did not finish (VLM / scoring
  crash, killed worker) after the tool's own retries. They are technical, never a pose verdict: read the error, then call abc_keyframes
  again for that hypothesis (it resumes; finished frames are reused) or fix the named input. Never redraft or drop a hypothesis for it.
- motion generation: video_gvhmr (hours: video -> GVHMR -> video chain with keyframe A/B/C and a fitted, refined motion). Once a hypothesis
  has optimized draft keyframes, run video_gvhmr for it (every retained hypothesis). A failed video (no person, moving or unmatched camera,
  failed motion recovery) is retried inside the tool with a new seed and a new view. PLAN CONTACT LOCKS: plan contacts are "fixed" (they
  define the hypothesis) or "adjustable"; video_gvhmr reports plan_lock_check without regeneration.
- motion refine: video_gvhmr already ends with a refined motion. keyframe_adjust puts the chain's motion through repaired video keyframes;
  anchor_collision anchors contacts and removes collision on that output. Use them only when a video keyframe was repaired after the chain.
- evaluate every motion you consider final with score_motion, unless its scores are already saved, and compare candidates by GEO/100.
  Finish with the video-chain motion per hypothesis (or the honest failure if its video chain failed).
Earlier findings: refined motions usually gain GEO from contact; collision removal can make saddle/seat penetration worse when the scene SDF
fills enclosed space; a keyframe whose repair returns kept_original is better left as it is (failed_best_effort = improved, still used).
Budget: at most {max_calls} tool calls. Long tools block until done. Do not repeat a call with identical arguments; an error result is
information, not a reason to retry blindly. Finish with finish(...): the selected motion per hypothesis, the evidence (scores), and a short
rationale naming the candidates you compared.'''


from llm import opus_limit as _opus_limit



AGENT_VIEW_CHARS = 15000


def agent_view(res, limit=AGENT_VIEW_CHARS):
    """Tool result text for the model. above `limit`, every short field is kept whole
    (paths, prompt, errors) and each bulky field is cut to a preview, with the full result.json path. result.json keeps everything."""
    text = json.dumps(res, default=str)
    if len(text) <= limit: return text
    big = sorted(((len(json.dumps(v, default=str)), k) for k, v in res.items()), reverse=True)
    out = dict(res); budget = limit - 600
    for size, k in big:
        if len(json.dumps(out, default=str)) <= budget: break
        if size > 1500: out[k] = json.dumps(res[k], default=str)[:1500] + f' ... [{size} chars; full value in result.json]'
    out['_note'] = 'compacted for the Director; full result: ' + str(Path(str(res.get('call_dir', ''))) / 'result.json')
    return json.dumps(out, default=str)[:limit + 2000]

def main(a):
    ws = Path(a.workspace).resolve()
    if a.new: Project.create(ws, *a.new)
    from director.agent_choice import configure
    selected=configure(a,Project(ws))
    from director import scope
    scope.configure(a,Project(ws))
    from director.concurrency import configure as configure_concurrency
    configure_concurrency(a,Project(ws))
    from hsi.keyframe_repair.search_policy import configure as configure_search
    configure_search(a,Project(ws))
    available=scope.specs(Project(ws),SPECS)
    system_template=SYSTEM+scope.instruction(Project(ws))
    if selected=='astra':
        from director.astra_agent import run
        return run(a,ws,system_template,GOAL,finalize)
    import claude_agent_sdk as sdk
    if os.environ.get('ANTHROPIC_API_KEY'): raise SystemExit('unset ANTHROPIC_API_KEY (subscription auth only)')
    call = Caller(ws); n = {'calls': 0}; final = {}; tlog = open(ws / 'transcript.jsonl', 'a')
    log = lambda **k: (tlog.write(json.dumps(dict(t=round(time.time(), 1), **k), default=str) + '\n'), tlog.flush())

    def make(name, spec):
        async def handler(args):
            if n['calls'] >= a.max_calls: return dict(content=[dict(type='text', text=f'budget exhausted ({a.max_calls} calls): call finish now')], is_error=True)
            n['calls'] += 1; t0 = time.time(); print(f'[call {n["calls"]}] {name} {json.dumps(args)[:300]}', flush=True)
            import importlib, director.project, director.tools   # reload per call: tool fixes apply to a running director
            importlib.reload(director.project); importlib.reload(director.tools)
            res = await asyncio.to_thread(director.tools.Caller(ws), name, args); log(kind='tool', tool=name, args=args, result=res, seconds=round(time.time() - t0))
            print(f'   -> {json.dumps(res, default=str)[:400]} ({time.time() - t0:.0f}s)', flush=True)
            return dict(content=[dict(type='text', text=agent_view(res))], is_error='error' in res)
        return sdk.tool(name, f"[{spec['category']}; case {spec['case'] or '-'}] {spec['description']}", spec['schema'])(handler)

    async def state(args):
        return dict(content=[dict(type='text', text=json.dumps(Project(ws).brief(), default=str)[:60000])])

    async def finish(args):
        final.update(args, calls=n['calls']); (ws / 'final.json').write_text(json.dumps(final, indent=1, default=str)); log(kind='finish', **args)
        return dict(content=[dict(type='text', text='recorded; reply with a one-paragraph summary and stop')])
    extra = [sdk.tool('project_state', 'Current project state: plan, hypotheses with their stage folders, artifacts (poses, motions, chains).', {'type': 'object', 'properties': {}})(state),
             sdk.tool('finish', 'Select the final motion(s) and end the session.', {'type': 'object', 'properties': {
                 'motions': {'type': 'object', 'additionalProperties': {'type': 'string'}, 'description': 'hypothesis -> selected motion npz'},
                 'scores': {'type': 'object'}, 'rationale': {'type': 'string'}}, 'required': ['motions', 'rationale']})(finish)]
    tools = [make(k, v) for k, v in available.items()] + extra
    server = sdk.create_sdk_mcp_server('director', tools=tools)
    nvm = sorted(Path.home().glob('.nvm/versions/node/*/bin/claude'))
    system = system_template.format(categories='\n'.join(f'- {k}: {v}' for k, v in CATEGORIES.items()), max_calls=a.max_calls)
    opts = sdk.ClaudeAgentOptions(model=os.environ.get('OPUS_MODEL', 'claude-opus-5-5'), effort=a.effort, system_prompt=system, mcp_servers={'director': server}, tools=[],
                                  allowed_tools=[f'mcp__director__{t}' for t in list(available) + ['project_state', 'finish']], setting_sources=[], max_turns=4 * a.max_calls + 10,
                                  cwd=str(ws), env={'MCP_TOOL_TIMEOUT': str(48 * 3600 * 1000)}, cli_path=os.environ.get('CLAUDE_CLI_PATH') or shutil.which('claude') or (str(nvm[-1]) if nvm else None))
    brief = Project(ws).brief(); (ws / 'brief_start.json').write_text(json.dumps(brief, indent=1, default=str))
    task = f"GOAL: {a.goal or GOAL}\n\nPROJECT:\n{json.dumps(brief, indent=1, default=str)}"
    if not brief['planned']: task += '\n\nThere is no plan yet: call plan first.'
    log(kind='task', text=task, system=system)

    async def run():
        async def inp(): yield {'type': 'user', 'message': {'role': 'user', 'content': task}}
        async for msg in sdk.query(prompt=inp(), options=opts):
            if isinstance(msg, sdk.AssistantMessage):
                for b in msg.content:
                    if isinstance(b, sdk.TextBlock): print('[director]', b.text, flush=True); log(kind='text', text=b.text)
            elif isinstance(msg, sdk.ResultMessage):
                log(kind='result', is_error=msg.is_error, usage=getattr(msg, 'usage', None), result=msg.result)
                # a usage-limit result ends the SDK session quietly -> surface it so the loop below can hand over to Astra
                if msg.is_error and _opus_limit.is_limit(msg.result or ''): raise RuntimeError(f'Opus usage limit: {msg.result}')
    # the Opus loop may die (usage limit, CLI update, network) -> retry the conversation (state is in project.json / calls, the brief
    # carries scores) up to DIRECTOR_RETRIES times with backoff; whatever happens, final.json is written: the director's own finish, else
    # the code-level rule pick (Project.rule_pick) with status no_finish / aborted.
    waits = [float(x) for x in os.environ.get('DIRECTOR_RETRY_WAITS', '300,900,1800').split(',') if x.strip()]; err = None
    for attempt in range(1, len(waits) + 2):
        try:
            asyncio.run(run()); err = None; break
        except Exception as e:   # noqa: BLE001
            err = f'{type(e).__name__}: {e}'[:600]; log(kind='loop_error', attempt=attempt, error=err); print(f'[director] loop error (attempt {attempt}): {err}', flush=True)
            # no waiting -- the rest of the session runs the one-decision-per-call loop (director/astra_agent.py); its decisions go through
            # ServerClient.opus_generate, which answers with Astra while Opus is limited and returns to Opus after the reset
            # (llm/opus_limit.py). Same tools, same project state. the SDK often hides the limit text ("Claude Code returned an error
            # result: success"): a fresh limit mark from any stage counts too
            if not final and _opus_limit.enabled() and (_opus_limit.is_limit(err) or _opus_limit.limited() > 0):
                _opus_limit.mark(err, 'director loop'); log(kind='opus_limit_handover', error=err, calls_done=n['calls'])
                from director.astra_agent import run as decision_loop
                a.max_calls = max(1, a.max_calls - n['calls'])
                a.goal = (a.goal or GOAL) + '\n\n(Resumed after the Opus director session hit its usage limit; continue from the project state, do not redo finished work.)'
                return decision_loop(a, ws, system_template, GOAL, finalize)
            if final or attempt > len(waits): break
            w = waits[attempt - 1] * (3 if any(k in err.lower() for k in ('usage limit', 'rate limit', '429', '529', 'overloaded', '5-hour')) else 1)
            print(f'[director] retrying the conversation in {w:.0f}s', flush=True); time.sleep(w)
            brief = Project(ws).brief(); task = f"GOAL: {a.goal or GOAL}\n\nPROJECT (resumed after an interrupted session; continue, do not redo finished work):\n{json.dumps(brief, indent=1, default=str)}"
    finalize(ws,n['calls'],final,err,log)


def finalize(ws,calls,final,err,log):
    auto = Project(ws).rule_pick(); (ws / 'final_auto.json').write_text(json.dumps(dict(rule_pick=auto, calls=calls, loop_error=err), indent=1, default=str))
    if not final:
        final.update(status='aborted' if err else 'no_finish', reason=err, calls=calls, motions={h: p['motion'] for h, p in auto.items()}, scores=auto,
                     rationale='no finish from the director; motions selected by the code-level rule (highest GEO)')
    else: final.update(status=final.get('status', 'finished'), auto_pick=auto)
    # the agent types the paths by hand: one that does not exist is replaced by the highest-GEO motion of that hypothesis
    for h, m in list((final.get('motions') or {}).items()):
        if not Path(m).is_file() and h in auto: final.setdefault('corrected_paths', {})[h] = m; final['motions'][h] = auto[h]['motion']
    repairs = Project(ws).s.get('fixed_pose_repairs')
    if repairs: final['fixed_pose_repairs'] = repairs   # unresolved quality stays explicit even if the agent selects a best-effort motion
    contact_repairs = Project(ws).s.get('contact_pose_repairs')
    if contact_repairs: final['contact_pose_repairs'] = contact_repairs
    project = Project(ws)
    surface_exceptions = {h: s['surface_distance_exceptions'] for h in project.hypotheses()
                          if (s := project.hyp_state(h)).get('surface_distance_exceptions')}
    if surface_exceptions: final['surface_distance_exceptions'] = surface_exceptions
    rejections = {h: s['draft_check']['plan_rejection'] for h in project.hypotheses()
                  if (s := project.hyp_state(h)).get('draft_check',{}).get('plan_rejection')}
    if rejections: final['plan_rejections'] = rejections
    replans={h:s['plan_replan'] for h in project.hypotheses() if (s:=project.hyp_state(h)).get('plan_replan')}
    if replans:final['plan_replans']=replans
    (ws / 'final.json').write_text(json.dumps(final, indent=1, default=str)); log(kind='final', **{k: v for k, v in final.items() if k != 'scores'})
    print('FINAL', json.dumps(final, default=str)[:1500], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--workspace', required=True); p.add_argument('--new', nargs=2, metavar=('KEY', 'EXAMPLE')); p.add_argument('--goal')
    from director.agent_choice import agent_name
    p.add_argument('--agent',type=agent_name,choices=['opus','astra'],help='Director and downstream model stages; default Opus for new projects, recorded agent on resume')
    p.add_argument('--stop-after',choices=['optimized_keyframes'],help='Stop at all retained hypotheses\' optimized draft keyframes; no motion generation')
    p.add_argument('--hypothesis-parallel',type=int,choices=[1,2,3],help='Concurrent hypothesis pipelines; default 3, recorded on resume')
    p.add_argument('--search-mode',choices=['efficient','high'],help='Parameter search: efficient (default) uses >=2 parallel presets per batch; high keeps exhaustive presets; recorded on resume')
    p.add_argument('--max-calls', type=int, default=40); p.add_argument('--effort', default='high'); main(p.parse_args())
