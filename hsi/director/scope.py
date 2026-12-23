"""Explicit execution endpoint; shared by both Director model transports."""

KEYFRAME_TOOLS = frozenset(('plan','check_plan','replan_hypothesis','draft_motion','repair_draft','redraft_hypothesis',
    'abc_keyframes','abc_optimize','vposer_fit','diagnose_pose','score_poses','keyframe_repair','redraft_keyframe','context_photos'))


def configure(args, project):
    selected=getattr(args,'stop_after',None)
    if selected:
        project.s['stop_after']=selected
        project.save()


def require_allowed(project, tool, args):
    h=args.get('hypothesis')
    if h and (project.stage(h)/'PAUSED.json').exists() and tool != 'check_plan':
        raise ValueError(f'Hypothesis {h} is paused by the user; preserve its work until the user resumes it.')
    if project.s.get('stop_after')=='optimized_keyframes':
        if tool not in KEYFRAME_TOOLS or args.get('case','draft')!='draft':
            raise ValueError('This project stops at optimized draft keyframes; motion/video generation is outside its requested scope.')


def specs(project, all_specs):
    if project.s.get('stop_after')=='optimized_keyframes':
        return {k:v for k,v in all_specs.items() if k in KEYFRAME_TOOLS}
    return all_specs


def instruction(project):
    if project.s.get('stop_after')!='optimized_keyframes':return ''
    return '''\nCURRENT PROJECT ENDPOINT: optimized draft keyframes for EVERY retained
hypothesis (maximum three). This endpoint supersedes the motion-generation hints
above. Use fresh planning and draft authoring for a new project; on continuation,
reuse all completed same-run work. Complete first VPoser fit, A/B/C and the bounded
local repair path for the saved representative frames. Never drop a hypothesis or
frame to claim completion. No generated video/GVHMR, continuous refined
motion or extra target-refinement rounds. The procedural draft preview video is
still required. Finish with motions={{}} and the actual optimized keyframe paths,
repair overrides, remaining quality failures and surface exceptions. An input-only
optimization fallback is incomplete; repair that frame's failed stage locally.
'''
