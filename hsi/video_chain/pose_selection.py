"""Resolve the selected pose and its actual execution stage; filenames are not proof of C."""
import json
from pathlib import Path
import numpy as np


def resolve_pose(work, summary=None):
    work=Path(work);row=dict(summary or {});issues=[]
    if (work/'run.json').exists():row.update(json.loads((work/'run.json').read_text()))
    manifest=json.loads((work/'selected_pose.json').read_text()) if (work/'selected_pose.json').exists() else {}
    stage=manifest.get('final_stage',row.get('final_stage','unknown'))
    declared=manifest.get('path')
    candidates=[]
    if declared:candidates.append(work/declared)
    candidates.extend([work/'optimized.npz'])
    if stage in {'A','B','C'}:candidates.append(work/f'stage_{stage}.npz')
    candidates.extend([work/'stage_C.npz',work/'aligned_input.npz'])
    chosen=next((p for p in candidates if p.is_file()),None)
    if chosen is None:return dict(path=None,final_stage='missing',stage_c_executed=False,usable=False,execution_status='missing',issues=['No selected pose or input exists'])
    if chosen.name=='aligned_input.npz':
        if stage not in {'input','unknown'}:issues.append('Declared result missing; using the saved input')
        stage='input'
    with np.load(chosen,allow_pickle=True) as data:
        marker=str(data['fallback_from_stage'].item()) if 'fallback_from_stage' in data else None
    if marker:
        if stage not in {marker,'unknown'}:issues.append('Fallback marker disagrees with declared stage')
        stage=marker
    # Old compatibility aliases may carry the only fallback marker.
    alias=work/'stage_C.npz'
    if stage=='C' and alias.is_file():
        with np.load(alias,allow_pickle=True) as data:
            if 'fallback_from_stage' in data:
                stage=str(data['fallback_from_stage'].item());issues.append('Stage C filename contains a fallback pose')
    if stage=='C' and row.get('stage_c_executed') is False:
        stage='unknown';issues.append('C execution explicitly false; selected pose cannot be certified as C')
    actual_c=stage=='C'
    preserved=row.get('status')=='preserved_no_operational_contacts'
    return dict(path=str(chosen),final_stage=stage,stage_c_executed=actual_c,usable=True,
                execution_status='optimized' if actual_c else 'preserved_input' if preserved else 'fallback' if stage in {'input','A','B'} else 'unverified_stage',
                fallback=not actual_c,issues=issues)


def write_selection(work, stage, row):
    work=Path(work)
    value=dict(path='optimized.npz',final_stage=stage,stage_c_executed=stage=='C',execution_status=row['execution_status'])
    (work/'selected_pose.json').write_text(json.dumps(value,indent=2)+'\n')


def chain_status(chain):
    chain=Path(chain);summary=json.loads((chain/'abc/summary.json').read_text())
    rows=[dict(video_frame=int(r['video_frame']),**resolve_pose(chain/'abc'/f"vf_{int(r['video_frame']):04d}",r)) for r in summary['keyframes']]
    motion=chain/'motion_fit/motion_refined.npz';checks=json.loads((chain/'keyframe_pass.json').read_text()) if (chain/'keyframe_pass.json').exists() else {}
    completed=bool(rows) and bool(summary.get('complete')) and all(r['usable'] for r in rows) and motion.exists()
    all_c=bool(rows) and all(r['stage_c_executed'] for r in rows)
    return dict(execution_complete=completed,status='completed' if completed and all_c and checks.get('ok') else 'best_effort' if completed else 'incomplete',
                all_keyframes_completed_c=all_c,keyframe_check_passed=checks.get('ok'),fallback_frames=[r['video_frame'] for r in rows if r.get('fallback')],
                selected_keyframes=rows,motion_refined_exists=motion.exists())


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--chain',type=Path,required=True);args=parser.parse_args()
    report=chain_status(args.chain);(args.chain/'chain_status.json').write_text(json.dumps(report,indent=2)+'\n')
    print('CHAIN_STATUS',report['status'],'fallback frames',report['fallback_frames'])
