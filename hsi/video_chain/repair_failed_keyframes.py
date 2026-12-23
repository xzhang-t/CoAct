"""Automatic repair of the video keyframes that fail keyframe_pass. Same tool as the draft's failing keyframes, keyframe_repair (VideoCase), per failing keyframe in parallel:
  1 bounded A/B/C parameter search (--param-search, efficient): config safe presets + the low-confidence contact sets (contacts the re-plan
    agent rated medium / low at weight x0.3, or left out; efficient_search.LOW_CONF_VARIANTS)
  2 still failing -> one re-authoring attempt where the agent repairs the POSE and the CONTACTS against the video frame (move a target,
    drop a contact the video does not show; fixed plan contacts only moved; agents.VIDEO_CONTACTS)
  3 the shared pose score picks among the original, the search and the re-authored candidates (never worse than the original)
Installs a chosen non-original pose as the keyframe's selected pose (abc/vf_N/selected_pose.json -> repaired.npz; keyframe_pass,
fit_motion_keyframes and pose_selection follow it) and its contact set when it changed (abc/vf_N/contacts.json, the A/B/C original kept
as contacts_before_repair.json; motion refine anchors on it). Writes <chain>/keyframe_repairs.json. Model calls: score VLM per batch,
the re-authoring author. Run inside the holder (srun); keyframe_pass again afterwards.
    python -m hsi.video_chain.repair_failed_keyframes <chain> [--frames 128,152] [--workers 2] (gvhmr env)"""
import hsi_paths
import argparse, concurrent.futures, json, os, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]


def jl(p): return json.loads(Path(p).read_text())


def repair(O, vf):
    out = O / 'keyframe_repair' / f'vf_{vf:04d}'; out.parent.mkdir(exist_ok=True); log = O / 'keyframe_repair' / f'vf_{vf:04d}.log'
    with log.open('a') as f:
        rc = subprocess.run(['bash', str(ROOT / 'hsi/keyframe_repair/run.sh'), str(O), str(vf), str(out), '--param-search'], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    s = jl(out / 'summary.json') if (out / 'summary.json').exists() else None
    return dict(vf=vf, returncode=rc, out=str(out), log=str(log), status=(s or {}).get('status'), chosen=((s or {}).get('chosen') or {}).get('id'))


def install(O, vf, row):
    out = Path(row['out']); s = jl(out / 'summary.json') if (out / 'summary.json').exists() else None
    ch = (s or {}).get('chosen') or {}; w = O / 'abc' / f'vf_{vf:04d}'
    if not s or not ch or ch.get('id') in (None, 'selected') or not (out / 'repaired.npz').exists():
        return dict(row, installed=False, reason='original kept' if s else 'no repair summary')
    # never install a pose on another body (the motion fit uses the video betas; a draft-betas pose lands 6-7 cm off)
    import numpy as np
    rb = np.load(out / 'repaired.npz', allow_pickle=True); ab = np.load(w / 'aligned_input.npz', allow_pickle=True)
    if 'betas' in rb.files and 'betas' in ab.files and not np.allclose(np.asarray(rb['betas']).ravel()[:10], np.asarray(ab['betas']).ravel()[:10], atol=1e-4):
        return dict(row, installed=False, reason='repaired pose has other body betas than the video body; not installed')
    shutil.copy2(out / 'repaired.npz', w / 'repaired.npz')
    sel = w / 'selected_pose.json'
    if sel.exists() and not (w / 'selected_pose_before_repair.json').exists(): shutil.copy2(sel, w / 'selected_pose_before_repair.json')
    stage = ch.get('stage') or 'C'
    sel.write_text(json.dumps(dict(path='repaired.npz', final_stage=stage, stage_c_executed=stage == 'C', execution_status='repaired',
                                   repair=str(out / 'summary.json'), chosen=ch.get('id'), contact_set=ch.get('contact_set')), indent=2) + '\n')
    cp = ch.get('contacts'); changed = bool(cp) and Path(cp).resolve() != (w / 'contacts.json').resolve() and jl(cp)['contacts'] != jl(w / 'contacts.json')['contacts']
    if changed:
        if not (w / 'contacts_before_repair.json').exists(): shutil.copy2(w / 'contacts.json', w / 'contacts_before_repair.json')
        shutil.copy2(cp, w / 'contacts.json')
    return dict(row, installed=True, stage=stage, contact_set=ch.get('contact_set'), contacts_changed=changed)


RETRY = ('needs_score_retry', 'needs_fit_candidate_retry', 'needs_search_retry')


def opus_paused():
    """the stop file llm/client.py honours (OPUS_STOP_FILE, default $HSI_RUN_DIR/.opus_stop), when it exists."""
    p = os.environ.get('OPUS_STOP_FILE', f'{hsi_paths.RUN_DIR}/.opus_stop'); return p if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('chain', type=Path); ap.add_argument('--frames'); ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args(); O = a.chain.resolve(); kp = jl(O / 'keyframe_pass.json')
    frames = [int(x) for x in a.frames.split(',')] if a.frames else [int(k['vf']) for k in kp['keyframes'] if not k['ok']]
    print('REPAIR_KEYFRAMES', frames, flush=True)
    if not frames: (O / 'keyframe_repairs.json').write_text(json.dumps(dict(frames=[], note='every keyframe passed'), indent=1)); return
    # the draft-target reruns were launched without the batch env, the 11-04 stop switch refused every scoring call, and each repair ended
    # needs_score_retry with the ORIGINAL pose kept -- silently . Now: (1) a paused Opus stops the chain before any repair; (2) an
    # incomplete repair (needs_*_retry) is retried once (keyframe_repair resumes its saved search); (3) still incomplete -> the chain stops
    # with the error, never continues on the original.
    if opus_paused(): sys.exit(f'REPAIR_BLOCKED Opus calls are paused by {opus_paused()} (OPUS_STOP_FILE); keyframe repair needs the score VLM. '
                               'Launch with the batch env (OPUS_STOP_FILE=<file>) or remove the switch.')
    with concurrent.futures.ThreadPoolExecutor(max(1, a.workers)) as ex: rows = list(ex.map(lambda v: repair(O, v), frames))
    again = [r['vf'] for r in rows if r['status'] in RETRY]
    if again:
        print('REPAIR_RETRY', again, flush=True)
        with concurrent.futures.ThreadPoolExecutor(max(1, a.workers)) as ex: redo = {r['vf']: r for r in ex.map(lambda v: repair(O, v), again)}
        rows = [redo.get(r['vf'], r) for r in rows]
    res = [install(O, r['vf'], r) for r in rows]
    (O / 'keyframe_repairs.json').write_text(json.dumps(dict(frames=frames, results=res), indent=1))
    for r in res: print('KEYFRAME_REPAIR', r['vf'], r['status'], r['chosen'], 'installed' if r['installed'] else r.get('reason'), flush=True)
    bad = [r for r in res if r['status'] in RETRY]
    if bad:
        err = {r['vf']: (jl(Path(r['out']) / 'summary.json').get('error') or '')[:300] for r in bad if (Path(r['out']) / 'summary.json').exists()}
        sys.exit(f'REPAIR_INCOMPLETE keyframes {[r["vf"] for r in bad]} still {[r["status"] for r in bad]} after one retry: {err}')


if __name__ == '__main__': main()
