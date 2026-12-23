"""Contact re-planning from the video.

  1 divergence draft phases re-timed to the video (piecewise linear through the keyframe matching) and compared with the geometry
                 contact episodes (video_chain/geometry_contact_proposals.py) in that interval: a phase whose planned support contacts
                 are not found on the same object near the planned target, or where still contacts appear that the plan does not have,
                 is divergent. Numbers only.
  2 semantic ONE agent call (astra by default, canonical_motion.model_stages.invoke) over the divergent phases with context: video
                 frames with the GVHMR hands / feet / knees marked, the draft's keyframe renders of those phases, the original plan,
                 the scene objects + surfaces, and a per-limb 3D table (height, nearest plan object, speed, geometry state). It first
                 explains how the video performs the action, then returns the revised SEMANTIC contact plan (part, object, surface,
                 function, frame range, continuity). No coordinates.
  3 grounding every revised contact: geometry episode (overlapping, then +-5 frames) -> per-frame camera-ray hits on that object ->
                 the plan's own target at that time only within 15 cm of the GVHMR limb -> no target ('scan_hole' / 'unresolved').
                 Deterministic; nothing is fabricated (see ground).
Writes <chain>/contact_replan/{divergence,semantic_plan,grounded_plan}.json + images; --page DIR builds the review page.
    python -m hsi.video_chain.contact_replan <chain> [--matching keyframe_calib.json] [--page DIR] (agent env)"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / 'hsi')]
COL = dict(left_sole=(34, 197, 94), right_sole=(14, 165, 233), left_palm=(245, 158, 11), right_palm=(232, 121, 249),
           left_knee_surface=(132, 204, 22), right_knee_surface=(56, 189, 248))
ABBR = dict(left_sole='LF', right_sole='RF', left_palm='LH', right_palm='RH', left_knee_surface='LK', right_knee_surface='RK')
FUNCTIONS = ('support', 'grasp', 'touch', 'brace', 'lean', 'push')


def jl(p): return json.loads(Path(p).read_text())


def author_samples(hyp):
    # an old procedural draft has no authoring/ (no scene samples); <hyp>/samples_source.txt names a draft of the SAME scan whose author
    # samples are used instead
    src = Path(hyp) / 'samples_source.txt'
    if not (Path(hyp) / 'authoring').exists() and src.exists(): hyp = Path(src.read_text().strip())
    att = sorted((Path(hyp) / 'authoring').glob('attempt_*'))[-1]
    r = (att / 'request.txt').read_text().partition('\nREQUEST:\n')[2]
    for cut in ('\nCURRENT-RUN', '\nREDRAFT'):
        i = r.find(cut); r = r[:i] if i >= 0 else r
    u = json.loads(r)['measurements']['uniform_view_samples']
    if isinstance(u, list):   # pre-11-04 drafts -- list of dicts without object ids -> object 'scene'
        return [dict(sample_id=x['sample_id'], object_id=x.get('object_id') or 'scene', world=np.asarray(x['world'], float)) for x in u]
    rows = u['rows']
    if rows and len(rows[0]) == 4:   # camera-grid drafts (SCENE_SAMPLES=view) -- [sample_id, uv, world, normal], no object id
        return [dict(sample_id=x[0], object_id='scene', world=np.asarray(x[2], float)) for x in rows]
    return [dict(sample_id=x[0], object_id=x[1], world=np.asarray(x[4], float)) for x in rows]


class Inputs:
    def __init__(self, chain, matching=None, proposals=None):
        self.O = Path(chain).resolve(); cfg = jl(self.O / 'audit_config.json'); self.hyp = Path(cfg['hypothesis_dir']); self.scene_assets = cfg.get('scene_assets')
        rc = jl(self.hyp / 'run_config.json'); self.ex = rc['example']; self.draft_frames = int(rc.get('draft_frames') or 120)
        self.plan = jl(self.hyp / 'planner/interaction_plan.json'); self.specs = jl(self.hyp / f'draft/{self.ex}/frame_specs.json')
        self.action = (Path(self.hyp).parents[1] / 'action.txt').read_text().strip() if (Path(self.hyp).parents[1] / 'action.txt').exists() else self.plan.get('action_summary', '')
        m = jl(matching or cfg['matching_file']); self.match = sorted((int(k['keyframe']), int(k['video_frame']), bool(k.get('low_confidence'))) for k in m['keyframes'])
        self.prop = jl(proposals or self.O / 'geometry_contacts_test/proposals.json'); self.cam = jl(self.O / 'video_audit/camera.json')
        self.T = len(next(iter(self.prop['frames'].values()))); self.samples = author_samples(self.hyp)
        self.SW = np.stack([s['world'] for s in self.samples]); self.parts = list(self.prop['frames'])
        self.surf_obj = {s['id']: s['object_id'] for s in self.plan.get('surfaces', [])}
        self.contact_surface = {}
        for c in self.plan.get('contacts', []):
            hs = {h.get('id'): h for h in c.get('hypotheses', [])}; h = hs.get(c.get('locked_hypothesis') or c.get('preferred_hypothesis')) or (c.get('hypotheses') or [{}])[0]
            self.contact_surface[c['id']] = h.get('surface_id') or h.get('target_surface') or h.get('surface')
        self.moving = moving_info(self)   # rotating assets (pedals)

    def d2v(self, f):
        """draft frame (1-based) -> video frame through the matched keyframes (piecewise linear, clamped)."""
        k = np.array([m[0] for m in self.match], float); v = np.array([m[1] for m in self.match], float)
        return int(round(float(np.interp(f, k, v))))

    def uv(self, P):
        W2C = np.asarray(self.cam['world_to_camera_opencv'], float); K = np.asarray(self.cam['K'], float)
        q = (np.asarray(P, float) @ W2C[:3, :3].T + W2C[:3, 3]) @ K.T; return q[..., :2] / q[..., 2:]

    def nearest_object(self, p):
        d = np.linalg.norm(self.SW - p, axis=1); i = int(d.argmin()); return self.samples[i]['object_id'], self.samples[i]['sample_id'], float(d[i])


# ------------------------------------------------------------------ 1 divergence
def divergence(I, near_m=.25):
    phases = {}
    for s in I.specs: phases.setdefault(s['phase_id'], []).append(s)
    eps = I.prop['episodes']; rows = []
    for pid, fs in phases.items():
        f0, f1 = fs[0]['frame'], fs[-1]['frame']; v0, v1 = I.d2v(f0), I.d2v(f1)
        planned = {}
        for s in fs:
            for c in s.get('contacts', []):
                if c.get('target_world') is None or c.get('feature') not in I.parts: continue
                planned.setdefault((c['feature'], c.get('id')), []).append((s['frame'], np.asarray(c['target_world'], float)))
        reasons = []; found = []
        for (part, cid), xs in planned.items():
            t = np.median([x[1] for x in xs], 0); obj = I.nearest_object(t)[0]
            a, b = I.d2v(xs[0][0]), I.d2v(xs[-1][0])
            hit = [e for e in eps if e['part'] == part and e['start'] <= b + 3 and e['end'] >= a - 3 and np.linalg.norm(np.subtract(e['target'], t)) <= near_m]
            # the draft's own targets of this contact (video frame of each draft frame, target) ride along -> video_keyframes uses them, the
            # video gives only the timing
            if hit: found.append(dict(part=part, contact=cid, episodes=[(e['start'], e['end'], e['object_id']) for e in hit], draft_object=obj,
                                      draft=[(I.d2v(fr), np.round(x, 4).tolist()) for fr, x in xs]))
            else: reasons.append(f"{part} ({cid}, on {obj}) not found in the video vf{a}-{b} within {near_m * 100:.0f} cm")
        planned_parts = {p for p, _ in planned}
        for e in eps:
            if e['start'] <= v1 and e['end'] >= v0 and e['part'] not in planned_parts and e['end'] - e['start'] >= 5 and 'knee' not in e['part']:
                reasons.append(f"video has a still {e['part']} contact on {e['object_id']} vf{e['start']}-{e['end']} the plan lacks")
        low = [k for k, v, lc in I.match if lc and f0 <= k <= f1]
        if low: reasons.append(f'low-confidence keyframe match {low}')
        rows.append(dict(phase=pid, draft_frames=[f0, f1], video_frames=[v0, v1], action=fs[0].get('action'), divergent=bool(reasons), reasons=reasons, found=found))
    return rows


# ------------------------------------------------------------------ images + 3D table
def frame_sheet(I, frames, out, cols=3, scale=.5):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 18); small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
    tiles = []
    for f in frames:
        im = Image.open(I.O / f'video_audit/frames/vf_{f:04d}.png').convert('RGB'); d = ImageDraw.Draw(im)
        for part in I.parts:
            u = I.prop['frames'][part][f]['uv']; c = COL.get(part, (255, 255, 255))
            d.ellipse([u[0] - 7, u[1] - 7, u[0] + 7, u[1] + 7], outline=c, width=3); d.text((u[0] + 8, u[1] - 9), ABBR.get(part, part[:2]), fill=c, font=small, stroke_width=2, stroke_fill='black')
        d.rectangle([0, 0, 120, 28], fill='black'); d.text((6, 4), f'VF {f}', fill='white', font=font)
        tiles.append(im.resize((int(im.width * scale), int(im.height * scale))))
    w, h = tiles[0].size; rows = (len(tiles) + cols - 1) // cols; sheet = Image.new('RGB', (w * cols, h * rows), 'black')
    for i, t in enumerate(tiles): sheet.paste(t, (i % cols * w, i // cols * h))
    sheet.save(out, quality=88); return out


def keyframe_sheet(I, kfs, out, scale=.4):
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22); tiles = []
    for k in kfs:
        p = I.hyp / f'keyframe_renders/optimized/frame_{k:04d}__reference.png'
        if not p.exists(): continue
        im = Image.open(p).convert('RGB'); d = ImageDraw.Draw(im); d.rectangle([0, 0, 260, 32], fill='black'); d.text((6, 4), f'DRAFT kf{k}', fill='white', font=font)
        tiles.append(im.resize((int(im.width * scale), int(im.height * scale))))
    if not tiles: return None
    w, h = tiles[0].size; cols = min(4, len(tiles)); rows = (len(tiles) + cols - 1) // cols; sheet = Image.new('RGB', (w * cols, h * rows), 'black')
    for i, t in enumerate(tiles): sheet.paste(t, (i % cols * w, i // cols * h))
    sheet.save(out, quality=88); return out


def limb_table(I, v0, v1, step=3):
    """Per-limb 3D table from the aligned GVHMR motion + geometry: height (m), nearest plan object (cm), speed (cm/frame), state."""
    ep = {p: [e for e in I.prop['episodes'] if e['part'] == p] for p in I.parts}
    holes = {p: [h for h in I.prop.get('still_no_surface', []) if h['part'] == p] for p in I.parts}
    lines = ['vf | ' + ' | '.join(ABBR.get(p, p) for p in I.parts)]
    for f in range(v0, v1 + 1, step):
        cells = []
        for p in I.parts:
            r = I.prop['frames'][p][f]; g = np.asarray(r['gvhmr']); obj, sid, dist = I.nearest_object(g)
            e = next((x for x in ep[p] if x['start'] <= f <= x['end']), None); h = next((x for x in holes[p] if x['start'] <= f <= x['end']), None)
            hit = I.nearest_object(np.asarray(r['cand']))
            on = f"on {hit[0]}#{hit[1]}" if r['mode'] == 'visible' or r['near_m'] <= .10 else 'no surface within 10 cm'
            state = f"CONTACT-EPISODE {e['object_id']}#{e['sample_id']}" if e else 'still,no-scan' if h else f"{'moving' if r['speed_cmf'] > 1.5 else 'still'}, {on}"
            cells.append(f"z{g[2]:.2f} {obj}:{dist * 100:.0f}cm v{r['speed_cmf']:.1f} {state}")
        lines.append(f'{f} | ' + ' | '.join(cells))
    return '\n'.join(lines)


# ------------------------------------------------------------------ moving parts
def moving_info(I):
    """(manifest, {surface/part id}) of the case's rotating assets (bike pedals; moving_contacts), or (None, set)."""
    import moving_contacts as mc
    mp = mc.find_manifest(I.hyp, I.ex, I.scene_assets)   # chain audit_config scene_assets (moving_assets_from_spec.py) first
    if not mp: return None, set()
    man = json.loads(Path(mp).read_text()); parts = mc.moving_parts(man)
    return (man, set(parts)) if parts else (None, set())


def is_moving_contact(I, c):
    """a semantic contact on a moving part: its surface maps to a moving part, or its object is a moving part's object."""
    import moving_contacts as mc
    man, parts = I.moving
    if man is None: return False
    if c.get('surface_id') and mc.part_for_surface(man, c.get('surface_id')): return True
    if c.get('plan_contact_id') and mc.part_for_contact(man, c['plan_contact_id']): return True   # draft contact bound to a moving part
    objs = {(p.get('object_id') or p.get('id')) for p in man['parts'] if p['id'] in parts}
    return c.get('object_id') in objs


# ------------------------------------------------------------------ plan locks
def plan_locks_of(I):
    import plan_locks as pl
    return pl.load(I.hyp)


def fixed_requirements(I, bad):
    """{plan contact id: lock info + phases / video frames} of the FIXED plan contacts active in the divergent phases `bad`."""
    L = plan_locks_of(I)
    if not L: return {}
    out = {}
    for cid, x in L['contacts'].items():
        if x['lock'] != 'fixed': continue
        rs = [r for r in bad if r['phase'] in (x.get('active_phases') or [])]
        if rs: out[cid] = dict(x, phases=[r['phase'] for r in rs], video_frames=[[int(r['video_frames'][0]), int(r['video_frames'][1])] for r in rs])
    return out


def forbidden_rules(I, div):
    """the plan's forbidden pairs
    (plan_locks, PLAN_FORBIDDEN_CONTACTS on by default) with their video frames (the re-timed draft phases; no phase info = whole video)."""
    L = plan_locks_of(I)
    if not L or not L.get('forbidden'): return []
    out = []
    for f in L['forbidden']:
        iv = [[int(r['video_frames'][0]), int(r['video_frames'][1])] for r in div if r['phase'] in (f.get('phases') or [])] or [[0, I.T - 1]]
        objs = sorted({I.surf_obj.get(sid) for sid in f.get('surface_ids') or [] if I.surf_obj.get(sid)})
        out.append(dict(f, video_frames=iv, object_ids=objs))
    return out


def forbidden_hit(f, c):
    """semantic contact c (part, object_id, surface_id, start, end) is the forbidden pair f inside its frames."""
    import plan_locks as pl
    if c.get('part') not in f['body_parts'] and pl.canon(c.get('part')) not in {pl.canon(b) for b in f['body_parts']}: return False
    # a rule naming surfaces vs a contact naming a surface -> exact surface identity only
    import re
    side = lambda x: {t for t in re.split(r'[^a-z0-9]+', str(x).lower()) if t in ('upper', 'lower', 'left', 'right', 'front', 'back', 'near', 'far', 'inner', 'outer')}
    # same_surface drops 'upper' / 'lower' as generic tokens: the direction words must agree too (upper vs lower roller underside)
    if f.get('surface_ids') and c.get('surface_id'): same = any(pl.same_surface(x, c['surface_id']) and side(x) == side(c['surface_id']) for x in f['surface_ids'])
    else: same = pl.match_forbidden(f, c.get('part'), c.get('surface_id')) or (c.get('object_id') in f['object_ids'])
    return same and any(min(b, int(c['end'])) >= max(a, int(c['start'])) for a, b in f['video_frames'])


def forbidden_errors(rules, d):
    err = []
    for p in d.get('revised_phases', []):
        for c in p.get('contacts', []):
            for f in rules:
                if forbidden_hit(f, c): err.append(f'{c["part"]} on {c.get("surface_id") or c.get("object_id")} vf{c["start"]}-{c["end"]} is the FORBIDDEN plan contact {f["id"]} '
                                                   f'({"/".join(f["body_parts"])} on {"/".join(f.get("surface_ids") or [])}): remove it even if the video shows it; the optimization keeps that pair apart')
    return err


def fixed_errors(req, d):
    """Errors when the revised plan d drops / moves a fixed plan contact (validate raises the first one -> the agent retries)."""
    import plan_locks as pl
    err = []; dropped = {str(x.get('contact_id')) for x in d.get('dropped_plan_contacts') or []}
    cs = [c for p in d.get('revised_phases', []) for c in p.get('contacts', [])]
    for cid, x in req.items():
        if cid in dropped: err.append(f'{cid} is a FIXED plan contact: it cannot be in dropped_plan_contacts; keep it (the video only sets its timing / spot)')
        for (a, b), ph in zip(x['video_frames'], x['phases']):
            ok = [c for c in cs if c.get('plan_contact_id') == cid and pl.part_ok(x['body_part'], c['part']) and min(b, int(c['end'])) >= max(a, int(c['start']))]
            if not ok: err.append(f'FIXED plan contact {cid} ({x["body_part"]} on {x["surface_id"]}) is missing in phase {ph} (video frames {a}-{b}): '
                                  f'add it with plan_contact_id "{cid}" and that body part, active inside vf{a}-vf{b}')
    return err


# ------------------------------------------------------------------ 2 semantic agent
def semantic(I, div, out, context=12, resume=True):
    from hsi.canonical_motion.model_stages import invoke
    bad = [r for r in div if r['divergent']]
    if not bad: return dict(skipped='no divergent phase')
    v0 = max(0, min(r['video_frames'][0] for r in bad) - context); v1 = min(I.T - 1, max(r['video_frames'][1] for r in bad) + context)
    # the last draft phase divergent -> the window runs to the last video frame (the re-timed end of the draft can sit well before the end
    # of the video: bunk h0 kf120 -> vf134, the video goes on to vf152); likewise from frame 0 at the start
    if bad[-1]['phase'] == div[-1]['phase']: v1 = I.T - 1
    if bad[0]['phase'] == div[0]['phase']: v0 = 0
    step = max(2, (v1 - v0) // 30); frames = list(range(v0, v1 + 1, step)); img = out / 'images'; img.mkdir(parents=True, exist_ok=True)
    sheets = [frame_sheet(I, frames[i:i + 6], img / f'video_{i // 6:02d}.jpg') for i in range(0, len(frames), 6)]
    ov = frame_sheet(I, list(range(0, I.T, max(1, I.T // 12)))[:12], img / 'video_overview.jpg', cols=4, scale=.35)
    kfs = sorted({s['frame'] for r in bad for s in I.specs if s['phase_id'] == r['phase'] and (I.hyp / f"keyframe_renders/optimized/frame_{s['frame']:04d}__reference.png").exists()})
    ks = keyframe_sheet(I, kfs, img / 'draft_keyframes.jpg'); images = [ov] + sheets + ([ks] if ks else [])
    plan = {k: I.plan.get(k) for k in ('action_summary', 'objects', 'surfaces', 'contacts', 'phases', 'forbidden_contacts', 'interaction_mode')}
    phases_txt = json.dumps([dict(phase=r['phase'], draft_frames=r['draft_frames'], video_frames_estimate=r['video_frames'], divergent=r['divergent'],
                                  reasons=r['reasons'], draft_action=r['action']) for r in div], indent=1)
    # FIXED plan contacts (plan_locks lock=fixed) active in a divergent phase must stay in the revised plan -- same body part, same plan
    # contact id, inside that phase's video frames; the video only sets their timing and exact spot. Told in the prompt and enforced by
    # validate (the agent retries on the error). PLAN_CONTACT_LOCKS=0 = old behaviour.
    fixed_req = fixed_requirements(I, bad); forb = forbidden_rules(I, div)
    lock_txt = ('' if not fixed_req else '\n- FIXED PLAN CONTACTS (cannot be changed by the video): ' + json.dumps(
        [dict(plan_contact_id=c, body_part=x['body_part'], surface_id=x['surface_id'], function=x['function'], plan_phases=x['phases'], video_frames=x['video_frames'],
              rationale=x['rationale']) for c, x in fixed_req.items()], indent=1))
    lock_txt += ('' if not forb else '\n- FORBIDDEN PLAN CONTACTS (never add them, even when the video shows them): ' + json.dumps(
        [dict(id=f['id'], body_parts=f['body_parts'], surface_ids=f.get('surface_ids'), objects=f['object_ids'], video_frames=f['video_frames'], rationale=f.get('rationale'))
         for f in forb], indent=1))
    if I.moving[0] is not None:   # the agent decides WHICH pedal contacts happen and WHEN
        lock_txt += ('\n- MOVING PARTS: ' + ', '.join(sorted(I.moving[1])) + ' rotate with the crank. The scan and the 3D table show them at ONE rest '
                     'pose, so distances / CONTACT-EPISODE states to them are meaningless; decide pedal contacts from the video frames (a sole on a '
                     'pedal while it turns is one continuous contact). Their exact position per frame is fitted afterwards from the video feet.')
    prompt = f"""You revise the CONTACT PLAN of a human-scene interaction so that it matches a generated video. Think like a motion analyst.

ACTION: {I.action}

INPUTS
- Images 1: overview sheet of the whole video ({I.T} frames, 30 fps). Images 2..{1 + len(sheets)}: the video frames vf{v0}-vf{v1} (every {step} frames), each labelled 'VF n'. Coloured circles mark where the GVHMR 3D body fit (aligned to the scanned scene) places the body parts: {', '.join(f'{ABBR[p]}={p}' for p in I.parts if p in ABBR)}. The circles can be off by a few cm and can sit on a hidden limb.
- {'Last image: the DRAFT keyframes (rendered poses the original plan intended) of the divergent phases.' if ks else 'No draft keyframe renders.'}
- ORIGINAL PLAN (objects, surfaces, contacts, phases):
{json.dumps(plan, indent=1)[:24000]}{lock_txt}
- DRAFT PHASES re-timed to the video and checked against the 3D geometry of the video motion (divergent = the planned contacts are not found where planned, or the video has contacts the plan lacks):
{phases_txt}
- 3D TABLE from the aligned GVHMR motion and the scanned scene, vf{v0}-vf{v1} (every 3 frames). Per body part: z = height above the scan origin (m; floor ~0), nearest plan object and its distance (cm), speed (cm/frame), state: CONTACT-EPISODE obj#sample = still on that scanned surface for >= 4 frames (strong geometric contact); 'still, on obj#sample' / 'moving, on obj#sample' = the ray through the part's image position lands on that surface (GVHMR depth corrected) -- a still part there is a contact candidate even without an episode; 'no surface within 10 cm' = nothing scanned there; still,no-scan = still with no scan surface (likely a SCAN HOLE: the part may rest on something the scan misses -- trust the video). GVHMR is noisy: the geometry can MISS real contacts (jitter, depth error), it can add or correct contacts but must never veto a contact the video clearly shows.
{limb_table(I, v0, v1)}

TASK (in this order)
1. Video understanding: describe step by step how the person in the VIDEO performs the divergent part of the action (which limb moves where, what supports the body at each moment, where the hands hold/press), using the frames first and the 3D table to resolve doubts (e.g. a foot that looks planted but has speed > 2 cm/frame is moving; a hand at 20 cm from every object is not touching anything).
2. Compare with the original plan phase by phase: which planned contacts the video keeps, which it does differently, which new ones it needs.
   RULE (necessity): list only NECESSARY contacts --
   load-bearing supports, grasps / pulls / pushes the action depends on, and deliberate placements (e.g. a knee put down to kneel on the
   mattress). Incidental touches (a knee or shin grazing the ladder while climbing, a hand brushing a rail, a body part merely resting
   against something without carrying load) are NOT contacts unless the original plan has them. Every contact that is NOT in the plan
   needs a "necessity" sentence saying why the action needs it.
   RULE: a planned contact that the video performs the same way (same body part on the same object at that moment) is KEPT, even if the 3D table / divergence check did not find it; say 'kept from plan' in its evidence and give the plan contact id. Change or drop a planned contact only when the VIDEO shows something different.
   RULE (plan locks): a contact listed under FORBIDDEN PLAN CONTACTS is never part of the revised plan, even when the video shows it (e.g. the video person sits where the plan stands): leave it out; the optimization afterwards moves the body away from it.
   RULE (plan locks): a contact listed under FIXED PLAN CONTACTS defines this hypothesis and is ALWAYS kept -- even when the video does it differently or not at all: same body part, same plan object / surface, plan_contact_id set, active inside the video frames given for its phase. The video only decides its exact timing and spot. Never list a fixed contact in dropped_plan_contacts.
3. Revised semantic contact plan for the divergent phases (consistent phases may be repeated unchanged): new phases with VIDEO frame ranges; per phase every contact that is physically needed, with the body part (one of: {', '.join(I.parts)}), the object (one of the plan objects ids, or "other:<short description>" if the video uses something not in the plan), the plan surface id if one fits (else null), the function ({', '.join(FUNCTIONS)}), the video frame range where it holds, continuity (fixed = stays at one spot, sliding = moves along the surface, intermittent), the evidence (frames you saw it in + 3D table states), and confidence (high/medium/low). Also list the free (airborne) body parts per phase. A contact must not be invented to fill a gap: if a part is in the air, say so.
The revised phases must cover the video continuously from the first divergent frame to the LAST frame of the given range (vf{v1}). Do not output coordinates; target points are chosen afterwards from the 3D geometry.

Return English JSON only:
{{"video_understanding": "...", "phase_comparison": [{{"old_phase": "...", "video_frames": [a, b], "consistent": true|false, "difference": "..."}}],
 "revised_phases": [{{"id": "...", "name": "...", "video_start": int, "video_end": int, "replaces": ["old phase ids"], "description": "...",
   "contacts": [{{"part": "...", "object_id": "...", "surface_id": "... or null", "function": "...", "start": int, "end": int, "continuity": "fixed|sliding|intermittent", "evidence": "...", "confidence": "high|medium|low", "plan_contact_id": "id if kept from the plan, else null", "necessity": "why the action needs this contact (required for contacts not in the plan)"}}],
   "free_parts": ["..."]}}],
 "dropped_plan_contacts": [{{"contact_id": "...", "reason": "..."}}], "uncertainties": ["..."]}}"""
    objs = {o['id'] for o in I.plan.get('objects', [])}

    def validate(d):
        assert isinstance(d.get('video_understanding'), str) and d['video_understanding'].strip(), 'video_understanding missing'
        assert isinstance(d.get('revised_phases'), list) and d['revised_phases'], 'revised_phases missing'
        for p in d['revised_phases']:
            assert 0 <= int(p['video_start']) <= int(p['video_end']) < I.T, f"phase {p.get('id')} frame range outside 0..{I.T - 1}"
            for c in p.get('contacts', []):
                assert c.get('plan_contact_id') or str(c.get('necessity') or '').strip(), f"contact {c.get('part')} vf{c.get('start')}-{c.get('end')} is not in the plan: give its necessity (or drop it if incidental)"
                assert c['part'] in I.parts, f"unknown part {c['part']} (use one of {I.parts})"
                assert c['object_id'] in objs or str(c['object_id']).startswith('other:'), f"unknown object {c['object_id']} (plan objects {sorted(objs)} or other:<desc>)"
                assert c['function'] in FUNCTIONS, f"function {c['function']} not in {FUNCTIONS}"
                assert 0 <= int(c['start']) <= int(c['end']) < I.T, f"contact frame range outside 0..{I.T - 1}"
        for err in fixed_errors(fixed_req, d) + forbidden_errors(forb, d): raise AssertionError(err)
    res = invoke(out / 'agent_semantic', prompt, images, validate, resume=resume and (out / 'agent_semantic').exists(), max_new_tokens=16000)
    res['_inputs'] = dict(video_range=[v0, v1], step=step, images=[str(p) for p in images])
    return res


# ------------------------------------------------------------------ 3 grounding


def plan_target(I, cid, part, a=None, b=None):
    """Draft target of plan contact `cid` on `part` AT THE MATCHING TIME: the draft frames whose re-timed video frame falls in [a, b]
    (median), else the draft frame nearest in time. one plan id covers several rungs over time (c_right_sole_rung
    z 0.49 / 0.93 / 1.15), so a median over all frames put the foot target at knee height."""
    rows = [(I.d2v(s['frame']), np.asarray(c['target_world'], float)) for s in I.specs for c in s.get('contacts', [])
            if c.get('id') == cid and c.get('feature') == part and c.get('target_world') is not None]
    if not rows: return None
    if a is None: return np.median([t for _, t in rows], 0)
    inside = [t for v, t in rows if a <= v <= b]
    if inside: return np.median(inside, 0)
    mid = (a + b) / 2; return min(rows, key=lambda r: abs(r[0] - mid))[1]


def ground(I, sem, near_frames=5, ray_share=.5, plan_max_m=.15, agree_m=.15):
    """Target of every semantic contact, first match wins:
      1 geometry episode of the same part on the same object overlapping the contact frames -> 'geometry_episode'
      2 such an episode within +-near_frames -> 'geometry_episode_near'
      3 the per-frame camera-ray hits on that object in the contact frames (>= ray_share of them; a sliding / settling hand)
                                                                                                -> 'ray_hit'
      4 the plan's own target at that time, only within plan_max_m of the GVHMR limb -> 'plan_target'
      5 still limb with no scanned surface nearby -> 'scan_hole' (no target)
        anything else -> 'unresolved' (no target)
    No target is ever fabricated: 5 leaves the limb unconstrained until the surface is completed (or the contact is dropped).
    Then: a draft contact of the same part on the same object at that time within agree_m of the chosen target replaces it ('plan_agrees')."""
    rows = []; L = plan_locks_of(I); fixed_ids = {c for c, x in (L or {}).get('contacts', {}).items() if x['lock'] == 'fixed'}
    for ph in sem.get('revised_phases', []):
        for c in ph.get('contacts', []):
            a, b = int(c['start']), int(c['end']); obj = c['object_id']; part = c['part']
            r = dict(phase=ph['id'], **{k: c.get(k) for k in ('part', 'object_id', 'surface_id', 'function', 'start', 'end', 'continuity', 'confidence', 'evidence', 'plan_contact_id', 'necessity')})
            if is_moving_contact(I, c):   # the pedal is posed later from the crank fitted to the video feet
                g = np.median([I.prop['frames'][part][f]['gvhmr'] for f in range(a, b + 1)], 0)
                r.update(target=g.round(4).tolist(), source='moving_part', note='placeholder (GVHMR limb); video_pedal_transforms sets the posed-pedal target')
                import moving_contacts as mc
                pc = mc.part_for_contact(I.moving[0], c.get('plan_contact_id')) if c.get('plan_contact_id') else None
                if pc and not mc.part_for_surface(I.moving[0], r.get('surface_id')): r.update(surface_id=pc, surface_from='draft contact bound to the moving part')
                if not (r.get('surface_id') and mc.part_for_surface(I.moving[0], r['surface_id'])):   # no pedal surface named: the same-side pedal
                    side = part.split('_')[0]; pick = sorted(q for q in I.moving[1] if side in q.split('_'))
                    if len(pick) == 1: r.update(surface_id=pick[0], surface_from='same-side moving part')
                rows.append(r); continue
            same = [e for e in I.prop['episodes'] if e['part'] == part and e['object_id'] == obj]
            ov = lambda e, pad=0: min(b + pad, e['end']) - max(a - pad, e['start']) + 1
            g = np.median([I.prop['frames'][part][f]['gvhmr'] for f in range(a, b + 1)], 0)
            hit1 = sorted([e for e in same if ov(e) > 0], key=lambda e: -ov(e)); hit2 = sorted([e for e in same if ov(e, near_frames) > 0], key=lambda e: -ov(e, near_frames))
            fr = [I.prop['frames'][part][f] for f in range(a, b + 1)]
            rh = [np.asarray(x['cand']) for x in fr if (x['mode'] == 'visible' or x['near_m'] <= .10) and I.nearest_object(np.asarray(x['cand']))[0] == obj]
            pt = plan_target(I, c['plan_contact_id'], part, a, b) if c.get('plan_contact_id') else None
            if hit1 or hit2:
                e = (hit1 or hit2)[0]
                r.update(target=e['target'], source='geometry_episode' if hit1 else 'geometry_episode_near', episode=[e['start'], e['end']], sample_id=e['sample_id'], spread_cm=e['spread_cm'])
            elif len(rh) >= max(1, ray_share * len(fr)):
                t = np.median(rh, 0); r.update(target=t.round(4).tolist(), source='ray_hit', ray_frames=len(rh), spread_cm=round(float(np.linalg.norm(np.asarray(rh) - t, axis=1).max() * 100), 1))
            elif pt is not None and np.linalg.norm(pt - g) <= plan_max_m:
                r.update(target=pt.round(4).tolist(), source='plan_target', gvhmr_dist_cm=round(float(np.linalg.norm(pt - g) * 100), 1))
            elif pt is not None and c.get('plan_contact_id') in fixed_ids:   # a FIXED plan contact keeps the plan's own target
                r.update(target=pt.round(4).tolist(), source='plan_target', plan_lock='fixed', gvhmr_dist_cm=round(float(np.linalg.norm(pt - g) * 100), 1))
            elif other_object(I, r, part, obj, a, b, fr, near_frames, ray_share):   # a visible contact on another scanned object
                pass
            else:
                hole = [h for h in I.prop.get('still_no_surface', []) if h['part'] == part and h['start'] <= b and h['end'] >= a]
                r.update(target=None, source='scan_hole' if hole else 'unresolved', gvhmr=g.round(4).tolist(),
                         plan_target_dist_cm=round(float(np.linalg.norm(pt - g) * 100), 1) if pt is not None else None,
                         nearest_scan_cm=round(min(x['near_m'] for x in fr) * 100, 1))
            # the camera ray only fixes GVHMR's depth, not its sideways error. A draft contact of the same part on the same object at the
            # matching time (re-timed draft frames within the contact +-near_frames), within agree_m of the geometry estimate, replaces it.
            if r.get('target') is not None:
                tg = np.asarray(r['target'], float); best = None
                for sp in I.specs:
                    v = I.d2v(sp['frame'])
                    if not (a - near_frames <= v <= b + near_frames): continue
                    for dc in sp.get('contacts', []):
                        if dc.get('feature') != part or dc.get('target_world') is None: continue
                        t = np.asarray(dc['target_world'], float)
                        if I.nearest_object(t)[0] != obj: continue
                        d = float(np.linalg.norm(t - tg))
                        if best is None or d < best[0]: best = (d, t, dc.get('id'), sp['frame'])
                # same tread / ledge: same object at the same height (<= 4 cm) and <= 25 cm apart horizontally also agrees (vf120-124: the
                # draft rung point was 16 cm along the same rung from the GVHMR-shifted ray hit)
                agree = best and (best[0] <= agree_m or (abs(best[1][2] - tg[2]) <= .04 and np.linalg.norm(best[1][:2] - tg[:2]) <= .25))
                if agree:
                    r.update(geometry_target=r['target'], geometry_source=r['source'], target=best[1].round(4).tolist(), source='plan_agrees',
                             plan_contact_id=r.get('plan_contact_id') or best[2], draft_frame=best[3], plan_vs_geometry_cm=round(best[0] * 100, 1))
            rows.append(r)
    rows = extend_to_endpoints(clip_intermittent(hold_continuing(hold_adjacent(rows), I), I), I)
    return rows


def other_object(I, r, part, obj, a, b, fr, near_frames, ray_share):
    """when nothing grounds the
    contact on the named object, a geometry episode of the same part on ANOTHER object overlapping the contact frames (else within
    +-near_frames), then camera-ray hits on another object in >= ray_share of the frames, ground it there (object_id kept, the real
    object in contact_object). Only after the plan's own target; never for moving parts (handled before)."""
    oth = [e for e in I.prop['episodes'] if e['part'] == part and e['object_id'] != obj]
    ov = lambda e, pad=0: min(b + pad, e['end']) - max(a - pad, e['start']) + 1
    h = sorted([e for e in oth if ov(e) > 0], key=lambda e: -ov(e)) or sorted([e for e in oth if ov(e, near_frames) > 0], key=lambda e: -ov(e, near_frames))
    if h:
        e = h[0]; r.update(target=e['target'], source='geometry_episode_other_object', contact_object=e['object_id'], episode=[e['start'], e['end']],
                           sample_id=e['sample_id'], spread_cm=e['spread_cm']); return True
    rh = [(np.asarray(x['cand']), I.nearest_object(np.asarray(x['cand']))[0]) for x in fr if x['mode'] == 'visible' or x['near_m'] <= .10]
    if len(rh) >= max(1, ray_share * len(fr)):
        P = np.array([p for p, _ in rh]); t = np.median(P, 0); objs = [o for _, o in rh]
        r.update(target=t.round(4).tolist(), source='ray_hit_other_object', contact_object=max(set(objs), key=objs.count), ray_frames=len(rh),
                 spread_cm=round(float(np.linalg.norm(P - t, axis=1).max() * 100), 1)); return True
    return False


STILL_CMF = 5.0   # cm / frame: a planted limb (GVHMR, B-unshifted base); the swing of a walking foot is 8-15


def clip_intermittent(rows, I=None, still=STILL_CMF):
    """an intermittent row is
    active only on its run of STILL frames (GVHMR limb speed <= still cm/frame inside the agent's row; the run overlapping the geometry
    episode, else the longest). Stillness, not the geometry episode, decides: the episode starts only once the
    GVHMR limb is within ~9 cm of the scan, so a GVHMR depth error cuts real contact frames. No speeds -> the geometry-episode overlap; nothing -> unchanged. phase_span
    keeps the agent's row."""
    for r in rows:
        if r.get('continuity') != 'intermittent' or r.get('target') is None: continue
        a, b = int(r['start']), int(r['end']); ep = r.get('episode'); span = None
        fr = (I.prop['frames'].get(r['part']) if I is not None else None) or []
        if fr:
            runs, cur = [], None
            for f in range(a, min(b, len(fr) - 1) + 1):
                if float(fr[f].get('speed_cmf', 1e9)) <= still: cur = [cur[0], f] if cur else [f, f]
                else:
                    if cur: runs.append(cur)
                    cur = None
            if cur: runs.append(cur)
            ovl = lambda q: (min(q[1], ep[1]) - max(q[0], ep[0]) + 1) if ep else 0
            if runs: span = max(runs, key=lambda q: (ovl(q) > 0, ovl(q), q[1] - q[0])); r['clip_rule'] = 'still_run'
        if span is None and ep:
            s, e = max(a, int(ep[0])), min(b, int(ep[1]))
            if s <= e: span = [s, e]; r['clip_rule'] = 'geometry_episode'
        if span and tuple(span) != (a, b): r.update(phase_span=[a, b], start=int(span[0]), end=int(span[1]))
    return rows


def extend_to_endpoints(rows, I=None, gap=2, still=STILL_CMF):
    """a grounded contact that starts within `gap`
    frames of the first video frame (ends within `gap` of the last) is extended to it when the GVHMR limb is still over the added frames."""
    T = I.T if I is not None else None
    if not T: return rows
    for r in rows:
        if r.get('target') is None or r.get('source') == 'moving_part': continue
        fr = I.prop['frames'].get(r['part']) or []
        ok = lambda fs: all(float(fr[f].get('speed_cmf', 0)) <= still for f in fs if f < len(fr))
        if 0 < int(r['start']) <= gap and ok(range(0, int(r['start']))): r.update(endpoint_extended=dict(start=[r['start'], 0]), start=0)
        if T - 1 - gap <= int(r['end']) < T - 1 and ok(range(int(r['end']) + 1, T)): r.setdefault('endpoint_extended', {})['end'] = [r['end'], T - 1]; r['end'] = T - 1
    return rows


def hold_continuing(rows, I=None, gap=2, still=STILL_CMF, level_m=.05, pad=3):
    """a still ('fixed') contact that directly
    continues (<= gap frames) a still contact of the same part on the same object / surface, with the GVHMR limb still across the phase
    boundary (speed <= still cm/frame over prev.end-pad .. start+pad), keeps the previous target: the foot did not move, so a different
    target only reflects GVHMR drift. Only when the target height differs by > level_m (a different rung / step); the geometry target is kept in
    geometry_target_unheld.
    also
    'sliding' contacts -- a foot sliding on one board does not change level either; the stillness condition keeps real step-ups."""
    if I is None: return rows
    for r in sorted(rows, key=lambda x: int(x['start'])):
        if r.get('continuity') not in ('fixed', 'sliding') or r.get('target') is None or r.get('source') in ('moving_part',) or str(r.get('source', '')).startswith('held_'): continue
        prev = [p for p in rows if p is not r and p['part'] == r['part'] and p['object_id'] == r['object_id'] and p.get('surface_id') == r.get('surface_id')
                and p.get('continuity') in ('fixed', 'sliding') and p.get('target') is not None and 0 <= int(r['start']) - int(p['end']) <= gap]
        if not prev: continue
        p = max(prev, key=lambda q: int(q['end'])); fr = I.prop['frames'].get(r['part']) or []
        win = range(max(0, int(p['end']) - pad), min(len(fr), int(r['start']) + pad + 1))
        if not fr or any(float(fr[f].get('speed_cmf', 1e9)) > still for f in win): continue
        # only a support-LEVEL change (> level_m in height: the next rung / step) is GVHMR drift to undo; a sideways difference on the same
        # level keeps the geometry target
        if abs(float(r['target'][2]) - float(p['target'][2])) <= level_m: continue
        r.update(geometry_target_unheld=r['target'], unheld_source=r['source'], target=list(p['target']), source='held_previous_phase',
                 held_from=dict(phase=p['phase'], source=p['source'], frames=[p['start'], p['end']]), held_reason='continuing still contact (no limb motion across the phase boundary)')
    return rows


def hold_adjacent(rows, gap=2):
    """a still contact (continuity 'fixed') with no
    target that directly continues (<= gap frames) a contact of the same part on the same object / surface with a target holds that
    target ('held_previous_phase'); else one that the next phase starts from ('held_next_phase'). GVHMR drifted the left hand 19 cm off
    the bar in the pedaling phase -> 'scan_hole' -> released, although the agent kept the same grip on the same hood. Rule = hold
    adjacent agreeing keyframes (the agent says it is the same grip)."""
    same = lambda p, r: (p['part'] == r['part'] and p['object_id'] == r['object_id'] and p.get('surface_id') == r.get('surface_id')
                         and p.get('target') is not None and p.get('source') != 'moving_part')
    for direction in ('previous', 'next'):
        for r in sorted(rows, key=lambda x: int(x['start']), reverse=direction == 'next'):
            if r.get('target') is not None or r.get('continuity') != 'fixed' or r.get('source') == 'moving_part': continue
            if direction == 'previous': c = [p for p in rows if same(p, r) and 0 <= int(r['start']) - int(p['end']) <= gap]
            else: c = [p for p in rows if same(p, r) and 0 <= int(p['start']) - int(r['end']) <= gap]
            if not c: continue
            p = max(c, key=lambda q: int(q['end'])) if direction == 'previous' else min(c, key=lambda q: int(q['start']))
            r.update(target=list(p['target']), source=f'held_{direction}_phase', held_from=dict(phase=p['phase'], source=p['source'], frames=[p['start'], p['end']]),
                     ungrounded_source=r['source'])
    return rows


# ------------------------------------------------------------------ page
def page(I, div, sem, grounded, D):
    import html, shutil
    from PIL import Image, ImageDraw, ImageFont
    D = Path(D); (D / 'img').mkdir(parents=True, exist_ok=True); E = html.escape
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 16)
    for p in sem.get('_inputs', {}).get('images', []): shutil.copy(p, D / 'img' / Path(p).name)
    cards = []
    for i, r in enumerate(grounded):
        f = (int(r['start']) + int(r['end'])) // 2; im = Image.open(I.O / f'video_audit/frames/vf_{f:04d}.png').convert('RGB'); d = ImageDraw.Draw(im)
        u = I.uv(r['target'] if r.get('target') is not None else r['gvhmr']); c = COL.get(r['part'], (255, 0, 0)); x, y = u
        d.line([x - 11, y - 11, x + 11, y + 11], fill=c, width=4); d.line([x - 11, y + 11, x + 11, y - 11], fill=c, width=4)
        g = I.prop['frames'][r['part']][f]['uv']; d.ellipse([g[0] - 6, g[1] - 6, g[0] + 6, g[1] + 6], outline='white', width=2)
        d.text((x + 13, y - 9), f"{ABBR.get(r['part'], r['part'])} {r['source']}", fill=c, font=font, stroke_width=2, stroke_fill='black')
        im.save(D / 'img' / f'c{i:02d}.jpg', quality=85)
        src = {'draft_gate': 'ok', 'geometry_episode': 'ok', 'geometry_episode_near': 'ok', 'ray_hit': 'ok', 'plan_agrees': 'ok', 'plan_target': 'warn', 'held_previous_phase': 'warn', 'held_next_phase': 'warn', 'existing_surface': 'warn', 'geometry_episode_other_object': 'warn', 'ray_hit_other_object': 'warn', 'scan_hole': 'bad', 'unresolved': 'bad'}.get(r['source'], 'warn')
        cards.append(f"<figure><figcaption><b>{E(r['phase'])}</b> · <b style='color:rgb{COL.get(r['part'], (200, 0, 0))}'>{E(r['part'])}</b> {E(r['function'])} on <b>{E(str(r['object_id']))}</b>"
                     f"{' / ' + E(str(r['surface_id'])) if r.get('surface_id') else ''} · vf{r['start']}-{r['end']} ({E(str(r['continuity']))}, {E(str(r['confidence']))})<br>"
                     f"<span class='{src}'>target: {E(r['source'])}</span>{' episode vf%d-%d, spread %s cm' % (r['episode'][0], r['episode'][1], r['spread_cm']) if r.get('episode') else ' ray hits in %s frames, spread %s cm' % (r['ray_frames'], r['spread_cm']) if r['source'] == 'ray_hit' else ' draft target of %s, %s cm from GVHMR' % (r['plan_contact_id'], r['gvhmr_dist_cm']) if r['source'] == 'plan_target' else ' held from %s (%s, vf%s-%s)' % (r['held_from']['phase'], r['held_from']['source'], *r['held_from']['frames']) if r.get('held_from') else ' existing scan surface under the dropped completion box %s' % r.get('existing_part') if r['source'] == 'existing_surface' else (' draft target (%s, draft f%s) agrees with the geometry (%s, %s cm apart)' % (r['plan_contact_id'], r['draft_frame'], r['geometry_source'], r['plan_vs_geometry_cm']) if r['source'] == 'plan_agrees' else ' NO TARGET (nearest scan %s cm; draft target %s cm away)' % (r.get('nearest_scan_cm'), r.get('plan_target_dist_cm')))}"
                     f"<br><span class='mut'>{E(str(r.get('evidence'))[:300])}</span> · shown vf{f}</figcaption><a href='img/c{i:02d}.jpg'><img src='img/c{i:02d}.jpg' loading='lazy'></a></figure>")
    divrows = ''.join(f"<tr><td>{E(r['phase'])}</td><td>{r['draft_frames'][0]}-{r['draft_frames'][1]}</td><td>vf{r['video_frames'][0]}-{r['video_frames'][1]}</td>"
                      f"<td class='{'bad' if r['divergent'] else 'ok'}'>{'divergent' if r['divergent'] else 'consistent'}</td><td>{'<br>'.join(E(x) for x in r['reasons'])}</td></tr>" for r in div)
    comp = ''.join(f"<tr><td>{E(str(c.get('old_phase')))}</td><td>{E(str(c.get('video_frames')))}</td><td class='{'ok' if c.get('consistent') else 'bad'}'>{c.get('consistent')}</td><td>{E(str(c.get('difference')))}</td></tr>" for c in sem.get('phase_comparison', []))
    ctxt = lambda p: '<br>'.join(E('%s %s %s vf%s-%s' % (c['part'], c['function'], c['object_id'], c['start'], c['end'])) for c in p.get('contacts', []))
    phs = ''.join(f"<tr><td><b>{E(p['id'])}</b><br>{E(p.get('name', ''))}</td><td>vf{p['video_start']}-{p['video_end']}</td><td>{E(', '.join(p.get('replaces', [])))}</td><td>{E(p.get('description', ''))}</td>"
                  f"<td>{ctxt(p)}</td><td>{E(', '.join(p.get('free_parts', [])))}</td></tr>" for p in sem.get('revised_phases', []))
    T = I.T; bars = ''; parts = I.parts
    for j, p in enumerate(parts):
        y = j * 22; bars += f"<text x='0' y='{y + 15}' font-size='12' fill='currentColor'>{p}</text>"
        bars += ''.join(f"<rect x='{120 + e['start'] * 860 / T}' y='{y + 2}' width='{max(2, (e['end'] - e['start'] + 1) * 860 / T)}' height='7' fill='#a8a29e'><title>geometry vf{e['start']}-{e['end']} {e['object_id']}</title></rect>" for e in I.prop['episodes'] if e['part'] == p)
        bars += ''.join(f"<rect x='{120 + int(r['start']) * 860 / T}' y='{y + 10}' width='{max(2, (int(r['end']) - int(r['start']) + 1) * 860 / T)}' height='8' fill='rgb{COL.get(p, (200, 0, 0))}'><title>agent {r['function']} {r['object_id']} vf{r['start']}-{r['end']}</title></rect>" for r in grounded if r['part'] == p)
    sheets = ''.join(f"<figure><figcaption>{E(Path(p).name)}</figcaption><a href='img/{E(Path(p).name)}'><img src='img/{E(Path(p).name)}' loading='lazy'></a></figure>" for p in sem.get('_inputs', {}).get('images', []))
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Contact Replan</title>
<style>:root{{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--line:#e7e5e4;--card:#fff}}@media (prefers-color-scheme:dark){{:root{{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--line:#44403c;--card:#292524}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif;margin:0;padding:16px;max-width:1500px}}h1{{font-size:20px}}h2{{font-size:16px;margin-top:26px}}.mut{{color:var(--mut)}}
table{{border-collapse:collapse;width:100%;font-size:13px;background:var(--card)}}td,th{{border-bottom:1px solid var(--line);padding:5px 7px;text-align:left;vertical-align:top}}
.ok{{color:#16a34a;font-weight:600}}.bad{{color:#dc2626;font-weight:600}}.warn{{color:#b45309;font-weight:600}}.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}}img{{width:100%;border-radius:4px}}svg{{width:100%;color:var(--fg)}}.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px}}</style></head><body>
<h1>Contact re-plan from the video · {E(I.O.parent.name)} / {E(I.O.name)}</h1>
<p class="mut">{E(I.action)} · agent: {E(os.environ.get('WORKFLOW_AGENT', 'default'))} · stage 1 divergence (numbers) → stage 2 semantic plan (agent) → stage 3 grounding on the geometry proposals (deterministic)</p>
<h2>1 · Divergent phases (draft phases re-timed to the video vs the 3D geometry)</h2><table><tr><th>phase</th><th>draft</th><th>video (est.)</th><th></th><th>reasons</th></tr>{divrows}</table>
<h2>2 · Agent: how the video performs it</h2><div class="card">{E(sem.get('video_understanding', ''))}</div>
<h3>Phase comparison</h3><table><tr><th>old phase</th><th>video</th><th>consistent</th><th>difference</th></tr>{comp}</table>
<h3>Revised semantic plan</h3><table><tr><th>phase</th><th>video</th><th>replaces</th><th>description</th><th>contacts</th><th>free</th></tr>{phs}</table>
<p class="mut">Dropped plan contacts: {E(json.dumps(sem.get('dropped_plan_contacts', [])))}<br>Uncertainties: {E(json.dumps(sem.get('uncertainties', [])))}</p>
<h2>3 · Grounded contacts</h2><svg viewBox="0 0 990 {len(parts) * 22 + 4}">{bars}</svg><p class="mut">grey = geometry episodes, coloured = agent contacts.</p>
<div class="g">{''.join(cards)}</div><h2>Agent input images</h2><div class="g">{sheets}</div></body></html>"""
    (D / 'index.html').write_text(doc); return D / 'index.html'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('chain', type=Path); ap.add_argument('--matching', type=Path); ap.add_argument('--page', type=Path)
    ap.add_argument('--out', type=Path); ap.add_argument('--no-resume', action='store_true')
    ap.add_argument('--no-scan-hole-completion', action='store_true', help='keep scan_hole contacts as they are (no video-chain completion)')
    a = ap.parse_args(); I = Inputs(a.chain, a.matching); out = a.out or I.O / 'contact_replan'; out.mkdir(parents=True, exist_ok=True)
    div = divergence(I); (out / 'divergence.json').write_text(json.dumps(div, indent=1, default=str))
    print('DIVERGENT', [r['phase'] for r in div if r['divergent']], flush=True)
    sem = semantic(I, div, out, resume=not a.no_resume); (out / 'semantic_plan.json').write_text(json.dumps(sem, indent=1))
    grounded = ground(I, sem); (out / 'grounded_plan.json').write_text(json.dumps(grounded, indent=1, default=str))
    print('GROUNDED', {s: sum(r['source'] == s for r in grounded) for s in ('geometry_episode', 'geometry_episode_near', 'ray_hit', 'plan_agrees', 'plan_target', 'held_previous_phase', 'held_next_phase', 'geometry_episode_other_object', 'ray_hit_other_object', 'scan_hole', 'unresolved')}, flush=True)
    # scan_hole contacts -> video-chain completion (grow a truncated slab within its allowance, else local completion) -> new scene ->
    # geometry + grounding again; still no surface -> released. grounded_plan.json stays the pre-completion result; the final plan is
    # scan_hole_completion/grounded_plan.json (also written as grounded_plan_final.json).
    if not a.no_scan_hole_completion and any(r['source'] == 'scan_hole' for r in grounded):
        from hsi.video_chain import scan_hole_completion as SH
        fin = SH.run(I.O, out, a.matching, out / 'scan_hole_completion')
        if fin: grounded = json.loads(fin.read_text()); I = Inputs(I.O, a.matching, proposals=out / 'scan_hole_completion/geometry/proposals.json')
    (out / 'grounded_plan_final.json').write_text(json.dumps(grounded, indent=1, default=str))
    if a.page: print('PAGE', page(I, div, sem, grounded, a.page))


if __name__ == '__main__': main()
