"""Body contact registry: ONE definition of every contact body part, used end to end (planner -> author -> IK -> export -> A/B/C -> metric/scorers).

. Before: the planner wrote free-text body regions ("left anterior ankle and distal shin"), the author picked a
feature name per frame , and every later stage re-derived its own point.
Now each part has one registry id with: a precise anatomical description (where along the limb, from the template), the SMPL-X template
patch vertices, ONE fixed contact point (palm / sole / index tip: the user-set patch centroid; every other part: the patch centroid cast
along the patch normal onto the skin, stored as triangle + barycentric = align3d/contact_points.anchor), the outward normal, the side, the
IK routing (limb, endpoint / mid / pelvis, station above the distal joint) and usage notes. Descriptions are anatomical only. Ids = the existing feature names (left_sole, left_shin_surface, gluteal, ...), so every reader of
anatomical_patch_definitions.json, frame_specs 'feature', full_contacts 'body_part' keeps working; new parts (left_index_tip, *_forearm,
*_achilles, abdomen, lower_back) only add keys.

  load / ids / entry(id) registry json (body_contact_registry.json, built by `python body_contact_registry.py --build`)
  patch_definitions per-hypothesis anatomical_patch_definitions.json content (same format; legacy keys byte-equal)
  route(id) None (pelvis-rigid) | (limb, 'endpoint' | 'mid'); False if unknown
  resolve(text, side_hint) compatibility map: old feature names / free-text plan regions -> id (status exact|mapped|ambiguous|unmapped)
  plan_contact_part(contact) resolve of a plan contact (body_region, side hint from its id)
  registry_errors(plan) unknown body_region ids of a v2/v3 plan (planner validation; readable)
  planner_block / location_text(id) prompt text generated from the descriptions
Switch: env BODY_CONTACT_REGISTRY=0 -> author.py builds patches with fullbody_draft.anatomy.build_registry and contact_points computes the
skin anchors itself (identical values; the old code path).
"""
import hsi_paths
import copy, functools, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON = Path(__file__).with_name('body_contact_registry.json')
VERSION = 'body_contact_registry_v1'
PATCH_TEMPLATE = Path(hsi_paths.smplx('male'))          # vertex selection (= fullbody_draft.anatomy.build_registry input)
# skin points: align3d/contact_points.TEMPLATE (SMPLX_NEUTRAL; same topology)
LEGACY_ORDER = ['left_instep', 'left_calf', 'left_gluteal', 'left_sole', 'left_heel', 'right_instep', 'right_calf', 'right_gluteal', 'right_sole',
                'right_heel', 'left_palm', 'right_palm', 'left_knee_surface', 'left_shin_surface', 'left_elbow_surface', 'left_thigh_surface',
                'right_knee_surface', 'right_shin_surface', 'right_elbow_surface', 'right_thigh_surface', 'gluteal', 'back', 'chest_surface',
                'right_index_tip']
NEW = ['left_index_tip', 'left_forearm', 'right_forearm', 'left_achilles', 'right_achilles', 'abdomen', 'lower_back']
CENTROID_PARTS = ('palm', 'sole', 'index_tip')   # palm / sole centres are the hand / foot contact points (patch centroid)

# ---------------------------------------------------------------- anatomical text (case-agnostic; {st} = station from the template)
PARTS = {
    'palm': dict(text='palm centre: palmar skin of the {s} hand between the thenar and hypothenar eminences, proximal to the finger bases',
                 usage='grasping, pushing or leaning on the hand; fingers wrapping an object still use the palm id',
                 aliases=['palm_center', 'palm_centre', 'hand', 'palmar hand']),
    'index_tip': dict(text='pad of the {s} index fingertip',
                      usage='pressing or pointing with the fingertip; NOT a grasp (grasp = palm)', aliases=['index_fingertip', 'fingertip']),
    'sole': dict(text='sole centre: plantar forefoot of the {s} foot under the metatarsal heads (ball of the foot)',
                 usage='standing, walking, pushing against a surface with the foot; a flat whole-foot plant also uses the sole id (heel is a '
                       'separate part)', aliases=['sole_center', 'sole_centre', 'ball_of_foot', 'forefoot', 'foot']),
    'heel': dict(text='plantar heel pad of the {s} foot, under the heel bone, behind the ankle; faces DOWN',
                 usage='heel strike, heel-down support, heel resting on a surface', aliases=['heel_pad', 'plantar_heel']),
    'instep': dict(text='instep: top of the {s} foot (dorsal midfoot) just in front of the ankle crease = the front of the ankle at ankle level; on '
                        'the foot, moves rigidly with the ankle',
                   usage='a bar or roller over the front of the ankle / top of the foot (foot hooked under it); this registry has no separate '
                         'distal-shin part: an ankle-level restraint uses instep', aliases=['instep_ankle', 'dorsal_foot', 'front_of_ankle', 'ankle_front']),
    'achilles': dict(text='back of the {s} heel and Achilles tendon: posterior distal lower leg just above the heel bone, {st} above the ankle '
                          'joint; faces BACKWARD',
                     usage='back of the lower leg / heel resting on or pressing against a surface behind it (a surface or bar behind the '
                           'ankles); NOT the calf muscle (mid-shank) and NOT the plantar heel', aliases=['achilles_posterior', 'posterior_heel']),
    'calf': dict(text='calf: posterior {s} lower leg over the calf muscle belly, at MID-SHANK {st} above the ankle joint (NOT at the ankle or heel)',
                 usage='back of the mid lower leg on a surface or bar below / behind the shank', aliases=['calf_posterior', 'calf_mid_posterior']),
    'shin_surface': dict(text='shin: anterior {s} lower leg at MID-SHANK, {st} above the ankle joint (NOT at the ankle: an ankle-level contact is the '
                              'instep)', usage='front of the mid lower leg against a surface or edge',
                         aliases=['shin_mid_anterior', 'shin', 'anterior_shin']),
    'knee_surface': dict(text='front of the {s} knee: skin over the kneecap (patella), the anterior knee surface, not the knee joint centre',
                         usage='kneeling on a surface, the knee pressing on a surface', aliases=['knee_front', 'knee', 'patella', 'anterior_knee']),
    'thigh_surface': dict(text='back of the {s} thigh: posterior thigh skin at mid-thigh (about halfway between hip and knee)',
                          usage='sitting (together with gluteal), back of the thigh resting on an edge or surface',
                          aliases=['thigh_posterior', 'posterior_thigh', 'hamstring']),
    'gluteal': dict(text='{s} buttock: posterior skin over the {s} ischial tuberosity (sit bone)',
                    usage='one-sided sitting / leaning on one buttock; for normal sitting use the bilateral gluteal', aliases=['gluteal_side', 'buttock']),
    'elbow_surface': dict(text='back of the {s} elbow: skin over the olecranon (posterior elbow), not the elbow joint centre',
                          usage='leaning on the elbow / propping the upper body on an elbow', aliases=['elbow', 'elbow_posterior', 'olecranon']),
    'forearm': dict(text='{s} forearm, palm side (volar), at mid-forearm {st} above the wrist',
                    usage='forearm resting on or pressing against a surface or bar', aliases=['forearm_volar', 'volar_forearm', 'forearm_underside']),
}
TRUNK = {
    'gluteal': dict(text='bilateral buttock skin surface: any point on the selected native posterior gluteal triangles may contact the target; excludes the thighs',
                    usage='sitting on a surface; lying with the pelvis on a surface', aliases=['gluteal_bilateral', 'buttocks', 'seat', 'ischial']),
    'back': dict(text='posterior trunk skin surface, from the upper back to the waist: any point on the selected native triangles may contact the target; excludes buttocks, arms and neck',
                 usage='lying on the back, leaning back against a surface', aliases=['upper_back', 'mid_back', 'thoracic_back', 'posterior_torso']),
    'lower_back': dict(text='lower back: posterior trunk skin over the lumbar spine, above the buttocks',
                       usage='lower back against a surface behind it (leaning or lying)', aliases=['lumbar', 'lumbar_back']),
    'chest_surface': dict(text='chest: anterior upper-trunk skin over the lower sternum',
                          usage='lying face down, leaning the chest on a surface', aliases=['chest', 'anterior_chest', 'sternum']),
    'abdomen': dict(text='abdomen: anterior trunk skin around the navel, below the ribs and above the pubic bone',
                    usage='lying face down on the belly, leaning the abdomen over an edge or surface', aliases=['belly', 'anterior_abdomen', 'stomach']),
}
SIDES = ('left', 'right')




def split(fid):
    """(side or None, part) of a registry id."""
    for s in SIDES:
        if fid.startswith(s + '_'): return s, fid[len(s) + 1:]
    return None, fid












# ---------------------------------------------------------------- loader
@functools.lru_cache(maxsize=2)
def load(path=None):
    return json.loads(Path(path or JSON).read_text())


def enabled(): return os.environ.get('BODY_CONTACT_REGISTRY', '1') not in ('0', 'off', 'false')
def entry(fid): return load()['entries'].get(fid)


def patch_definitions():
    """anatomical_patch_definitions.json content: legacy keys/fields first and unchanged, then the new parts;
    every entry also carries registry_id, description, usage and contact_point (extra keys; readers use 'vertices')."""
    out = {}
    for fid, e in load()['entries'].items():
        p = copy.deepcopy(e['patch']); p.setdefault('definition', e['description'])
        p.update(registry_id=fid, registry_version=VERSION, description=e['description'], usage=e['usage'], contact_point=copy.deepcopy(e['contact_point']))
        sys.path.insert(0,str(ROOT/'align3d'))
        import body_contact_surface   # + left_gluteal / right_gluteal (body_contact_surface.FEATURES)
        if fid in body_contact_surface.FEATURES:
            p['contact_surface']=copy.deepcopy(body_contact_surface.definition(fid))
            p['position_constraint']='body_surface_to_target'
        out[fid] = p
    return out




def allowed_features(fid):
    """Frame-contact features that realize plan part fid (the bilateral gluteal group also accepts one cheek)."""
    e = entry(fid); return [fid] + list(e.get('members', [])) if e else [fid]


def location_text(fid):
    e = dict(entry(fid)) if entry(fid) else None
    if fid in ('back','gluteal'):e['description']=TRUNK[fid]['text']
    return f"{e['description']}. Use: {e['usage']}." if e else None


def planner_block():
    """BODY CONTACT REGISTRY section of the planner prompt (generated; one line per part, left/right pairs together)."""
    L = ['BODY CONTACT REGISTRY. Every contact "body_region" MUST be exactly one id from this list (copy it verbatim). The',
         'description says where on the body the part is; pick the part that physically touches the surface. A contact spanning two parts is',
         'two contacts (one per part, each with its own surface). Optional "contact_detail" free text may describe grip or fine placement only.']
    done = set()
    for fid, e in load()['entries'].items():
        if fid in done: continue
        side, part = split(fid)
        if side:
            pair = [f'{s}_{part}' for s in SIDES if f'{s}_{part}' in load()['entries']]; done |= set(pair)
            d = e['description'].replace(f'{side} ', '').replace('  ', ' ')
            L.append(f'- {" / ".join(pair)}: {d}. Use: {e["usage"]}.')
        else:
            done.add(fid); L.append(f'- {fid}: {location_text(fid)}')
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- compatibility: old feature names / free-text regions -> id
_RULES = [   # (part, regex) in priority order; first match = the part named; several distinct families -> ambiguous
    ('index_tip', r'\bindex\b.*\b(tip|fingertip|pad)|fingertip|finger ?tip|marker tip'),
    ('palm', r'\bpalm|\bhand\b|\bhands\b|palmar fingers|\bfingers\b|\bgrip\b|\bgrasp'),
    ('heel', r'\bheel\b'),
    ('instep', r'instep|dorsal (mid)?foot|dorsum|top of the foot|anterior ankle|front of (the )?ankle|ankle front'),
    ('sole', r'\bsole\b|plantar|ball of|forefoot|\bfoot\b|\bfeet\b|\btoes?\b'),
    ('achilles', r'achilles|posterior distal calf|(?<!mid )lower calf|distal calf|posterior distal shin|back of the (right |left )?lower leg'),
    ('calf', r'\bcalf\b|\bcalves\b'),
    ('shin_surface', r'(?<!posterior distal )\bshin'),
    ('knee_surface', r'\bknee|patell'),
    ('thigh_surface', r'\bthigh|popliteal|hamstring'),
    ('gluteal', r'gluteal|buttock|ischial|\bsit bones|sacr|\bseat\b|perineal'),
    ('elbow_surface', r'\belbow'),
    ('forearm', r'forearm'),
    ('lower_back', r'lower back|lumbar|thoracolumbar'),
    ('back', r'\bback\b(?! of)|scapula|shoulder blade|posterior torso|thoracic'),
    ('chest_surface', r'\bchest|sternum|\bbreast'),
    ('abdomen', r'abdomen|belly|stomach|pubic|anterior pelvis'),
]
_FAMILY = dict(palm='hand', index_tip='hand', heel='foot', instep='foot', sole='foot', achilles='foot', calf='shank', shin_surface='shank',
               knee_surface='knee', thigh_surface='pelvis', gluteal='pelvis', elbow_surface='arm', forearm='arm', lower_back='trunk', back='trunk',
               chest_surface='trunk', abdomen='trunk')


def _alias_map():
    m = {}
    for fid, e in load()['entries'].items():
        for a in e['aliases']: m.setdefault(a, fid)
    return m


def resolve(text, side_hint=None, available=None):
    """Map a plan body_region / old feature name to a registry id. Returns dict(id, status, note):
    exact (an id), alias (a registry alias), mapped (free text, one body part, or several parts of one family -> the first named),
    ambiguous (parts of different families, or a sided limb part without a side), unmapped. available: restrict to these ids (e.g. an
    old hypothesis registry; a new part missing there falls back to the legacy part named in the note)."""
    E = load()['entries']; t = str(text or '').strip()
    if t in E: return dict(id=t, status='exact', note='')
    if t in _alias_map(): return dict(id=_alias_map()[t], status='alias', note='registry alias')
    s = re.sub(r'[^a-z]+', ' ', re.sub(r'\bnot (the |a |an )?[^,;()]*', ' ', t.lower().replace('_', ' '))).strip(); w = set(s.split())   # drop negated parts ('..., not the heel')
    side = 'left' if 'left' in w and 'right' not in w else 'right' if 'right' in w and 'left' not in w else None
    both = bool(w & {'both', 'bilateral'}) or ('left' in w and 'right' in w)
    found = []
    for part, rx in _RULES:
        mm = re.search(rx, s)
        if mm: found.append((mm.start(), part))
    if not found: return dict(id=None, status='unmapped', note=f'no registry body part named in {t!r}')
    # 'palm' rule also matches 'palm heel' -> heel must not win over palm when 'palm' is named; foot/hand words inside other parts
    parts = [p for _, p in sorted(found)]
    if 'palm' in parts and 'heel' in parts: parts.remove('heel')
    if 'instep' in parts and 'sole' in parts and re.search(r'not (the )?(instep )?sole|not .*sole', s): parts.remove('sole')
    if 'heel' in parts and 'sole' in parts and re.search(r'not the sole', s): parts.remove('sole')
    if 'achilles' in parts and 'calf' in parts: parts.remove('calf')
    if 'achilles' in parts and 'heel' in parts and 'plantar' not in s: parts.remove('heel')
    if 'shin_surface' in parts and 'instep' in parts and re.search(r'ankle', s): parts.remove('shin_surface')
    if 'shin_surface' in parts and 'achilles' in parts and re.search(r'posterior|back of', s): parts.remove('shin_surface')   # posterior distal shin = Achilles side
    if 'sole' in parts and 'heel' in parts and re.search(r'sole including heel|heel and forefoot|whole', s): parts.remove('heel')
    if 'lower_back' in parts and 'back' in parts:
        parts.remove('back' if not re.search(r'\b(mid|middle|upper)\b', s) else 'lower_back')
    if 'index_tip' in parts and 'palm' in parts and 'index' in s: parts.remove('palm')
    fams = []
    for p in parts:
        if _FAMILY[p] not in fams: fams.append(_FAMILY[p])
    if re.search(r'\btorso\b|\btrunk\b|\bflank\b', s) and 'trunk' not in fams and 'pelvis' not in fams: fams.append('trunk')  # e.g. 'side of the torso': no registry part
    part = parts[0]; note = f'free text {t!r} -> {part}'
    if len(fams) > 1 and not (set(fams) <= {'pelvis'} or fams[0] == 'pelvis' and set(fams) <= {'pelvis', 'trunk'} and 'gluteal' in parts[:1]):
        return dict(id=None, status='ambiguous', note=f'{t!r} names parts of different body segments {parts}', candidates=parts)
    if len(set(parts)) > 1: note += f' (first named; also named {sorted(set(parts) - {part})}, not represented)'
    if part in ('gluteal',) and (both or not side): fid = 'gluteal'
    elif part in TRUNK and part != 'gluteal': fid = part
    else:
        sd = side or side_hint
        if not sd: return dict(id=None, status='ambiguous', note=f'{t!r}: {part} without a left/right side', candidates=[f'left_{part}', f'right_{part}'])
        fid = f'{sd}_{part}'; note += '' if side else f' (side from {side_hint!r} hint)'
    out = dict(id=fid, status='mapped', note=note)
    if available is not None and fid not in available:
        fb = legacy_of(fid)
        out.update(legacy_feature=fb if fb in available else None, note=note + f'; {fid} not in this (pre-registry) hypothesis registry -> legacy {fb}')
    return out


LEGACY_FALLBACK = dict(achilles='calf', forearm='elbow_surface', index_tip='palm', lower_back='back', abdomen='chest_surface')


def legacy_of(fid):
    """The pre-registry part an old draft would have used for a NEW registry part (left_index_tip keeps right_index_tip's absence -> palm)."""
    sd, pt = split(fid)
    if fid not in NEW: return fid
    return (f'{sd}_' if sd else '') + LEGACY_FALLBACK.get(pt, pt)


def plan_contact_part(contact, available=None):
    """resolve of one plan contact: body_region, side hint from the contact id / hypotheses body_side."""
    hint = None
    for txt in [contact.get('id', '')] + [h.get('body_side', '') for h in contact.get('hypotheses', [])]:
        w = set(re.sub(r'[^a-z]+', ' ', str(txt).lower()).split())
        if ('left' in w) != ('right' in w): hint = 'left' if 'left' in w else 'right'; break
    return resolve(contact.get('body_region'), hint, available)


def plan_parts(plan, available=None):
    """{contact_id: resolve + location text} for a v2 plan: what author.py gives the author (context.plan_contact_parts) and the lint checks.
    status exact = a registry-native plan (binding enforced by author_lint rule d); mapped/alias = old free text (hint only)."""
    out = {}
    for c in plan.get('contacts', []):
        r = plan_contact_part(c, available); fid = r['id']
        if fid and r['status'] == 'mapped' and fid in NEW:
            # old free-text plan naming a part that only the registry has (e.g. 'posterior distal calf' -> achilles): the feature hint stays
            # the part pre-registry drafts used (legacy_of), so old runs keep their behaviour; the precise id is kept in 'id'
            fid = r.get('legacy_feature') or legacy_of(fid); r = dict(r, note=r['note'] + f'; old plan -> legacy feature {fid}')
        out[c['id']] = dict(r, feature=fid, location=location_text(fid) if fid else None)
    return out


def _nested(plan):
    return [m['plan'] for m in plan.get('interaction_modes', [])] if plan.get('version') == 'interaction_plan_v3' else [plan]


def registry_errors(plan, warnings=None):
    """Readable errors for every contact whose body_region is not a registry id (planner output validation).
    warnings: with a list, a body_region the compatibility map resolves (registry
    alias / free text naming one part; side from the contact id or hypothesis body_side) is rewritten IN PLACE to the registry id and
    recorded there; only an unmappable (ambiguous / unknown) body_region is an error (HARD)."""
    E = load()['entries']; bad = []
    for m, nested in zip([x.get('id', '?') for x in plan.get('interaction_modes', [{}])], _nested(plan)):
        for c in nested.get('contacts', []):
            if c.get('body_region') in E: continue
            r = plan_contact_part(c)
            if warnings is not None and r['id'] in E:
                warnings.append(f"mode {m} contact {c.get('id')}: body_region {c.get('body_region')!r} -> registry id {r['id']} ({r['status']}: {r['note']})"); c['body_region'] = r['id']; continue
            sug = r['id'] or ' or '.join(r.get('candidates', [])[:2]) or 'see BODY CONTACT REGISTRY'
            bad.append(f"mode {m} contact {c.get('id')}: body_region {c.get('body_region')!r} is not a registry id (nearest: {sug})")
    if bad: return ['body_region must be exactly one BODY CONTACT REGISTRY id; ' + str(len(bad)) + ' contacts are not: ' + '; '.join(bad[:12])
                    + '. Split a contact that spans two body parts into one contact per part.']
    return []


def route(fid):
    e = entry(fid) if enabled() else None
    if not e: return False
    r = e['routing']; return None if r['limb'] == 'pelvis' else (r['limb'], r['ik_role'])
