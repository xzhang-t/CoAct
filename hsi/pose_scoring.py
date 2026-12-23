"""Common four-dimensional pose score. Pure scoring; no model/solver calls."""
import math
from . import abc_config

DIMENSIONS = ('penetration', 'contact', 'vposer', 'vlm')


def settings():
    return abc_config.load(abc_config.path() or abc_config.DEFAULT)['pose_scoring']


def number(value, name):
    if isinstance(value, bool): raise ValueError(f'{name} must be numeric')
    x = float(value)
    if not math.isfinite(x) or x < 0: raise ValueError(f'{name} must be finite and nonnegative')
    return x


def score(diagnosis, vlm=None, config=None):
    """Return raw values, four 0-100 scores, weighted score and separate gates."""
    cfg = config or settings(); u = diagnosis.get('unified', diagnosis)
    weights = {k: number(cfg['weights'][k], k + ' weight') for k in DIMENSIONS}
    if sum(weights.values()) <= 0: raise ValueError('At least one score weight must be positive')
    penetration = max([number(u['depth_max_cm'], 'penetration')] +
                      [number(v, 'floor penetration') for v in u.get('feet_below_floor_cm', {}).values()])
    scene_penetration=penetration
    self_collision=u.get('self_collision') or {}
    penetration=max(penetration,number(self_collision.get('max_excess_depth_cm',0.),'self penetration'))
    contact_ratios = []; contact_excess = []
    for c in u['contacts']:
        if c.get('surface_distance_exception'):
            normal, tolerance = c['position_error_cm'], c['body_target_tol_cm']
        else:
            normal, tolerance = c.get('normal_gate_cm', c['normal_gap_cm']), c['normal_tol_cm']
        a, b = number(tolerance, 'normal tolerance'), number(c['tangential_tol_cm'], 'tangent tolerance')
        if a <= 0 or b <= 0: raise ValueError('Contact tolerances must be positive')
        contact_ratios.append(max(number(normal, 'contact error') / a, number(c['tangential_cm'], 'tangent error') / b))
        contact_excess.append(max(0., number(normal, 'contact error') - a, number(c['tangential_cm'], 'tangent error') - b))   # cm beyond tolerance
    deviation = number(diagnosis.get('vposer_mean_joint_deg', u.get('vposer_mean_joint_deg')), 'VPoser deviation')
    ps, vs = number(cfg['penetration_scale_cm'], 'penetration scale'), number(cfg['vposer_scale_deg'], 'VPoser scale')
    if ps <= 0 or vs <= 0: raise ValueError('Score scales must be positive')
    if cfg.get('penetration_mode') == 'geo_depth':   # the GEO depth severity (abc_config metric.geo), 2 cm free, 5 cm = 0
        g = abc_config.load(abc_config.path() or abc_config.DEFAULT)['metric']['geo']; tol, full = float(g['deep_cm']), float(g['weighted_penetration']['full_depth_cm'])
        pen_score = 100 * (1 - min(1., max(0., (penetration - tol) / (full - tol))))
    else:
        pen_score = 100 / (1 + penetration / ps)
    if cfg.get('contact_mode') == 'geo_weighted':   # mean over contacts, each 100 in tolerance -> 0 at (full - deep) cm beyond it
        g = abc_config.load(abc_config.path() or abc_config.DEFAULT)['metric']['geo']; ramp = float(g['weighted_penetration']['full_depth_cm']) - float(g['deep_cm'])
        con_score = 100 * sum(1 - min(1., e / ramp) for e in contact_excess) / len(contact_excess) if contact_excess else 100.
    else:
        con_score = 100 / (1 + max(contact_ratios, default=0))
    scores = dict(penetration=pen_score, contact=con_score,
                  vposer=100 / (1 + deviation / vs), vlm=None)
    if vlm is not None:
        scores['vlm'] = number(vlm['score'], 'VLM score')
        if scores['vlm'] > 100: raise ValueError('VLM score must be in [0, 100]')
    complete = scores['vlm'] is not None
    total = sum(weights[k] * scores[k] for k in DIMENSIONS) / sum(weights.values()) if complete else None
    gate = u['gate']; visual_pass = scores['vlm'] >= cfg['vlm_pass_score'] if complete else None
    # with every numerical check passing, a low VLM score fails the pose only when the VPoser score is ALSO below vposer_pass_score
    # (hand-assist kf1: VLM 38, VPoser 85.7 -> accepted)
    vlm_low_overruled = bool(complete and not visual_pass and gate['passed'] and scores['vposer'] >= number(cfg.get('vposer_pass_score', 60.), 'VPoser pass score'))
    if vlm_low_overruled: visual_pass = True
    passed = bool(gate['passed'] and visual_pass) if complete else None
    return dict(version=cfg['version'], dimensions={k: None if v is None else round(v, 3) for k, v in scores.items()},
                overall=None if total is None else round(total, 3), complete=complete, passed=passed,
                physical_pass=gate['passed'], visual_pass=visual_pass, vlm_low_overruled_by_vposer=vlm_low_overruled, failures=list(gate['failures']),
                raw=dict(penetration_cm=penetration,scene_penetration_cm=scene_penetration,self_collision=self_collision, limbs=u.get('limbs', {}), contacts=u['contacts'],
                         contact_applicable=bool(u['contacts']), worst_contact_tolerance_ratio=max(contact_ratios, default=0),
                         vposer_mean_joint_deg=deviation, vlm=vlm), settings=cfg,
                next_action='local_score_retry' if not complete else ('accept' if passed else 'local_pose_repair'))


def rank_key(report):
    """Complete scores first, then hard physical requirements, then total score."""
    return (not report['complete'], not report['physical_pass'], -(report['overall'] or 0.))


def select_best(candidates):
    """Choose a valid scored pose even when none passes the quality checks.

    Callers exclude unusable poses before this boundary. Quality failures remain
    evidence; they do not turn a completed selection into an execution error.
    """
    usable=[c for c in candidates if not c.get('garbage') and (c.get('pose_score') or {}).get('complete')]
    if not usable:
        raise ValueError('No valid candidate with a complete score; retry only the missing local work')
    chosen=min(usable,key=lambda c:rank_key(c['pose_score']))
    report=chosen['pose_score'];passed=report['passed'] is True
    issues=list(report.get('failures',[]))
    if not report.get('visual_pass'):
        visual=report.get('raw',{}).get('vlm') or {}
        issues += visual.get('issues') or [visual.get('reason') or 'Visual quality below the configured review level']
    return chosen,dict(status='repaired' if passed else 'best_effort',execution_status='completed',
        quality_passed=passed,remaining_issues=list(dict.fromkeys(issues)),continue_pipeline=True,
        whole_draft_retry_allowed=False)
