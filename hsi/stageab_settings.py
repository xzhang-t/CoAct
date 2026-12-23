"""Shared rich-contact Stage A/B policy for draft and aligned-video adapters.

Only source pose/contact I/O belongs in the adapters. The VPoser diagnostic
branch executes once after B by default. Standard-library-only policy code.
"""
import hsi_paths
import copy
import math
import os
import shlex
from pathlib import Path

PROFILE = 'rich_stageabc_v3_20261018'
VPOSER = Path(hsi_paths.VPOSER)
SELF_PAIRS = ['@left_arm:@torso', '@right_arm:@torso', '@left_arm:@right_arm',
              '@left_leg:@right_leg', '@left_thigh:@left_shin', '@right_thigh:@right_shin']
# every anatomical patch maps to a group. Before, only palms/soles/knees/index tips were listed and
# calf/instep/heel/thigh/shin/elbow/gluteal/back/chest contacts never selected their limb for B, however far off.
LIMBS = {**{f'{s}_{p}': f'{s}_leg' for s in ('left', 'right') for p in ('sole', 'knee_surface', 'instep', 'calf', 'heel', 'shin_surface', 'thigh_surface')},
         **{f'{s}_{p}': f'{s}_arm' for s in ('left', 'right') for p in ('palm', 'index_tip', 'elbow_surface')},
         **{p: 'torso' for p in ('gluteal', 'left_gluteal', 'right_gluteal', 'back', 'chest_surface')},
         # body contact registry parts added 
         **{f'{s}_achilles': f'{s}_leg' for s in ('left', 'right')}, **{f'{s}_forearm': f'{s}_arm' for s in ('left', 'right')},
         **{p: 'torso' for p in ('abdomen', 'lower_back')}}


def add_arguments(parser):
    parser.add_argument('--ambiguous-contact-radius', type=float, default=.10,
                        help='Tangent-plane radius in metres for explicitly ambiguous contact positions; 0 keeps legacy points')
    parser.add_argument('--scene-sdf',type=Path,help='Static scene-volume SDF; both A and B/C query this same field and verify its scene hash.')
    parser.add_argument('--scene-sdf-samples',choices=['surface','volume'],default='surface')
    parser.add_argument('--stage-a-policy',choices=['auto','collision_first','weighted'],default='auto',
                        help='auto uses collision-first rigid search when an explicit scene SDF is supplied; weighted replays historical A')
    parser.add_argument('--stage-a-translation-only',action='store_true',help='Explicit collision-first A comparison: freeze global orientation as well as local joints')
    parser.add_argument('--scene-assets',type=Path,help='Evidence-labelled contact_surface_assets.json; merge into each frame collision scene')
    parser.add_argument('--scene-asset-transforms',type=Path,help='Explicit per-frame world matrices for moving assets; preview cycles are forbidden')
    parser.add_argument('--scene-asset-spacing',type=float,default=.02,help='Dense proxy face grid spacing in metres')
    parser.add_argument('--pose-profile', choices=['shared', 'astra_initialization'], default='shared',
                        help='Astra repair inputs use lower pose trust and evidence-based contact orientation')
    parser.add_argument('--iterations', '--n-iters', dest='iterations', type=int, default=400)
    parser.add_argument('--vposer', type=Path, default=VPOSER)
    parser.add_argument('--w-vposer', type=float, default=.001)
    parser.add_argument('--w-self', type=float, default=.01)
    parser.add_argument('--self-margin', type=float, default=.005)
    parser.add_argument('--self-collision', action='append', default=[])
    parser.add_argument('--disable-self-collision', action='store_true')
    parser.add_argument('--direction-scale', type=float, default=.875)
    parser.add_argument('--a-extra', default='', help='Explicit experimental overrides, recorded in settings')
    parser.add_argument('--b-extra', default='', help='Explicit experimental overrides, recorded in settings')
    parser.add_argument('--no-post-b-vposer', action='store_true', help='Explicit ablation: stop at B')
    parser.add_argument('--post-b-iterations', type=int, default=400)
    parser.add_argument('--projection-iterations', type=int, default=250)
    # the single A/B/C config. Off by default (historical flags unchanged); on with this flag or env ABC_CONFIG=<path>|1. Then A/B get
    # abc_config.json defaults, --a-extra/--b-extra are appended as recorded overrides.
    parser.add_argument('--abc-config', type=Path, default=None, help='hsi/abc_config.json: draft and video A/B/C flags from ONE config (abc_config.py)')


def settings(args):
    if not math.isfinite(args.ambiguous_contact_radius) or not 0 <= args.ambiguous_contact_radius <= .25:
        raise ValueError('Ambiguous contact radius must be between 0 and 0.25 m')
    if args.iterations < 1: raise ValueError('Stage A/B iterations must be positive')
    if args.post_b_iterations<1 or args.projection_iterations<1: raise ValueError('Post-B iteration counts must be positive')
    for key in ['w_vposer','w_self','self_margin','direction_scale']:
        if not math.isfinite(getattr(args,key)) or getattr(args,key)<0: raise ValueError(key)
    if not .005<=args.scene_asset_spacing<=.05:raise ValueError('Scene asset spacing must be 0.005..0.05 m')
    if args.stage_a_policy=='collision_first' and not args.scene_sdf:raise ValueError('Collision-first A requires --scene-sdf')
    collision_first=args.stage_a_policy=='collision_first' or (args.stage_a_policy=='auto' and args.scene_sdf is not None)
    if args.stage_a_translation_only and not collision_first:raise ValueError('Translation-only proposal search requires collision-first A with a scene SDF')
    cfg = dict(profile=PROFILE, pose_profile=args.pose_profile, iterations=args.iterations,
        ambiguous_contact_radius_m=args.ambiguous_contact_radius,
        scene_sdf=str(args.scene_sdf.resolve()) if args.scene_sdf else None,
        scene_sdf_samples=args.scene_sdf_samples,
        scene_assets=str(args.scene_assets.resolve()) if args.scene_assets else None,
        scene_asset_transforms=str(args.scene_asset_transforms.resolve()) if args.scene_asset_transforms else None,
        scene_asset_spacing=args.scene_asset_spacing,
        A=dict(optimizer='adam', lr=.005, normal_scale=.05, direction_scale=0,
               policy='scene_sdf_rigid_escape' if collision_first else 'weighted',
               translation_only=args.stage_a_translation_only,
               effective_contact_loss_weight=0 if collision_first else None),
        B=dict(optimizer='sgd', lr=.005, momentum=.9, normal_scale=1,
               direction_scale=args.direction_scale, self_weight=args.w_self,
               self_margin=args.self_margin, self_pairs=[] if args.disable_self_collision else (args.self_collision or SELF_PAIRS),
               same_leg_weight_scale=.25, same_leg_deep_scale=1, same_leg_deep_threshold=.01,
               same_leg_margin=0, same_leg_peak_scale=5, knee_guard=True,
               uncertain_foot_normal_weight=.05, uncertain_foot_direction_weight=.02,
               uncertain_foot_tolerance_deg=10, pose_reg_weight=.01,
               joint_weights=dict(base=10,spine=20,neck=50,head=50,affected=1,proximal=3),
               vposer=str(args.vposer.resolve()) if args.vposer else None, vposer_weight=args.w_vposer),
        a_extra=shlex.split(args.a_extra), b_extra=shlex.split(args.b_extra),
        execution='A and B for every frame with operational rich contacts; otherwise preserve input with zero-iteration diagnostics',
        contact_policy='Preserve supplied rich attributes, evidence and optimization settings; never invent unknown orientation',
        post_B_refinement=not args.no_post_b_vposer,
        C=dict(method='VPoser projection diagnosis then one contact-aware correction',
               iterations=args.post_b_iterations, projection_iterations=args.projection_iterations,
               projection_lr=.03, projection_latent_weight=.001, projection_trigger_deg=12.,
               max_adjusted_joints=4, selected_weight_base=300., selected_weight_cap=600.,
               direction_trigger_deg=25., direction_tolerance_deg=15., direction_weight_floor=.4 if os.environ.get('LEGACY_CONTACT_DIRECTION') else None,  # None: C does not boost contact directions
               direction_scale=args.direction_scale, update_rounds=1))
    apply_abc_config(cfg, args)
    if args.pose_profile == 'astra_initialization':
        from astra_initialization_contacts import PROFILE as astra_profile
        cfg['profile'] = astra_profile
        cfg['B'].update(uncertain_foot_normal_weight=0., uncertain_foot_direction_weight=0.,
                        joint_weights=dict(base=2,spine=3,neck=10,head=10,affected=.5,proximal=1),
                        free_input_orientation_joints=['left_wrist','right_wrist','left_ankle','right_ankle','left_foot','right_foot'],
                        knee_settings=dict(w_flex_preserve=0., w_shin=0.))
        cfg['contact_policy'] = 'Compile supported hand/foot orientation with angular tolerance; retain missing evidence explicitly; no input-direction preservation'
    return cfg


def apply_abc_config(cfg, args):
    """abc_config.json defaults -> a_extra / b_extra (config first, CLI overrides after: argparse last-wins), recorded with the
    config path + sha256, the CLI overrides and the normalized effective flags (abc_config.py compare checks draft vs video on these)."""
    if getattr(args, 'abc_config', None) is None and os.environ.get('ABC_CONFIG', '1') in ('', '0'): return cfg  # ABC_CONFIG=0: historical flags
    import abc_config
    path = abc_config.path(getattr(args, 'abc_config', None))
    conf = abc_config.load(path); a_def, b_def = abc_config.default_flags(conf)
    if conf.get('self_collision'):
        sc=conf['self_collision'];cfg['B'].update(self_policy=sc['policy'],self_weight=sc['weight'],self_margin=0.,self_pairs=abc_config.cross_body_pairs(),
            self_tolerance_m=sc['tolerance_m'],self_depth_scale_m=sc['depth_scale_m'],self_peak_scale=sc['peak_scale'])
        if args.disable_self_collision:
            cfg['B'].update(self_policy='legacy',self_weight=0.,self_pairs=[])
            b_def+=['--self_collision_policy','legacy','--w_self','0']
        elif args.w_self != .01:
            # Preserve the adapter's explicit nondefault CLI weight after config defaults.
            cfg['B']['self_weight']=args.w_self
            cfg['b_extra']=['--w_self',str(args.w_self),*cfg['b_extra']]
    if conf['defaults']['stage_a_policy'] == 'collision_first' and cfg['A']['policy'] != 'scene_sdf_rigid_escape':
        raise ValueError('abc_config: collision-first A needs --scene-sdf (and not --stage-a-policy weighted)')
    cli_a, cli_b = cfg['a_extra'], cfg['b_extra']; cfg['a_extra'], cfg['b_extra'] = a_def + cli_a, b_def + cli_b
    eff = dict(A=abc_config.normalize(cfg['a_extra']), B=abc_config.normalize(cfg['b_extra']))
    cfg['abc_config'] = dict(path=str(path.resolve()), sha256=abc_config.sha256(path), version=conf['version'], defaults=dict(A=a_def, B=b_def),
        cli_overrides=dict(A=cli_a, B=cli_b), effective=eff,
        cli_overrides_redundant=eff == dict(A=abc_config.normalize(a_def), B=abc_config.normalize(b_def)))
    return cfg


def prepare_scene(source,work,cfg,frame,frame_domain):
    from scene_asset_bundle import attach_to_input
    return attach_to_input(source,work,cfg,frame,frame_domain)


def inherit_scene_settings(cfg,document):
    """Only explicit source metadata is inherited; never search old experiments."""
    if not cfg.get('scene_assets') and document.get('scene_assets'):
        for key in ['scene_assets','scene_asset_transforms']:
            if not cfg.get(key) and document.get(key):cfg[key]=str(Path(document[key]).resolve())
    return cfg


def prepare_contacts(doc, cfg=None):
    """Require rich records; keep source-specific evidence and constraints intact."""
    result=copy.deepcopy(doc)
    if 'contacts' not in result: raise ValueError('Expected rich contacts document')
    for c in result['contacts']:
        missing=[k for k in ['id','body_part','body_patch','target_position_world',
                             'contact_type','surface_normal','body_orientation'] if k not in c]
        if missing: raise ValueError(f"Contact {c.get('id','?')} is not rich: missing {missing}")
        if not isinstance(c['surface_normal'],dict) or 'world' not in c['surface_normal']:
            raise ValueError('surface_normal.world must be supplied (null if unknown)')
        if not isinstance(c['body_orientation'],dict): raise ValueError('body_orientation must be a mapping')
        c.update(feature=c['body_part'], vertices=c['body_patch']['vertices'], target_world=c['target_position_world'])
        source=c.get('provenance',{}).get('source_point',{})
        if isinstance(source,dict) and 'source' in source: c.setdefault('source',source['source'])
    if cfg and cfg['pose_profile'] == 'astra_initialization':
        from astra_initialization_contacts import compile_contacts
        result = compile_contacts(result)
    if cfg and 'ambiguous_contact_radius_m' in cfg:
        from ambiguous_contact_regions import compile_regions
        result = compile_regions(result, cfg['ambiguous_contact_radius_m'])
    return result


def save_frame_policy(work, doc, cfg):
    import json
    if 'contact_region_policy_report' in doc:
        (work/'contact_region_policy_report.json').write_text(json.dumps(doc['contact_region_policy_report'],indent=2)+'\n')
    if cfg['pose_profile'] == 'astra_initialization':
        (work/'contact_policy_report.json').write_text(json.dumps(doc['contact_policy_report'],indent=2)+'\n')
        (work/'knee_guard_settings.json').write_text(json.dumps(cfg['B']['knee_settings'],indent=2)+'\n')


def affected_limbs(metrics):
    """Same soft preservation selection for either pose source; not a B gate."""
    affected=set()
    for c in metrics.get('rich_contacts',{}).get('after',[]):
        normal=c.get('normal_constraint_enabled') and c.get('normal_error_deg') is not None and c['normal_error_deg']>25
        direction=c.get('direction_constraint_enabled') and c.get('direction_error_deg') is not None and c['direction_error_deg']>30
        if c['feature'] not in LIMBS: print('AFFECTED_LIMBS_UNKNOWN_FEATURE', c['feature'], flush=True)  # no silent skip
        if (c['position_error_m']>.04 or normal or direction) and c['feature'] in LIMBS:
            affected.add(LIMBS[c['feature']])
    for limb,depth in metrics.get('parts_max_cm',{}).items():
        # spine penetration selects the torso too
        if limb in ['left_arm','right_arm','left_leg','right_leg','spine'] and depth>=2: affected.add('torso' if limb=='spine' else limb)
    return sorted(affected)


def common_command(python, solver, model, gender, contacts, cfg):
    result=[str(python),str(solver),'--frame','0','--push','scene','--n_iters',str(cfg['iterations']),
            '--no_ply','--native_smplx_model',str(model),'--native_gender',gender,
            '--rich_contacts',str(contacts),'--device','cuda']
    if cfg.get('scene_sdf'):result+=['--penetration_model','scene_sdf','--scene_sdf',cfg['scene_sdf'],'--scene_sdf_samples',cfg.get('scene_sdf_samples','surface')]
    return result


def self_options(cfg):
    b=cfg['B']; flags=['--w_self',str(b['self_weight']),'--self_margin',str(b['self_margin']),
        '--same_leg_self_weight_scale','.25','--same_leg_self_deep_scale','1',
        '--same_leg_self_deep_threshold','.01','--same_leg_self_margin','0','--same_leg_self_peak_scale','5']
    for pair in b['self_pairs']: flags+=['--self_collision',pair]
    return flags


def command_a(common, source, output, cfg):
    result=common+['--input_npz',str(source),'--output_npz',str(output),'--freeze_joints','@all',
        '--free_global_orient','--rich_normal_scale','.05','--rich_direction_scale','0',
        '--optimizer','adam','--lr','.005']
    if cfg['A'].get('policy')=='scene_sdf_rigid_escape':
        result+=['--stage_a_collision_first','--rich_position_scale','0','--w_pen','200','--w_pen_deep','200']
        if cfg['A'].get('translation_only'):
            result.remove('--free_global_orient');result.append('--rigid_translation_only')
    return result+cfg['a_extra']


def command_b(common, source, output, cfg, affected):
    b=cfg['B']
    w=b['joint_weights']
    result=common+['--input_npz',str(source),'--output_npz',str(output),'--freeze_transl',
        '--no_new_pen','--w_harm','200','--rich_normal_scale','1','--rich_direction_scale',str(b['direction_scale']),
        '--reg_weight',str(b['pose_reg_weight']),'--pose_reg_metric','geodesic','--joint_reg_weight',f"@all={w['base']}",
        '--joint_reg_weight',f"@spine={w['spine']}",'--joint_reg_weight',f"neck={w['neck']}",'--joint_reg_weight',f"head={w['head']}",
        '--knee_guard',
        '--optimizer','sgd','--lr','.005','--momentum','.9']+self_options(cfg)
    if b['uncertain_foot_normal_weight'] or b['uncertain_foot_direction_weight']:
        result+=['--preserve_uncertain_feet','--foot_preserve_normal_weight',str(b['uncertain_foot_normal_weight']),
                 '--foot_preserve_direction_weight',str(b['uncertain_foot_direction_weight']),
                 '--foot_preserve_tolerance_deg',str(b['uncertain_foot_tolerance_deg'])]
    if 'knee_settings' in b:
        work=Path(common[common.index('--rich_contacts')+1]).parent
        result+=['--knee_guard_settings',str(work/'knee_guard_settings.json')]
    if b['vposer_weight']>0:
        if not b['vposer']: raise ValueError('VPoser prior requires its checkpoint directory')
        result+=['--vposer',b['vposer'],'--w_vposer',str(b['vposer_weight'])]
    if affected: result+=['--pen_parts',','.join('@'+x for x in sorted(affected))]
    for limb in sorted(affected):
        if limb=='torso': continue  # torso joins --pen_parts only; spine/neck/head regularisation unchanged
        result+=['--joint_reg_weight','@'+limb+'='+str(w['affected'])]; side=limb.split('_')[0]
        for joint in ([side+'_hip'] if limb.endswith('leg') else [side+'_collar',side+'_shoulder']):
            result+=['--joint_reg_weight',joint+'='+str(w['proximal'])]
    for joint in b.get('free_input_orientation_joints',[]):
        result+=['--joint_reg_weight',joint+'=0']
    return result+cfg['b_extra']


def command_preserve(common, source, output, cfg):
    result=common.copy(); i=result.index('--rich_contacts'); del result[i:i+2]
    result[result.index('--n_iters')+1]='0'
    return result+['--input_npz',str(source),'--output_npz',str(output),
                   '--freeze_joints','@all','--freeze_transl']+self_options(cfg)


def solver_environment(root, snapshot):
    """Both adapters use the same existing VPoser-v2 dependency checkout."""
    import os
    env=os.environ.copy()
    paths=[snapshot,root/'align3d',Path(hsi_paths.HUMAN_BODY_PRIOR)]
    env['PYTHONPATH']=os.pathsep.join(str(p) for p in paths)+os.pathsep+env.get('PYTHONPATH','')
    return env


def snapshot_sources(root, snapshot, adapter):
    import shutil
    snapshot.mkdir(parents=True,exist_ok=True)
    for name in ['optimize_frame_pose.py','rich_contact_loss.py','native_self_collision.py','self_collision_policy.py',
                 'knee_pose_guard.py','vposer_pose_prior.py','joint_pose_regularization.py','check_collision_floating.py','penetration_loss.py','scene_sdf.py','build_scene_sdf.py','rigid_scene_escape.py','contact_target_region.py',
                 # seated body-region allowance (--support_region_allowance) + scene_in_body (was imported from live align3d)
                 'scene_in_body.py','support_regions.py','smplx_support_regions.npz','build_smplx_support_regions.py',
                 'pose_metric.py',  # unified metric (--unified_metric)
                 'gpu_geom.py','gpu_voxel.py',  # GPU nearest-point / segment queries (pose_metric) + voxel ops (scene_sdf, build_scene_sdf, scene_in_body)
                 'contact_points.py','body_contact_surface.py','body_contact_surfaces.json']:  # common anatomical surfaces and point contacts
        shutil.copy2(root/'align3d'/name,snapshot/name)
    for p in [Path(__file__),Path(adapter),root/'hsi/post_b_vposer.py',
              root/'hsi/astra_initialization_contacts.py',
              root/'hsi/ambiguous_contact_regions.py',
              root/'hsi/scene_asset_bundle.py',root/'hsi/contact_surface_assets.py',
              root/'hsi/automatic_pose_refinement.py',root/'hsi/optimize_sparse_pose.py',
              root/'hsi/abc_config.py',root/'hsi/abc_config.json']:  # the single A/B/C config (provenance)
        shutil.copy2(p,snapshot/p.name)
    for source,name in [('hsi/director/fit_candidates.py','director_fit_candidates.py'),
                        ('hsi/keyframe_repair/fit_candidates.py','keyframe_fit_candidates.py'),
                        ('hsi/vposer_fit_keep_joints.py','vposer_fit_keep_joints.py'),
                        ('hsi/vposer_fit_diagnostics.py','vposer_fit_diagnostics.py')]:
        shutil.copy2(root/source,snapshot/name)


def write_post_b_request(work, cfg, preservation=None):
    """post_b_request.json of one keyframe (also written for a keyframe that fell back before C, so keyframe repair can replay it)."""
    import json
    if not cfg['B']['vposer']:raise ValueError('Post-B VPoser diagnosis requires a checkpoint directory')
    request=dict(input_npz=str(work/'stage_B.npz'),contacts=str(work/'contacts.json'),
        baseline_report=str(work/'stage_B.metrics.json'),stage_b_command=str(work/'stage_B_command.json'),
        output_npz=str(work/'stage_C.npz'),output_dir=str(work/'post_b_vposer'),
        vposer=cfg['B']['vposer'],policy=cfg['C'])
    if preservation:request['joint_preservation']=preservation   # polished free arms (arm_polish.protected)
    path=work/'post_b_request.json';path.write_text(json.dumps(request,indent=2)+'\n');return path


def finish_after_b(root, work, cfg, run, preservation=None):
    """One shared post-B connection; adapters publish its output as final."""
    import sys
    if not cfg['post_B_refinement']:return work/'stage_B.npz'
    path=write_post_b_request(work,cfg,preservation)
    # Run the recorded code snapshot, not a concurrently mutable source file.
    script=work.parent/'source_snapshot/post_b_vposer.py'
    run([sys.executable,str(script),'--request',str(path)],'post_B')
    if not (work/'post_b_vposer/run.json').is_file() or not (work/'stage_C.metrics.json').is_file():
        raise RuntimeError('Post-B refinement did not complete; do not publish B as refined')
    return work/'stage_C.npz'


def stage_candidates(work, inp, since=0.):
    """every finished, finite stage pose of one keyframe, latest stage first
    [(label, npz)]: C (post-B completed), B, A (each with its metrics, written after `since`), then the input pose, always present."""
    import numpy as np
    from pathlib import Path
    work = Path(work); out = []
    for label, p in (('C', work / 'stage_C.npz'), ('B', work / 'stage_B.npz'), ('A', work / 'stage_A.npz'), ('input', Path(inp))):
        if not p.is_file(): continue
        if label != 'input' and (p.stat().st_mtime < since or not p.with_suffix('.metrics.json').is_file()): continue
        if label == 'C' and not (work / 'post_b_vposer/run.json').is_file(): continue
        try: ok = bool(np.isfinite(np.load(p)['verts_world']).all())
        except Exception: ok = False
        if ok: out.append((label, p))
    return out
