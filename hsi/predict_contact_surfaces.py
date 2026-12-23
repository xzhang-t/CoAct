"""Predict small missing contact-support assets from fresh original-scene evidence."""
import hsi_paths
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hsi.contact_surface_assets import read, write, validate, export_assets

PROMPT='''Author missing contact-critical geometry for a PRE-DRAFT scene inspection.
Use only this original image, its calibrated camera, current-run ray-hit samples,
and action. NO human pose, body targets, previous proxies or fitted results are supplied.
This is a small isolated geometry test, not a new human motion prediction.
Propose only the requested functional surfaces. Check whether a surface is already
present, fragmented, occluded, or truly missing. Incomplete visibility is not proof
of missing geometry. An inferred slab can close a fragmented support but must be
labelled a functional approximation, NOT an observed mesh or a new obstacle above
the support. Do not fill the whole room or use full mesh segmentation.

Find scene-specific location, dimensions and apparatus axes from pixels paired
with metric ray hits. Ray hits may hit background and do not certify semantics.
Prefer a bounded rectangular slab for mattress support or pedal, with explicit
uncertainty, rejected background evidence and source sample IDs. Do not pretend
pedals are measured if the hits lie on the floor. For a crank/pedal pair, estimate
the pivot and lateral axis from the machine housing and frame, retain uncertainty
in unobserved crank radius and pedal size, and use opposing radial positions.
No body targets may determine these coordinates.

Return English JSON ONLY, schema:
{"version":"contact_surface_assets_v1","units":"metres",
"coordinate_system":"world_z_up","preview_frames":60,"fps":30,
"inspection":{"needed_surfaces":[...],"present_geometry":[...],
"missing_or_incomplete":[...],"rejected_evidence":[...],"limitations":[...]},
"parts":[{"id":"safe_ascii_name","primitive":"box",
"center_world":[x,y,z],"axes_world":{"x":[1,0,0],"y":[0,1,0],"z":[0,0,1]},
"size_m":[length,width,thickness],"contact_face":{"axis":2,"side":1},
"geometry_status":"inferred","evidence":"metric sample IDs and image evidence",
"assumptions":["..."],"position_uncertainty_m":0.03,
"extendable_m":{"x-":0.0,"x+":0.0,"y-":0.0,"y+":0.0},
"motion":null}],"unresolved":[]}

Every part is an approximation slab, so geometry_status is ALWAYS exactly "inferred", even when
scan hits partly observe the surface; describe partial observation in evidence.
axes_world gives the slab's three local axes as world unit vectors: "x" is the direction of
size_m[0] (usually the length), "y" of size_m[1], "z" of size_m[2]; they must be orthonormal and
right-handed (x cross y = z). For a horizontal support, "z" is world +Z. Size is in local
axes, center at slab centre, contact face at its TOP (not its centre).
extendable_m: for each side face of the slab along its local x / y axes ("x-" = the face at -size_m[0]/2 along "x",
"x+" the opposite one, likewise "y-"/"y+"), how many metres that edge could still move OUTWARD and stay on the real
surface. 0 for an edge that is measured or bounded by observed geometry (a wall, a panel, a visible edge); for an edge you
deliberately truncated because the real extent is unmeasured, the extra distance up to your plausible maximum (e.g. a
mattress back edge truncated at y 2.98 whose wall may be anywhere up to 3.3 -> 0.32). Later stages may grow the slab
only within these numbers, so never overstate them.
Only for moving pedals, motion={"type":"orbit_translation",
"controller_id":"unique_pedal_controller","pivot_world":[x,y,z],
"axis_world":[unit3],"preview_period_frames":60,"evidence":"..."}.
The pedal centre orbits around pivot, keeps the box orientation constant (level
tread surface), and returns after 60 frames. Use the same pivot and axis for the
two pedals; lateral offsets along the axis are preserved. This is a diagnostic
cycle, NOT timing for a future human draft. A later author supplies its own timings.
All numbers finite, metres, world Z up. Do not add hand grasps or body poses.
Keep unresolved items explicit. If no defensible geometry exists, return no part
for that surface rather than arbitrarily placing one.
Sparse ray hits make thin parts look fragmented: every static slab is afterwards checked
against the unsimplified full mesh and dropped if its contact face already exists there.
INPUT:\n'''


def predict(dest,stage,prompt,camera,mesh_source,focus=None,context_images=()):
    from hsi.select_video_contact_keyframes import invoke
    result=invoke(dest,stage,prompt,[Path(camera['image'])]+[Path(p) for p in context_images])
    # Numerical precision repair only; keep raw response and report exact repairs.
    repairs=[]
    for p in result['parts']:
        # Named axes: a nested basis list was read as rows in some answers and as columns in others (bathtub rim slab rotated across the
        # tub). basis_columns_world = matrix whose COLUMNS are x,y,z.
        p['basis_columns_world']=np.column_stack([p['axes_world'][k] for k in 'xyz']).tolist()
        B=np.asarray(p['basis_columns_world'],float);U,_,V=np.linalg.svd(B);Q=U@V
        if np.linalg.norm(Q-B)>0.002 or np.linalg.det(Q)<0:raise ValueError('Predicted basis is not a rotation')
        if not np.array_equal(B,Q):repairs.append(dict(id=p['id'],basis_delta=float(np.linalg.norm(Q-B))));p['basis_columns_world']=Q.tolist()
        p['axes_world']={k:Q[:,i].tolist() for i,k in enumerate('xyz')}
        if p.get('motion'):
            a=np.asarray(p['motion']['axis_world']);norm=np.linalg.norm(a)
            if abs(norm-1)>.002:raise ValueError('Invalid predicted rotation axis')
            p['motion']['axis_world']=(a/norm).tolist()
        # A slab is always an approximation; keep the model's own observation label as provenance.
        if p.get('geometry_status')!='inferred':
            repairs.append(dict(id=p['id'],geometry_status_from=p.get('geometry_status'),geometry_status_to='inferred'))
            p['observation_status']=p.get('geometry_status');p['geometry_status']='inferred'
    validate(result)
    # Drop static slabs whose contact face the unsimplified official mesh already contains .
    from hsi.surface_coverage import coverage_report
    coverage=coverage_report(result['parts'],mesh_source,focus=focus)
    kept={r['id'] for r in coverage if r['kept']}
    result['dropped_present_in_full_mesh']=[dict(part=p,coverage=next(r for r in coverage if r['id']==p['id'])) for p in result['parts'] if p['id'] not in kept]
    result['parts']=[p for p in result['parts'] if p['id'] in kept];validate(result)
    return result,coverage,repairs


def complete(folder, scope, plan=None, destination=None, focus=None, radius=None, context_images=()):
    """Isolated output allows local completion without replacing same-run assets.

    Inputs still come exclusively from the original scene and semantic plan.
    Callers must not pass body targets or current poses in scope/plan.
    """
    folder=Path(folder).resolve();destination=Path(destination) if destination is not None else folder
    measurement=read(folder/'scene_measurements.json');camera=read(folder/'reference_camera.json')
    samples=measurement['uniform_view_samples']
    if focus is not None and len(focus):
        # LOCAL completion -- only the scan samples within `radius` (default LOCAL_COMPLETION_RADIUS_M 0.6 m) of the focus regions (where a
        # contact found no surface), not the whole view (~150 KB -> a few KB). The focus points themselves are not sent: the model still
        # sees only original scan evidence + the image.
        F=np.asarray(focus,float).reshape(-1,3);W=np.asarray([s['world'] for s in samples],float);r=float(radius or os.environ.get('LOCAL_COMPLETION_RADIUS_M',0.6))
        near=np.where(np.min(np.linalg.norm(W[:,None,:]-F[None],axis=2),axis=1)<=r)[0]
        chosen=near if len(near)<=1600 else near[np.unique(np.linspace(0,len(near)-1,1600).round().astype(int))]
    else:
        chosen=np.unique(np.linspace(0,len(samples)-1,min(1600,len(samples))).round().astype(int))
    compact=[dict(id=int(i),uv=samples[i]['uv'],world=np.round(samples[i]['world'],4).tolist(),normal=np.round(samples[i]['normal'],3).tolist()) for i in chosen]
    inputs=dict(scope=scope,action=(folder/'action.txt').read_text(),camera=camera,samples=compact,
                sampling=('Fresh original-scan ray hits in the local regions to inspect (all hits there)' if focus is not None and len(focus) else 'Fresh original-scan ray hits, uniformly subsampled')+'; camera-facing normals are not object outward normals.')
    if plan:inputs['current_guidance_plan']=read(plan)
    # (hsi/context_views.py): other real DSLR photos of the inspected regions, chosen geometrically, unmarked.
    if context_images:inputs['context_photos']=('Images 2-%d are other real DSLR photos of the same scene that see the regions to inspect (different viewpoints, no calibration supplied, nothing drawn on them). '
        'Use them as visual evidence of which surfaces exist there and what stands on them; metric geometry still comes only from the samples of image 1.')%(1+len(context_images))
    dest=destination/'surface_prediction';dest.mkdir(parents=True,exist_ok=False)
    write(dest/'inputs.json',inputs)
    mesh_source=read(folder/'inputs.json')['mesh_source']
    result,coverage,repairs=predict(dest,'prediction',PROMPT+json.dumps(inputs),camera,mesh_source,focus,context_images)
    write(dest/'numeric_precision_repairs.json',repairs);write(dest/'full_mesh_coverage.json',coverage)
    # Visual check of the kept slabs: a misplaced slab gets one re-prediction with the model's correction; slabs that still fail are
    # dropped.
    from hsi.surface_visual_check import visual_check
    verdicts=visual_check(dest/'visual_check',result['parts'],camera,mesh_source,'check')
    bad={k:v for k,v in verdicts.items() if not v.get('on_surface')}
    if bad:
        feedback='\nA VISUAL CHECK REJECTED THESE SLABS OF YOUR PREVIOUS ANSWER (re-place them on the real surface, or return no part for a surface you cannot place):\n'+json.dumps(dict(previous_parts=[p for p in result['parts'] if p['id'] in bad],verdicts=bad))
        result,coverage,repairs=predict(dest,'prediction_retry',PROMPT+json.dumps(inputs)+feedback,camera,mesh_source,focus,context_images)
        write(dest/'numeric_precision_repairs_retry.json',repairs);write(dest/'full_mesh_coverage_retry.json',coverage)
        verdicts=visual_check(dest/'visual_check',result['parts'],camera,mesh_source,'check_retry')
        bad={k:v for k,v in verdicts.items() if not v.get('on_surface')}
        result['dropped_visual_check']=[dict(part=p,verdict=bad[p['id']]) for p in result['parts'] if p['id'] in bad]
        result['parts']=[p for p in result['parts'] if p['id'] not in bad];validate(result)
    write(destination/'contact_surface_assets.json',result)
    export_assets(result,destination/'contact_surface_assets')
    print('SURFACES_PREDICTED',folder.name,len(result['parts']),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--scope',required=True)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--destination',type=Path,help='write the result here (shared per-example completion) instead of --folder')
    args=parser.parse_args();assert hsi_paths.on_compute()
    complete(args.folder,args.scope,args.plan,args.destination)


if __name__=='__main__':main()
