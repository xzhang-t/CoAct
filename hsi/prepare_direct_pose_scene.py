"""Import ORIGINAL scene inputs and measure an unlabelled view grid for direct poses."""
import hsi_paths
import argparse,json,os,sys,shutil,hashlib
from pathlib import Path
import bpy,numpy as np
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from import_scene_to_blend import vertex_color_material
from reference_camera import camera_for

def floor_estimate(samples,vertex_z=None):
    """(floor_z, floor_candidates, floor_source, warning) from the view-ray samples. no up-facing
    hit in the lower 35 % of the image (floor out of view / occluded) no longer IndexErrors on candidates[0]: the window widens to the whole
    image (n_z > .8); with no up-facing hit at all the floor is the lowest dense 2.5 cm bin of the scan vertices (vertex_z, world z)."""
    def bins(z):b=np.round(np.asarray(z,float)/.025).astype(int);levels,counts=np.unique(b,return_counts=True);return levels,counts
    def cands(levels,counts):return [dict(z=round(float(levels[i]*.025),3),count=int(counts[i])) for i in np.argsort(counts)[::-1][:10]]
    floor=[s['world'][2] for s in samples if s['normal'][2]>.9 and s['uv'][1]>.65];source='view_rays_lower_35pct_nz_gt_0.9';warning=None
    if not floor:
        floor=[s['world'][2] for s in samples if s['normal'][2]>.8];source='view_rays_any_uv_nz_gt_0.8';warning='no up-facing ray hit in the lower 35% of the image: floor window widened to the whole image (n_z > .8)'
    if floor:
        levels,counts=bins(floor);candidates=cands(levels,counts);z0=candidates[0]['z'];floor_z=float(np.median([z for z in floor if abs(z-z0)<.04]))
    elif vertex_z is not None and len(vertex_z):
        vertex_z=np.asarray(vertex_z,float);levels,counts=bins(vertex_z);dense=counts>=max(50,.2*counts.max())   # levels ascend (np.unique)
        z0=float(levels[int(np.nonzero(dense)[0][0])]*.025);candidates=cands(levels,counts);floor_z=float(np.median(vertex_z[np.abs(vertex_z-z0)<.04]))
        source='mesh_vertices_lowest_dense_bin';warning='no up-facing ray hit anywhere in the view: floor = lowest dense 2.5 cm bin of the scan vertices (count >= 20% of the densest bin)'
    else:raise ValueError('no floor estimate: no up-facing ray hits and no mesh vertices')
    if warning:print('WARNING prepare_direct_pose_scene:',warning,'| floor_z',round(floor_z,3),'| source',source,flush=True)
    return floor_z,candidates,source,warning

def main():
    p=argparse.ArgumentParser();p.add_argument('--plans-dir',type=Path);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--example',required=True);p.add_argument('--method',choices=['direct','ik','motion'],default='direct');a=p.parse_args()
    assert hsi_paths.on_compute()
    source=Path(hsi_paths.EXAMPLES)/a.example;out=a.output_dir.resolve()/a.example;out.mkdir(parents=True,exist_ok=True)
    info=json.loads((source/'scene_info.json').read_text());plan_path=None
    if a.method!='motion':
        if a.plans_dir is None:p.error('--plans-dir is required for direct and ik keyframe preparation')
        plan_path=a.plans_dir/a.example/'plan.json';shutil.copy2(plan_path,out/'plan.json')
    else:shutil.copy2(source/'motion_prompt.txt',out/'action.txt')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.ply_import(filepath=info['paths']['mesh']['path']);scan=max((o for o in bpy.context.scene.objects if o.type=='MESH'),key=lambda o:len(o.data.vertices));scan.name='Original scene scan'
    vertex_color_material(scan,scan.name);cam,calib=camera_for(source,info);cam.name='Original reference camera';bpy.context.view_layer.update()
    mat=scan.data.materials[0];nt=mat.node_tree;vc=next(n for n in nt.nodes if n.type=='VERTEX_COLOR');em=nt.nodes.new('ShaderNodeEmission');nt.links.new(vc.outputs['Color'],em.inputs['Color']);nt.links.new(em.outputs[0],nt.nodes.get('Material Output').inputs['Surface'])
    K=calib['intrinsics'];inv=scan.matrix_world.inverted();samples=[]
    for y in np.linspace(.05,.98,94):
        for x in np.linspace(.03,.97,95):
            direction=cam.matrix_world.to_3x3()@Vector(((x*K['w']-K['cx'])/K['fl_x'],-(y*K['h']-K['cy'])/K['fl_y'],-1))
            hit,q,n,i=scan.ray_cast(inv@cam.location,(inv.to_3x3()@direction).normalized())
            if hit:
                point=scan.matrix_world@q;normal=inv.to_3x3().transposed()@n
                if normal.dot(cam.location-point)<0:normal=-normal
                samples.append(dict(uv=[round(float(x),4),round(float(y),4)],world=list(point),normal=list(normal),source_face_index=i))
    vz=np.empty(len(scan.data.vertices)*3,dtype=np.float32);scan.data.vertices.foreach_get('co',vz);M=np.array(scan.matrix_world);vz=(vz.reshape(-1,3)@M[:3,:3].T+M[:3,3])[:,2]
    floor_z,candidates,floor_source,floor_warning=floor_estimate(samples,vz)
    (out/'scene_measurements.json').write_text(json.dumps(dict(camera_world=list(cam.location),floor_z=floor_z,floor_candidates=candidates,floor_source=floor_source,floor_warning=floor_warning,uniform_view_samples=samples)))
    (out/'reference_camera.json').write_text(json.dumps(calib,indent=2))
    provenance=dict(prediction_mode='continuous_motion' if a.method=='motion' else 'keyframe_poses',method='Fresh scene-measured supports and manually authored limb constraints; analytical IK' if a.method in ['ik','motion'] else 'Fresh direct joint rotations and pelvis placement; forward kinematics only',
        image=str(source/info['image']['name']),mesh_source=info['paths']['mesh']['path'],predicted_contact_regions_used=False,predicted_body_targets_used=False,previous_poses_used=False,previous_targets_used=False,ik_used=a.method in ['ik','motion'],vposer_used=False,external_model_calls=0)
    if plan_path:provenance.update(plan_source=str(plan_path.resolve()),plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest())
    else:provenance.update(planner_used=False,plan_json_used=False,action_source=str(source/'motion_prompt.txt'),action_sha256=hashlib.sha256((source/'motion_prompt.txt').read_bytes()).hexdigest())
    (out/'inputs.json').write_text(json.dumps(provenance,indent=2))
    bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out/'original_scene.blend'),compress=True)
    print('PREPARED',a.example,'camera',list(cam.location),'floor',floor_z,flush=True)

if __name__=='__main__':main();sys.stdout.flush();os._exit(0)
