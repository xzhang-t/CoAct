"""Object-focused scene samples for the motion author.

The full-scene uniform_view_samples are a camera ray grid: their density follows image area (walls/floor ~65%, the ladder 25 of 685
points) and occluded faces (far rail, inner tub) have none. Here:
  1. one short VLM call boxes every plan object on the reference image (+ 3-5 points ON the object);
  2. SAM 2.1 cuts the object mask from box + points; the GT depth (mesh ray hits of the calibrated reference camera) of the mask
     pixels gives the object's visible 3D points (depth-gated by the seed points against background seen through gaps);
  3. the object region on the mesh = faces inside the 3D hull of those points or within HULL_PAD of them (occluded parts included);
  4. area-uniform, voxel-thinned samples per object (budget split by area), a 'nearby' layer of the rest of the mesh within NEAR_M
     of the objects (unlisted obstacles), and a sparse background layer from the view samples beyond it.
Each sample: {sample_id, object_id, uv, world, normal, visible}; visible=False = mesh geometry hidden from / outside the camera.
Normals face the camera for visible samples (as the view samples), raw mesh normals otherwise.
    python hsi/object_scene_samples.py --folder <draft scene> --plan <hypothesis interaction_plan.json ...> --destination <dir>
(agent env, compute node; writes <dir>/object_scene_samples.json, <dir>/object_scene_samples.jpg, <dir>/vlm_boxes/)
"""
import hsi_paths
import argparse,json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'hsi'))
from hsi.canonical_motion.model_stages import invoke,dump
SAM=hsi_paths.SAM
OBJECT_BUDGET=int(os.environ.get('OBJECT_SAMPLE_BUDGET','400'));MIN_CONTACT=80;MIN_CLEARANCE=30;BG_BUDGET=int(os.environ.get('BACKGROUND_SAMPLE_BUDGET','80'))
NEAR_M=float(os.environ.get('NEARBY_RADIUS_M','0.5'));NEAR_BUDGET=int(os.environ.get('NEARBY_SAMPLE_BUDGET','200'))
RING=.15;PLANE_TOL=.03;PLANE_MIN=30;OWN_PLANE=.8
CLEARANCE_WEIGHT=.3;DEPTH_MARGIN=.3;HULL_PAD=.04;VISIBLE_TOL=.03;MASK_STRIDE=2

PROMPT='''Locate the scene objects of this motion plan in the attached reference image.
ACTION: {action}
OBJECTS (plan ids): {objects}
For EACH object return an axis-aligned box in normalized image coordinates [x0,y0,x1,y1] (0..1, x right, y down) covering the whole
visible object, and 3-5 points [x,y] that lie ON the object itself (not on background seen through gaps), spread over its extent
(both ends, top and bottom). For large structures (floor, wall, ceiling) box only the part within about 1 m of where the action happens.
If an object is NOT visible in the image (e.g. the acting person's own body), return it with "visible": false, an empty point list and a note.
Return English JSON only: {{"objects":[{{"id":"<plan id>","bbox":[x0,y0,x1,y1],"points":[[x,y],...],"visible":true,"note":"..."}}]}}'''

def absent(x):
    b=x.get('bbox') or [0,0,0,0]
    return x.get('visible') is False or (not x.get('points') and (len(b)!=4 or (b[2]-b[0])*(b[3]-b[1])<=0))


def rays(K,R,o,uv):
    d=np.c_[(uv[:,0]*K['w']-K['cx'])/K['fl_x'],-(uv[:,1]*K['h']-K['cy'])/K['fl_y'],-np.ones(len(uv))]@R.T
    return np.repeat(o[None],len(uv),0),d/np.linalg.norm(d,axis=1,keepdims=True)


def project(K,R,o,P):
    c=(P-o)@R;z=-c[:,2];z_=np.where(np.abs(z)<1e-9,1e-9,z)
    return np.c_[(c[:,0]/z_*K['fl_x']+K['cx'])/K['w'],(-c[:,1]/z_*K['fl_y']+K['cy'])/K['h']],z


def hit(mesh,K,R,o,uv):
    """GT depth: first mesh hit per pixel ray -> (points, ray index, face index)."""
    ro,rd=rays(K,R,o,uv);return mesh.ray.intersects_location(ro,rd,multiple_hits=False)


def background_planes(view,mask,box,W,H):
    """Planes (n, d) of the scene surfaces right around the object: RANSAC on the view samples inside the box grown by RING, outside the
    SAM mask (the wall behind a ladder / wall bars, the floor under a tub)."""
    x0,y0,x1,y1=box;gx,gy=RING*(x1-x0),RING*(y1-y0);rows=[]
    for s in view:
        u,v=s['uv'][0]*W,s['uv'][1]*H
        if x0-gx<=u<=x1+gx and y0-gy<=v<=y1+gy and not mask[min(int(v),H-1),min(int(u),W-1)]:rows.append(s)
    if len(rows)<PLANE_MIN:return []
    P=np.array([s['world'] for s in rows]);N=np.array([s['normal'] for s in rows]);N/=np.linalg.norm(N,axis=1,keepdims=True)
    rng=np.random.default_rng(0);planes=[];left=np.ones(len(P),bool)
    for _ in range(4):
        idx=np.where(left)[0]
        if len(idx)<PLANE_MIN:break
        best=None
        for i in rng.choice(idx,min(300,len(idx)),replace=False):   # one oriented sample defines a plane candidate
            n=N[i];d=-n@P[i];inl=idx[(np.abs(P[idx]@n+d)<PLANE_TOL)&(np.abs(N[idx]@n)>.9)]
            if best is None or len(inl)>len(best[2]):best=(n,d,inl)
        if len(best[2])<PLANE_MIN:break
        n,d,inl=best;planes.append((n,d));left[inl]=False
    return planes


def on_planes(P,N,planes):
    """points lying on one of the planes (within PLANE_TOL, normal parallel to it)"""
    on=np.zeros(len(P),bool)
    for n,d in planes:on|=(np.abs(P@n+d)<PLANE_TOL)&(np.abs(N@n)>.9)
    return on


def object_region(mesh,V,cand,K,R,o):
    """Faces (subset cand) within HULL_PAD of the visible object points V, plus HIDDEN faces inside their 3D hull.
    A camera-visible face belongs to the object only through the mask (bathtub: the hull of the protruding tub end swept over the
    visible bath mats in front of the apron); the hull only adds what the camera cannot see (far rail, inner tub side)."""
    from scipy.spatial import Delaunay,cKDTree   # GPU check: cKDTree 1.4 s vs GPU brute force 3-5 s on 2.5M face centres (kept on CPU)
    C=mesh.triangles_center[cand];near=cKDTree(V).query(C,distance_upper_bound=HULL_PAD)[0]<HULL_PAD
    try:inside=Delaunay(V[::max(1,len(V)//4000)],qhull_options='QJ').find_simplex(C)>=0
    except Exception:inside=np.zeros(len(C),bool)   # degenerate (flat) point set: the pad alone
    extra=np.where(inside&~near)[0]
    if len(extra):
        uv,z=project(K,R,o,C[extra]);inview=(z>0)&np.all((uv>=0)&(uv<=1),1);seen=np.zeros(len(extra),bool)
        if inview.any():
            h,ri,_=hit(mesh,K,R,o,uv[inview]);idx=np.where(inview)[0][ri];seen[idx]=np.linalg.norm(h-C[extra][idx],axis=1)<VISIBLE_TOL
        inside[extra[seen]]=False
    return cand[near|inside]


def main(a):
    import trimesh,cv2
    scene=a.folder.resolve();dest=a.destination.resolve();dest.mkdir(parents=True,exist_ok=True)
    cam=json.loads((scene/'reference_camera.json').read_text());K=cam['intrinsics'];M=np.array(cam['blender_camera_matrix_world']);R,o=M[:3,:3],M[:3,3]
    inputs=json.loads((scene/'inputs.json').read_text()) if (scene/'inputs.json').exists() else {}
    example=scene.name;info=json.loads((Path(hsi_paths.EXAMPLES)/example/'scene_info.json').read_text())
    mesh=trimesh.load(info['paths']['mesh']['path'],process=False)
    objs={};contacted=set()   # union over the hypotheses' plans (same scene; a hypothesis may name an extra object)
    for path in a.plan:
        pl=json.loads(path.read_text());surf={s['id']:s['object_id'] for s in pl.get('surfaces',[])}
        for x in pl['objects']:objs.setdefault(x['id'],dict(id=x['id'],description=x['description']))
        for c in pl.get('contacts',[]):
            for h in c.get('hypotheses',[]):
                contacted.add(surf.get(h.get('surface_id')))
    objs=list(objs.values())
    view=json.loads((scene/'scene_measurements.json').read_text())['uniform_view_samples']
    # the camera model must reproduce the prepared view-sample hits (same ray convention as prepare_direct_pose_scene)
    loc,ir,_=hit(mesh,K,R,o,np.array([s['uv'] for s in view[:200]]));err=float(np.median(np.linalg.norm(loc-np.array([view[i]['world'] for i in ir]),axis=1)))
    assert err<1e-3,f'camera model does not reproduce the view samples (median {err:.4f} m)'
    def validate(d):
        ids={x['id'] for x in objs}
        for x in d['objects']:
            assert x['id'] in ids,f"unknown object id {x['id']}"
            # an object reported not visible (visible false, or a zero-area box with no points) is skipped
            if absent(x):continue
            assert len(x['bbox'])==4 and len(x['points'])>=2,x
        missing=ids-{x['id'] for x in d['objects']};assert not missing,f'objects without a box: {sorted(missing)}'   # also rejects a stale saved answer
    vlm=invoke(dest/'vlm_boxes',PROMPT.format(action=(scene/'action.txt').read_text().strip(),objects=json.dumps(objs)),[Path(cam['image'])],validate,resume=True,max_new_tokens=8000)
    img=cv2.imread(cam['image']);H,W=img.shape[:2];assert (W,H)==(K['w'],K['h']),((W,H),K)
    regions={};visible_pts={};report=dict(objects={},camera_check_median_m=err)
    from ultralytics import SAM as Sam
    sam=Sam(str(SAM))
    for x in vlm['objects']:
        if absent(x):report['objects'][x['id']]=dict(error='not visible in the reference image',note=x.get('note'));continue
        box=np.array(x['bbox'])*[W,H,W,H];pts=np.array(x['points'],float)*[W,H]
        r=sam(img,bboxes=[box.tolist()],points=[pts.tolist()],labels=[[1]*len(pts)],verbose=False)[0];masks=r.masks.data.cpu().numpy().astype(bool)
        pi=pts.astype(int).clip(0,[W-1,H-1]);mask=masks[int(np.argmax([m[pi[:,1],pi[:,0]].mean() for m in masks]))]
        cv2.imwrite(str(dest/f"mask_{x['id']}.png"),mask.astype(np.uint8)*255)
        yy,xx=np.nonzero(mask[::MASK_STRIDE,::MASK_STRIDE]);uv=np.c_[(xx*MASK_STRIDE+.5)/W,(yy*MASK_STRIDE+.5)/H]
        P,_,tri=hit(mesh,K,R,o,uv);SP,_,_=hit(mesh,K,R,o,np.array(x['points'],float))
        dp,ds=np.linalg.norm(P-o,axis=1),np.linalg.norm(SP-o,axis=1);keep=(dp>ds.min()-DEPTH_MARGIN)&(dp<ds.max()+DEPTH_MARGIN)
        # see-through / wall-mounted objects (office ladder, wall bars, pull-up bar) are a few cm from the wall, which the depth gate, the
        # pad and the hull all took in (GT: 30-55% wall). Mask pixels and region faces ON a surrounding background plane are dropped, unless
        # that plane IS the object (floor, ceiling: >80% of it).
        planes=background_planes(view,mask,box,W,H);FN=mesh.face_normals[tri]
        planes=[pl for pl in planes if on_planes(P[keep],FN[keep],[pl]).mean()<OWN_PLANE]
        keep&=~on_planes(P,FN,planes);V=P[keep]
        if len(V)<20:report['objects'][x['id']]=dict(error=f'only {len(V)} depth points in the mask');continue
        lo,hi=V.min(0)-HULL_PAD,V.max(0)+HULL_PAD;cand=np.where(np.all((mesh.triangles_center>=lo)&(mesh.triangles_center<=hi),1))[0]
        F=object_region(mesh,V,cand,K,R,o);F=F[~on_planes(mesh.triangles_center[F],mesh.face_normals[F],planes)] if planes else F
        regions[x['id']]=F;visible_pts[x['id']]=V
        report['objects'][x['id']]=dict(mask_pixels=int(mask.sum()),depth_points=int(len(V)),faces=int(len(F)),background_planes=len(planes))
    # a face claimed by several objects goes to the SMALLEST claiming region: nested parts (bunk ladder in the bunk bed's hull, a box on a
    # bookcase) keep their faces; nearest-visible-point ownership gave the whole ladder to the bed visible right behind its rungs
    owner={}
    for oid,F in regions.items():
        for f in F:owner.setdefault(int(f),[]).append(oid)
    size={k:len(F) for k,F in regions.items()};final={k:[] for k in regions}
    for f,ks in owner.items():final[min(ks,key=lambda k:size[k])].append(f)
    # budget by area, clearance-only objects (no plan contact on them) weighted CLEARANCE_WEIGHT (bathtub: the sloped ceiling took as
    # many points as the tub); an object left with ~no area is skipped (it sampled 96 copies of one spot)
    areas={k:float(mesh.area_faces[F].sum()) for k,F in final.items() if F and mesh.area_faces[F].sum()>1e-3};w={k:v*(1 if k in contacted else CLEARANCE_WEIGHT) for k,v in areas.items()}
    total=sum(w.values()) or 1;budget={k:max(MIN_CONTACT if k in contacted else MIN_CLEARANCE,int(round(OBJECT_BUDGET*v/total))) for k,v in w.items()}   # thin bars/rungs ARE the contacts
    def sample(F,n):
        """area-uniform, voxel-thinned ~n samples of faces F; visible = first camera hit; visible normals face the camera"""
        sub=mesh.submesh([np.array(F)],append=True);spacing=np.sqrt(sub.area/n)
        P,fi=trimesh.sample.sample_surface(sub,20*n,seed=0);_,first=np.unique(np.floor(P/spacing).astype(int),axis=0,return_index=True)
        first=np.random.default_rng(0).permutation(first)[:int(1.2*n)];P,N=P[first],sub.face_normals[fi[first]]
        uv,z=project(K,R,o,P);inview=(z>0)&np.all((uv>=0)&(uv<=1),1);vis=np.zeros(len(P),bool)
        if inview.any():
            h,ri,_=hit(mesh,K,R,o,uv[inview]);idx=np.where(inview)[0][ri];vis[idx]=np.linalg.norm(h-P[idx],axis=1)<VISIBLE_TOL
        N=np.where(vis[:,None]&(np.sum(N*(o-P),1)<0)[:,None],-N,N);return P,N,uv,vis,spacing
    rows=[]
    def add(oid,P,N,uv,vis):
        rows.extend(dict(object_id=oid,uv=[round(float(v),4) for v in u],world=p.tolist(),normal=q.tolist(),visible=bool(s)) for p,q,u,s in zip(P,N,uv,vis))
    for oid,F in final.items():
        if oid not in areas:report['objects'][oid]['error']='no faces left after ownership';continue
        P,N,uv,vis,spacing=sample(F,budget[oid])
        add(oid,P,N,uv,vis)
        report['objects'][oid].update(contacted=oid in contacted,area_m2=round(areas[oid],2),samples=int(len(P)),visible=int(vis.sum()),spacing_m=round(float(spacing),3))
    # 'nearby': the rest of the mesh within NEAR_M of the plan objects (unlisted furniture, walls, the floor around the action), so the
    # author still sees obstacles next to the action
    from scipy.spatial import cKDTree
    claimed=np.array(sorted(owner));OC=mesh.triangles_center[claimed];C=mesh.triangles_center
    box=np.where(np.all((C>=OC.min(0)-NEAR_M)&(C<=OC.max(0)+NEAR_M),1))[0];box=np.setdiff1d(box,claimed)
    near=box[cKDTree(OC[::max(1,len(OC)//200000)]).query(C[box],distance_upper_bound=NEAR_M)[0]<NEAR_M] if len(box) else box
    if len(near) and mesh.area_faces[near].sum()>1e-3:
        P,N,uv,vis,spacing=sample(near,NEAR_BUDGET);add('nearby',P,N,uv,vis)
        report['nearby']=dict(area_m2=round(float(mesh.area_faces[near].sum()),2),samples=int(len(P)),visible=int(vis.sum()),spacing_m=round(float(spacing),3),radius_m=NEAR_M)
    taken=set(owner)|set(near.tolist());bg=[s for s in view if s['source_face_index'] not in taken];bg=bg[::max(1,len(bg)//BG_BUDGET)]
    rows+=[dict(object_id='background',uv=s['uv'],world=s['world'],normal=s['normal'],visible=True) for s in bg]
    for i,r in enumerate(rows):r['sample_id']=i
    report.update(object_samples=sum(r['object_id'] not in ('nearby','background') for r in rows),background_samples=len(bg),total=len(rows),object_budget=OBJECT_BUDGET,background_budget=BG_BUDGET)
    dump(dest/'object_scene_samples.json',dict(sample_mode='object_v1',samples=rows,report=report,vlm=vlm,plans=[str(x) for x in a.plan],scene=str(scene)))
    overlay(cam['image'],vlm,rows,report,dest/'object_scene_samples.jpg');print('OBJECT_SAMPLES',json.dumps(report),flush=True)


def overlay(image,vlm,rows,report,path):
    from PIL import Image,ImageDraw
    img=Image.open(image).convert('RGB');sx,sy=img.size;d=ImageDraw.Draw(img)
    pal=[(230,25,75),(60,180,75),(255,225,25),(0,130,200),(245,130,48),(145,30,180),(70,240,240),(240,50,230)];col={k:pal[i%8] for i,k in enumerate(report['objects'])};col['background']=(160,160,160);col['nearby']=(255,255,255)
    for x in vlm['objects']:
        x0,y0,x1,y1=x['bbox'];d.rectangle([x0*sx,y0*sy,x1*sx,y1*sy],outline=col[x['id']],width=2)
    for r in rows:
        if not(0<=r['uv'][0]<=1 and 0<=r['uv'][1]<=1):continue
        x,y=r['uv'][0]*sx,r['uv'][1]*sy;c=col[r['object_id']];box=[x-4,y-4,x+4,y+4]
        d.ellipse(box,fill=c,outline=(0,0,0)) if r['visible'] else d.ellipse(box,outline=c,width=2)
    lines=[f"{k}: {v.get('samples',0)} ({v.get('visible',0)} visible)" if 'samples' in v else f"{k}: {v.get('error','no faces')}" for k,v in report['objects'].items()]
    for i,(k,t) in enumerate(zip(list(report['objects'])+['background'],lines+[f"background: {report['background_samples']}   hollow = occluded"])):
        d.rectangle([8,8+i*22,26,26+i*22],fill=col.get(k,(160,160,160)));d.text((32,10+i*22),t,fill=(255,255,255),stroke_width=2,stroke_fill=(0,0,0))
    img.save(path,quality=88)


if __name__=='__main__':
    assert hsi_paths.on_compute(),'compute node only'
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--plan',type=Path,nargs='+',required=True);p.add_argument('--destination',type=Path,required=True)
    main(p.parse_args())
