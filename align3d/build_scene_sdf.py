"""Build an explicit voxel collision volume and a scene SDF from a scanned mesh.

No body normals, targets or fitted positions alter occupancy. The optional pose
only defines the performance crop. Close only one-voxel surface defects, then
fill fully enclosed cavities. Large holes remain unknown/empty; no room hull.
"""
import hsi_paths
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,trimesh

from scene_sdf import occupied_to_sdf


def main():
    p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--pose',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--pitch',type=float,default=.01);p.add_argument('--padding',type=float,default=.55);p.add_argument('--closing-voxels',type=int,default=1)
    # --solid-floor = the floor is a solid half-space for the OPTIMISATION SDFs (draft + video A/B/C pass it); the motion-fit
    # scoring SDFs do not (scores unchanged). Flip chart d10: Stage A sank the body 8 cm through the one-voxel floor sheet (SDF free below
    # it) and the fit lost GEO 69 -> 79 with the solid floor.
    p.add_argument('--solid-floor',action='store_true');p.add_argument('--floor-band',type=float,default=.03,help='floor surface cells within this height of the floor level');p.add_argument('--floor-close',type=float,default=.15,help='2D closing radius of the floor footprint (holes under furniture)')
    a=p.parse_args();hsi_paths.require_compute()
    if not .003<=a.pitch<=.03 or a.padding<.1 or not 0<=a.closing_voxels<=2:raise ValueError('Invalid voxel settings')
    out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'scene_sdf.npz').exists():raise ValueError('Preserve existing SDF; choose a fresh output directory')
    start=time.monotonic();pose=np.load(a.pose,allow_pickle=True);body=pose['verts_world'][0]
    def grid(pitch):
        lo=np.floor((body.min(0)-a.padding)/pitch)*pitch;hi=np.ceil((body.max(0)+a.padding)/pitch)*pitch
        return lo,hi,np.rint((hi-lo)/pitch).astype(int)+1
    lo,hi,shape=grid(a.pitch);requested_pitch=a.pitch
    # a region over the 100 M cap coarsens the pitch just enough (0.5 mm steps, <= 3 cm) instead of failing the chain
    while np.prod(shape)>100_000_000 and a.pitch<.03:
        a.pitch=round(a.pitch+.0005,4);lo,hi,shape=grid(a.pitch)
    if np.prod(shape)>100_000_000:raise ValueError('Grid exceeds 100 million cells even at 3 cm; choose a smaller ROI')
    if a.pitch!=requested_pitch:print(f'PITCH_COARSENED {requested_pitch} -> {a.pitch} m (grid {shape.tolist()} = {int(np.prod(shape))/1e6:.1f} M cells)',flush=True)
    mesh=trimesh.load(a.scene,process=False)
    if isinstance(mesh,trimesh.Scene):mesh=mesh.to_geometry()
    # face crop on the GPU; the voxelizer reads the kept triangles directly (submesh only re-indexed them)
    import torch,gpu_voxel
    _V=torch.as_tensor(np.asarray(mesh.vertices,np.float64),device=gpu_voxel._dev());_F=torch.as_tensor(np.asarray(mesh.faces,np.int64),device=_V.device);_T=_V[_F]
    _lo,_hi=torch.as_tensor(lo-2*a.pitch,device=_V.device),torch.as_tensor(hi+2*a.pitch,device=_V.device)
    keep=((_T.max(1).values>=_lo)&(_T.min(1).values<=_hi)).all(1).cpu().numpy();del _V,_F,_T
    kept_faces=np.asarray(mesh.faces)[keep]
    print('Selected faces',len(kept_faces),'grid',shape.tolist(),flush=True)
    # Subdivision rasterization retains triangle interiors, not just scan vertices. GPU subdivide voxelization
    # (gpu_voxel.voxelize_subdivide_hits == trimesh voxelized('subdivide') cell set, verified identical)
    import gpu_voxel
    points=gpu_voxel.voxelize_subdivide_hits(mesh.vertices,kept_faces,a.pitch)*a.pitch
    indices=np.rint((points-lo)/a.pitch).astype(int);indices=indices[((indices>=0)&(indices<shape)).all(1)]
    surface=np.zeros(shape,bool);surface[tuple(indices.T)]=True
    # GPU closing / hole fill (identical to scipy binary_closing / binary_fill_holes)
    closed=(gpu_voxel.closing(surface,a.closing_voxels) if a.closing_voxels else surface.copy())
    # Never erase observed cells at the crop boundary or thin structures.
    closed|=surface;occupied=gpu_voxel.fill_holes(closed);proxy_info=[]
    # Explicit scene-bundle boxes are solids, including when cut by the ROI.
    # Filling only a clipped surface shell would leak through the ROI boundary.
    if 'scene_bundle_path' in pose:
        bundle_path=Path(str(pose['scene_bundle_path'].item()));bundle=json.loads(bundle_path.read_text())
        if Path(bundle['collision_mesh_path']).resolve()!=a.scene.resolve():raise ValueError('Scene bundle mismatch')
        for component in bundle['components']:
            if component['kind']!='inferred_proxy':continue
            asset=component['asset']
            if asset['primitive']!='box':raise ValueError('Explicit solid rasterizer currently supports box proxies only')
            T=np.array(asset['matrix_world']);half=np.array(asset['size_m'])/2;added=0
            for x0 in range(0,shape[0],8):
                x1=min(x0+8,shape[0]);coords=np.stack(np.meshgrid(np.arange(x0,x1),np.arange(shape[1]),np.arange(shape[2]),indexing='ij'),-1)
                local=(coords*a.pitch+lo-T[:3,3])@T[:3,:3];inside=(np.abs(local)<=half+1e-7).all(-1)
                added+=int((inside & ~occupied[x0:x1]).sum());occupied[x0:x1]|=inside
            proxy_info.append(dict(id=component['id'],added_solid_voxels=added,matrix_world=T.tolist(),size_m=asset['size_m']))
    floor_info=None
    if a.solid_floor:
        # floor level = mode of the lowest surface cell per column; floor columns = a surface cell within --floor-band of it; footprint closed
        # in 2D (+ enclosed holes, e.g. under furniture); every cell up to the column's floor top becomes solid
        from scipy.ndimage import binary_closing as _bc2, binary_fill_holes as _fh2
        anyz=surface.any(2);low=np.where(anyz,surface.argmax(2),-1);vals=low[low>=0]
        if len(vals):
            zf=int(np.bincount(vals).argmax());k=max(1,int(round(a.floor_band/a.pitch)))
            band=surface[:,:,max(0,zf-k):zf+k+1];fcol=band.any(2)
            top=np.where(fcol,max(0,zf-k)+band.shape[2]-1-band[:,:,::-1].argmax(2),zf)
            r=max(1,int(round(a.floor_close/a.pitch)));yy,xx=np.mgrid[-r:r+1,-r:r+1];disk=(xx**2+yy**2)<=r*r
            foot=_fh2(_bc2(fcol,structure=disk)|fcol)
            zz=np.arange(shape[2])[None,None,:];solid=foot[:,:,None]&(zz<=np.where(fcol,top,zf)[:,:,None])
            floor_added=int((solid&~occupied).sum());occupied|=solid
            floor_info=dict(floor_level_m=float(lo[2]+zf*a.pitch),band_m=a.floor_band,close_m=a.floor_close,floor_columns=int(fcol.sum()),footprint_columns=int(foot.sum()),added_solid_voxels=floor_added)
        print('SOLID_FLOOR',json.dumps(floor_info),flush=True)
    print('Surface / closed / solid cells',int(surface.sum()),int(closed.sum()),int(occupied.sum()),flush=True)
    sdf=occupied_to_sdf(occupied,a.pitch)
    _wt=gpu_voxel.watertight_winding(mesh.faces)   # GPU edge counting (trimesh.graph.is_watertight semantics)
    meta=dict(version='voxel_scene_sdf_v1',sign_convention='negative_occupied_positive_free',units='metres',axis_order='XYZ',
        source_scene=str(a.scene.resolve()),source_scene_sha256=hashlib.sha256(a.scene.read_bytes()).hexdigest(),
        crop_pose=str(a.pose.resolve()),crop_pose_sha256=hashlib.sha256(a.pose.read_bytes()).hexdigest(),crop_role='Bounds only; no body-conditioned occupancy or target fitting',
        source_watertight=_wt[0],source_winding_consistent=_wt[1],
        surface_voxels=int(surface.sum()),closed_surface_voxels=int(closed.sum()),occupied_voxels=int(occupied.sum()),
        closing_radius_voxels=a.closing_voxels,pitch_m=a.pitch,padding_m=a.padding,origin=lo.tolist(),shape=shape.tolist(),explicit_solid_proxies=proxy_info,solid_floor=floor_info,
        method='Triangle surface voxelization; union with 6-connected morphological closing; fill enclosed cavities; Euclidean occupied/free distance transforms with half-cell boundary correction.',
        assumptions=['Open scan surfaces are represented as finite-thickness occupied voxels; observed cells are never deleted.',
          'Closing repairs only local one-voxel defects by default; enclosed empty cells are inferred solid. Large unclosed holes remain unknown/free in this collision model.',
          'This is a genuine signed distance of the explicitly reconstructed voxel collision volume, approximated on its grid. It is not exact ground-truth signed distance of the incomplete scan.',
          'Do not interpret a small volume-SDF residual as proof of no physical collision; retain the independent scene-in-body audit and inspect the voxel geometry.'],
        approximation_scale_m=float(np.sqrt(3)*a.pitch),elapsed_seconds=time.monotonic()-start)
    np.savez_compressed(out/'scene_sdf.npz',sdf=sdf,origin=lo.astype(np.float32),pitch=np.float32(a.pitch),metadata=np.array(json.dumps(meta)))
    np.savez_compressed(out/'occupancy.npz',surface=surface,occupied=occupied,origin=lo,pitch=a.pitch)
    verts,faces=gpu_voxel.marching_cubes(np.pad(occupied.astype(np.float32),1),.5,(a.pitch,)*3)   # diagnostic mesh only
    verts+=lo-a.pitch;collision=trimesh.Trimesh(verts,faces,process=True);collision.visual.vertex_colors=[80,190,220,255];collision.export(out/'collision_volume.ply')
    meta['collision_volume_watertight']=bool(collision.is_watertight);meta['elapsed_seconds']=time.monotonic()-start
    (out/'build_report.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta),flush=True)
if __name__=='__main__':main()
