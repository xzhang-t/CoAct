"""Resolve evidence-labelled surfaces into a frame-specific optimization scene.

The original scan, contacts and asset dimensions are never edited. Dynamic assets
require explicit world matrices for the requested frame; preview animation is
never used as an optimization-time fallback. Dense face vertices let the existing
scene-point collision objective see the interior of large proxy faces.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
try:
    from .contact_surface_assets import validate, matrix_at
except ImportError:
    from contact_surface_assets import validate, matrix_at


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base_scan_source(path):
    """Use the scan-only companion when a Blender export includes asset objects."""
    path=Path(path).resolve();sidecar=path.with_suffix('.scene_assets.json')
    if sidecar.exists():
        doc=read(sidecar)
        if doc.get('version')!='scene_export_asset_split_v1':
            raise ValueError('Unknown Blender scene asset split schema')
        raw=Path(doc['base_scan_path']).resolve()
        if not raw.is_file():raise FileNotFoundError(raw)
        return raw
    return path


def resolve_parts(manifest, frame, frame_domain, transforms=None):
    """Return immutable part descriptions with explicitly resolved world poses."""
    validate(manifest)
    resolved=[]
    if transforms is not None:
        if transforms.get('version')!='scene_asset_frame_transforms_v1':
            raise ValueError('Expected scene_asset_frame_transforms_v1')
        if transforms.get('frame_domain')!=frame_domain:
            raise ValueError('Asset transform frame domain does not match pose adapter')
        if transforms.get('coordinate_system')!='world_z_up' or transforms.get('units')!='metres':
            raise ValueError('Asset transforms must use the scene world coordinates in metres')
    for part in manifest['parts']:
        if part.get('motion'):
            entry=(transforms or {}).get('frames',{}).get(str(frame),{}).get(part['id'])
            if not entry or not entry.get('evidence'):
                raise ValueError(f"Moving asset {part['id']} has no explicit {frame_domain} frame {frame} matrix/evidence; preview timing is not allowed")
            T=np.asarray(entry['matrix_world'],float); source='explicit_frame_matrix'
            evidence=entry['evidence']
        else:
            T=matrix_at(part); source='static_asset'; evidence=part['evidence']
        if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]):
            raise ValueError('Invalid asset rigid transform')
        if not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-5):
            raise ValueError('Asset transforms must be rigid, without scale/reflection')
        resolved.append(dict(part, matrix_world=T.tolist(), transform_source=source,
                             transform_evidence=evidence, frame=int(frame), frame_domain=frame_domain))
    return resolved


def dense_box(part, spacing=.02):
    """Six independently tessellated outward faces; edges retain face normals."""
    import trimesh
    if not .005<=spacing<=.05:raise ValueError('Proxy sampling spacing must be 0.005..0.05 m')
    size=np.asarray(part['size_m'],float);T=np.asarray(part['matrix_world'],float)
    vertices=[];faces=[]
    for axis in range(3):
        u=(axis+1)%3;v=(axis+2)%3
        nu=int(np.ceil(size[u]/spacing));nv=int(np.ceil(size[v]/spacing))
        for side in [-1,1]:
            offset=len(vertices)
            for i in range(nu+1):
                for j in range(nv+1):
                    p=np.zeros(3);p[axis]=side*size[axis]/2
                    p[u]=-size[u]/2+i*size[u]/nu;p[v]=-size[v]/2+j*size[v]/nv
                    vertices.append(p)
            for i in range(nu):
                for j in range(nv):
                    a=offset+i*(nv+1)+j;b=a+nv+1;c=b+1;d=a+1
                    for f in [[a,b,c],[a,c,d]]:faces.append(f if side==1 else f[::-1])
    vertices=np.asarray(vertices)@T[:3,:3].T+T[:3,3]
    mesh=trimesh.Trimesh(vertices,np.asarray(faces),process=False)
    mesh.visual.vertex_colors=np.tile([230,170,75,255],(len(vertices),1))
    return mesh


def build_bundle(base_scan, asset_manifest, output, frame, frame_domain,
                 transforms_path=None, spacing=.02):
    import trimesh
    source_scene=Path(base_scan).resolve();base_scan=base_scan_source(source_scene)
    asset_manifest=Path(asset_manifest).resolve()
    manifest=read(asset_manifest)
    transforms=read(transforms_path) if transforms_path else None
    # Validate all moving-frame evidence before writing any scene output.
    parts=resolve_parts(manifest,frame,frame_domain,transforms)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    scan=trimesh.load(base_scan,process=False)
    if isinstance(scan,trimesh.Scene):scan=trimesh.util.concatenate(tuple(scan.geometry.values()))
    components=[dict(id='original_scan',kind='measured_scan',path=str(base_scan),
                     vertex_start=0,vertex_count=len(scan.vertices),face_count=len(scan.faces))]
    meshes=[scan];offset=len(scan.vertices)
    for part in parts:
        mesh=dense_box(part,spacing);path=output/(part['id']+'.ply');mesh.export(path)
        components.append(dict(id=part['id'],kind='inferred_proxy',path=str(path),vertex_start=offset,
                               vertex_count=len(mesh.vertices),face_count=len(mesh.faces),asset=part))
        offset+=len(mesh.vertices);meshes.append(mesh)
    combined=trimesh.util.concatenate(meshes);collision=output/'collision_scene.ply';combined.export(collision)
    bundle=dict(version='optimization_scene_bundle_v1',frame=int(frame),frame_domain=frame_domain,
                units='metres',coordinate_system='world_z_up',base_scan_path=str(base_scan),
                source_scene_path=str(source_scene),
                asset_manifest_path=str(asset_manifest),asset_manifest_sha256=sha(asset_manifest),
                base_scan_sha256=sha(base_scan),collision_mesh_path=str(collision),
                collision_mesh_sha256=sha(collision),components=components,proxy_spacing_m=spacing,
                transforms_path=str(Path(transforms_path).resolve()) if transforms_path else None,
                transforms_sha256=sha(transforms_path) if transforms_path else None,
                original_scan_modified=False,contact_targets_modified=False,
                uncertainty_policy='Inferred geometry remains labelled; uncertainty is metadata, not a calibrated tolerance',
                sampling='Dense independent face grids consumed by the unchanged scene-point penetration objective')
    write(output/'bundle.json',bundle)
    return output/'bundle.json'


def attach_to_input(source, work, cfg, frame, frame_domain):
    """Prepare the adapter's private input; never touch the original pose file."""
    doc=dict(np.load(source,allow_pickle=True))
    requested=cfg.get('scene_assets')
    inherited=str(doc['scene_bundle_path'].item()) if 'scene_bundle_path' in doc else None
    if not requested:
        # Already-resolved continuation uses the same collision mesh and bundle.
        if inherited:
            b=read(inherited)
            if Path(str(doc['scene_mesh_path'].item())).resolve()!=Path(b['collision_mesh_path']).resolve():
                raise ValueError('Saved pose scene and asset bundle disagree')
            moving=any(c.get('asset',{}).get('motion') for c in b['components'])
            if moving and (b['frame']!=frame or b['frame_domain']!=frame_domain):
                raise ValueError('Moving scene bundle belongs to another frame/domain; provide explicit new transforms')
        return inherited
    base=read(inherited)['base_scan_path'] if inherited else str(doc['scene_mesh_path'].item())
    bundle=build_bundle(base,requested,Path(work)/'scene_assets',frame,frame_domain,
                        cfg.get('scene_asset_transforms'),cfg.get('scene_asset_spacing',.02))
    b=read(bundle);doc.update(scene_mesh_path=np.asarray(b['collision_mesh_path']),
                             scene_bundle_path=np.asarray(str(bundle)),scene_base_mesh_path=np.asarray(b['base_scan_path']))
    np.savez_compressed(source,**doc)
    return str(bundle)




