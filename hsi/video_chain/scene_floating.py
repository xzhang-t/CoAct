"""Drop floating scan fragments from the collision scene.
A fragment is FLOATING when it is a small connected component (< MAX_FACES faces) whose nearest vertex is more than GAP_M from every large
component (>= MAX_FACES faces). Treadmill: 8 such pieces (1571 faces), among them a 27x20 cm slab at z 1.03 m, 74 cm from any surface, that
the body ran into at vf9-18. Real small objects (bottles on a shelf, things on the floor) touch or nearly touch a support and stay.
Only the COLLISION scene changes (A/B/C SDF, refine, GEO score -- through the scene path replan_chain inputs writes into every keyframe
input); the scan file, the contact grounding and the viewer keep the original. Cached next to the scan: <stem>_nofloat<cm>.ply + .json report.
    python -m hsi.video_chain.scene_floating <scan.ply> [gap_m] SCENE_DROP_FLOATING=0 disables (replan_chain)"""
import json, os, sys
from pathlib import Path
import numpy as np

MAX_FACES, GAP_M = 2000, .20


def clean_scene(path, gap_m=GAP_M, max_faces=MAX_FACES):
    """-> path of the cleaned mesh (cached); the original path when nothing floats."""
    import trimesh
    from scipy.spatial import cKDTree
    src = Path(path); out = src.with_name(f'{src.stem}_nofloat{int(round(gap_m * 100))}.ply'); rep = out.with_suffix('.json')
    if out.exists() and rep.exists() and out.stat().st_mtime >= src.stat().st_mtime: return out
    if rep.exists() and json.loads(rep.read_text()).get('removed_components') == 0 and rep.stat().st_mtime >= src.stat().st_mtime: return src
    M = trimesh.load(src, force='mesh', process=False)
    cc = list(trimesh.graph.connected_components(M.face_adjacency, min_len=1)); lab = np.full(len(M.faces), -1)
    for i, c in enumerate(cc): lab[c] = i
    iso = np.nonzero(lab < 0)[0]; lab[iso] = len(cc) + np.arange(len(iso)); cc += [np.array([i]) for i in iso]
    sizes = np.bincount(lab); big = np.nonzero(sizes >= max_faces)[0]
    tree = cKDTree(M.vertices[np.unique(M.faces[np.concatenate([cc[i] for i in big])].ravel())])
    drop, info = [], []
    for i in np.nonzero(sizes < max_faces)[0]:
        P = M.vertices[np.unique(M.faces[cc[i]].ravel())]; d = float(tree.query(P)[0].min())
        if d > gap_m:
            drop.append(i); info.append(dict(component=int(i), faces=int(sizes[i]), gap_m=round(d, 3), bounds=np.round([P.min(0), P.max(0)], 3).tolist()))
    report = dict(source=str(src), gap_m=gap_m, max_faces=max_faces, components=len(cc), removed_components=len(drop),
                  removed_faces=int(sum(sizes[i] for i in drop)), removed=sorted(info, key=lambda x: -x['faces']))
    if drop:
        keep = ~np.isin(lab, drop); C = M.submesh([np.nonzero(keep)[0]], append=True)
        tmp = out.with_name(out.name + f'.tmp{os.getpid()}.ply'); C.export(tmp); os.replace(tmp, out)
    tmp = rep.with_name(rep.name + f'.tmp{os.getpid()}'); tmp.write_text(json.dumps(report, indent=1)); os.replace(tmp, rep)
    print('SCENE_FLOATING', src.name, f'removed {len(drop)} floating fragments ({report["removed_faces"]} faces, gap > {gap_m * 100:.0f} cm)', flush=True)
    return out if drop else src


if __name__ == '__main__':
    print(clean_scene(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else GAP_M))
