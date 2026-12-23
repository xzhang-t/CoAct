"""Visual check of predicted completion slabs.

The full-mesh coverage rule cannot tell a misplaced slab from a genuinely missing surface, so
every kept static slab is shown to the model on (1) the original photo with the slab projected
by the calibrated camera and (2) a top-down plot of the unsimplified full mesh around it.
The model answers per slab whether it lies on the surface it claims to complete.
"""
import json
from pathlib import Path
import numpy as np
from hsi.contact_surface_assets import box_mesh, matrix_at, write

COLORS = [(255, 40, 40), (40, 160, 255), (255, 200, 0), (200, 60, 255), (0, 220, 120), (255, 120, 0)]

PROMPT = '''Check completion slabs before a human-motion draft uses them as contact surfaces.
Each slab was proposed from sparse ray hits to complete one functional contact surface that looked
missing or fragmented in the scan. Image 1 is the ORIGINAL PHOTO with every slab drawn by the
calibrated camera (filled colour, outlined, labelled with its id; drawing ignores occlusion).
Image 2 has one top-down panel per slab: unsimplified full-mesh vertices within 1 m (colour = height z),
the slab footprint as a coloured rectangle with its contact-face height in the title.
For each slab decide whether it lies ON the real surface it claims to complete (right place, right
direction/extent, right height). A slab that runs across empty space, through the inside of an object,
along the wrong direction, or extends far beyond the real surface is NOT on the surface. A slab over
surface that is unscanned but clearly continues the observed geometry IS acceptable.
Return English JSON only: {"parts":{"<id>":{"on_surface":true|false,"problem":"what is wrong, or empty",
"correction":"how centre/axes/size must change to sit on the real surface, or empty"}}}.
SLABS:\n'''


def project(points, camera):
    K = camera['intrinsics']; M = np.asarray(camera['blender_camera_matrix_world'], float)
    pc = (points - M[:3, 3]) @ M[:3, :3]                     # camera frame: x right, y up, looks along -z
    z = -pc[:, 2]; uv = np.stack([K['cx'] + K['fl_x'] * pc[:, 0] / np.maximum(z, 1e-6),
                                  K['cy'] - K['fl_y'] * pc[:, 1] / np.maximum(z, 1e-6)], 1)
    return uv, z


def overlay(parts, camera, path):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.open(camera['image']).convert('RGB'); K = camera['intrinsics']
    if img.size != (K['w'], K['h']): img = img.resize((K['w'], K['h']))
    layer = Image.new('RGBA', img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 26)
    for i, p in enumerate(parts):
        col = COLORS[i % len(COLORS)]; v, f = box_mesh(p); T = matrix_at(p, 1, None)
        uv, z = project(v @ T[:3, :3].T + T[:3, 3], camera)
        for tri in f:
            if (z[tri] > .05).all(): d.polygon([tuple(uv[k]) for k in tri], fill=col + (90,))
        for a in range(8):
            for b in range(a + 1, 8):
                if bin(a ^ b).count('1') == 1 and z[a] > .05 and z[b] > .05: d.line([tuple(uv[a]), tuple(uv[b])], fill=col + (255,), width=3)
        if (z > .05).any():
            c = uv[z > .05].mean(0); d.text((c[0] + 8, c[1] - 34), p['id'], fill=col + (255,), font=font, stroke_width=3, stroke_fill=(0, 0, 0, 255))
    Image.alpha_composite(img.convert('RGBA'), layer).convert('RGB').save(path, quality=92)


def topdown(parts, mesh_path, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    import trimesh
    mesh = trimesh.load(mesh_path, process=False)
    if isinstance(mesh, trimesh.Scene): mesh = mesh.to_geometry()
    V = np.asarray(mesh.vertices)
    fig, axes = plt.subplots(1, len(parts), figsize=(7 * len(parts), 7), squeeze=False)
    for i, (p, ax) in enumerate(zip(parts, axes[0])):
        col = np.array(COLORS[i % len(COLORS)]) / 255; c = np.asarray(p['center_world'])
        near = V[np.all(np.abs(V[:, :2] - c[:2]) < 1.0, 1) & (np.abs(V[:, 2] - c[2]) < 1.0)]
        if len(near) > 60000: near = near[np.random.default_rng(0).choice(len(near), 60000, replace=False)]
        sc = ax.scatter(near[:, 0], near[:, 1], c=near[:, 2], s=1, cmap='viridis'); fig.colorbar(sc, ax=ax, fraction=.046, label='z (m)')
        v, _ = box_mesh(p); T = matrix_at(p, 1, None); w = v @ T[:3, :3].T + T[:3, 3]
        ax_i = p['contact_face']['axis']; top = w[np.isclose(v[:, ax_i], v[:, ax_i].max() if p['contact_face']['side'] > 0 else v[:, ax_i].min())]
        hull = top[np.argsort(np.arctan2(top[:, 1] - top[:, 1].mean(), top[:, 0] - top[:, 0].mean()))]
        ax.fill(hull[:, 0], hull[:, 1], color=col, alpha=.45); ax.plot(*np.r_[hull, hull[:1]][:, :2].T, color=col, lw=2)
        ax.set_title(f"{p['id']}  contact face z={top[:, 2].mean():.3f}", color=col); ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def visual_check(folder, parts, camera, mesh_path, stage):
    """Returns {id: verdict} for the static parts; moving parts are not checked."""
    from hsi.select_video_contact_keyframes import invoke
    static = [p for p in parts if not p.get('motion')]
    if not static: return {}
    dest = Path(folder); dest.mkdir(parents=True, exist_ok=True)
    overlay(static, camera, dest / f'{stage}_overlay.jpg'); topdown(static, mesh_path, dest / f'{stage}_topdown.png')
    slabs = [dict({k: p[k] for k in ['id', 'center_world', 'size_m', 'contact_face', 'evidence', 'assumptions']},
                  axes_world={k: np.asarray(p['basis_columns_world'])[:, i].tolist() for i, k in enumerate('xyz')}) for p in static]
    d = invoke(dest, stage, PROMPT + json.dumps(slabs), [dest / f'{stage}_overlay.jpg', dest / f'{stage}_topdown.png'])
    verdicts = {p['id']: d['parts'].get(p['id'], dict(on_surface=False, problem='no verdict returned')) for p in static}
    write(dest / f'{stage}_verdicts.json', verdicts); return verdicts
