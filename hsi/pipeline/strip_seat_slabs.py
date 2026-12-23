"""Copy a draft .blend without completed seat/saddle slabs (blender env, bpy).
Seats are never completed and A/B/C drops them, so renders must too.
    python strip_seat_slabs.py <in.blend> <out.blend>"""
import re,sys,bpy
src,dst=sys.argv[1:3]
bpy.ops.wm.open_mainfile(filepath=src)
drop=[o for o in bpy.data.objects if o.name.startswith('Inferred contact | ') and re.search(r'saddle|seat',o.name,re.I)]
print('DROPPED_SEAT_SLABS',[o.name for o in drop])
for o in drop:bpy.data.objects.remove(o,do_unlink=True)
bpy.ops.wm.save_as_mainfile(filepath=dst,relative_remap=True,copy=True)
