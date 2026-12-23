"""Completed-slab manifest without seat/saddle slabs for the video chain.
Seats are never completed, so the video chain drops them too.
    python3 no_seat_assets.py <contact_surface_assets.json> <out.json> -> prints the path to use ('' if no manifest)"""
import json, re, sys
SEAT = re.compile(r'saddle|seat', re.I)


def drop_seats(m):
    drop = [p['id'] for p in m['parts'] if SEAT.search(p['id'])]
    return dict(m, parts=[p for p in m['parts'] if p['id'] not in drop], dropped_seat_parts=drop)


if __name__ == '__main__':
    src, out = sys.argv[1:3]
    if not src: print(''); sys.exit()
    import os; os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)   # the chain dir may not be visible yet over NFS
    json.dump(drop_seats(json.load(open(src))), open(out, 'w'), indent=1); print(out)
