"""Compile bounded positional uncertainty, without moving original targets.

Standard-library only. A normal defines a local plane, not observed surface
extent. Automatically generated disks are explicitly inferred hypotheses.
Existing regions are preserved and unsupported geometry is never downgraded.
"""
import copy
import math

AMBIGUOUS = frozenset({'ambiguous', 'uncertain', 'unresolved', 'inferred',
    'old_target_fallback_unverified', 'unverified', 'low', 'low_confidence'})


def ambiguity_reasons(contact):
    confidence = contact.get('confidence', {})
    provenance = contact.get('provenance', {})
    source = provenance.get('source_point', {})
    fields = {'confidence.position': confidence.get('position'),
              'confidence.contact_existence': confidence.get('contact_existence'),
              'provenance.status': provenance.get('status'),
              'source.position_status': source.get('position_status'),
              'source.source': source.get('source')}
    # Uncertain normal/direction or generic free-text caveats do not imply an
    # uncertain POSITION. In particular, preserve visible hand/foot anchors.
    return [f'{key}={value}' for key, value in fields.items()
            if isinstance(value, str) and value in AMBIGUOUS]


def compile_regions(document, radius_m=.10):
    if not math.isfinite(radius_m) or not 0 <= radius_m <= .25:
        raise ValueError('Ambiguous contact radius must be between 0 and 0.25 m')
    result = copy.deepcopy(document)
    report = []
    for contact in result['contacts']:
        row = dict(id=contact['id'], reasons=ambiguity_reasons(contact))
        region = contact.get('allowed_surface_region')
        if region is not None:
            row.update(status='existing_region_preserved')
        elif not row['reasons'] or radius_m == 0:
            row.update(status='point_preserved')
        else:
            n = contact.get('surface_normal', {}).get('world')
            radius = contact.get('optimization', {}).get('contact_tangent_radius_m', radius_m)
            if not isinstance(radius, (int, float)) or not math.isfinite(radius) or not 0 <= radius <= .25:
                raise ValueError('Invalid contact_tangent_radius_m: '+contact['id'])
            boundary = contact.get('contact_region', {}) or {}
            if boundary.get('constraint_eligible') and boundary.get('polygon_world'):
                # A disk must not silently replace a known, possibly narrow,
                # disconnected or curved surface. Such geometry needs an explicit
                # supported region; leave the original point active meanwhile.
                row.update(status='point_preserved_known_boundary_needs_explicit_region')
            elif radius == 0:
                row.update(status='point_preserved_explicit_zero_radius')
            elif not isinstance(n, (list, tuple)) or len(n) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in n) or sum(x*x for x in n) < 1e-12:
                row.update(status='point_preserved_missing_normal')
            else:
                length = math.sqrt(sum(x*x for x in n))
                region = dict(kind='tangent_disk_v1', center_world=copy.deepcopy(contact['target_position_world']),
                    normal_world=[x/length for x in n], radius_m=radius,
                    geometry_status='inferred_local_tangent_plane',
                    source_normal_status=contact['surface_normal'].get('status'),
                    surface_extent_verified=False, original_target_preserved=True,
                    reasons=row['reasons'], normal_position_tolerance_m=0.,
                    limitation='A bounded positional hypothesis on the supplied plane, not a measured mesh patch. Normal and surface identity uncertainty remain.')
                contact['allowed_surface_region'] = region
                row.update(status='tangent_disk_added', region=copy.deepcopy(region))
        report.append(row)
    result['contact_region_policy_report'] = dict(version='ambiguous_tangent_disk_v1_20261019',
        radius_m=radius_m, contacts=report,
        unchanged='Original positions, surface normals, orientation goals, body patches and provenance')
    return result
