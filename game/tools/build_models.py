"""Build instrument models in Blender from traced outlines and write .glb files for the game.

  python build_models.py [out_dir]          (Blender as a module: pip install bpy)

outlines.json gives the shape seen from above. SPEC gives what the side photos show: thickness and bend along the
length. LENGTH_MM is an estimate (finger rings taken as 23 mm across) until someone measures the instruments.
Blender axes: x across, y along (tip at +y, handle at -y), z up. The exporter turns that into the game's axes.
"""
import json, math, os, sys
import bpy  # must come first: it provides bmesh and mathutils
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '../public/models')
LENGTH_MM = {'artery': 200, 'kocher': 200, 'scissors': 180, 'langenbeck': 210, 'elevator': 230}
FILE = {'artery': 'artery_forceps', 'kocher': 'kocher_clamp', 'scissors': 'mayo_scissors',
        'langenbeck': 'langenbeck', 'elevator': 'periosteal_elevator'}
# Position along the length (0 tip, 1 tail) -> value, as a fraction of the length.
SPEC = {
    'artery': dict(edge=.0032, thick=[(0, .011), (.23, .024), (.32, .025), (.42, .0185), (.8, .016), (1, .016)], teeth=3),
    'kocher': dict(edge=.0032, thick=[(0, .012), (.23, .024), (.32, .025), (.42, .0185), (.8, .016), (1, .016)], teeth=4,
                   bend=[(0, .072), (.06, .046), (.12, .024), (.18, .008), (.25, 0), (1, 0)]),
    'scissors': dict(edge=.0042, thick=[(0, .010), (.25, .022), (.34, .026), (.5, .022), (.82, .019), (1, .017)],
                     bend=[(0, .055), (.06, .034), (.12, .018), (.19, .005), (.26, 0), (1, 0)], screw=(-.0045, .3245, .0122)),
    'langenbeck': dict(edge=.004, thick=[(0, .010), (.08, .014), (.45, .017), (1, .018)]),
    'elevator': dict(edge=.011, thick=[(0, .003), (.03, .009), (.1, .015), (.17, .021), (.25, .027), (1, .028)],
                     bend=[(0, .028), (.06, .021), (.13, .011), (.2, .004), (.28, 0), (1, 0)]),
}

def at(table, s):
    """Value at s, averaged over a short stretch so that there is no crease at each table entry."""
    def linear(u):
        for (a, va), (b, vb) in zip(table, table[1:]):
            if u <= b: return va + (vb - va) * (u - a) / (b - a)
        return table[-1][1] + (table[-1][1] - table[-2][1]) * (u - table[-1][0]) / (table[-1][0] - table[-2][0])
    return sum(linear(s + d) for d in (-.03, -.015, 0, .015, .03)) / 5

def material(name, color, metal, rough):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = (*color, 1); b.inputs['Metallic'].default_value = metal; b.inputs['Roughness'].default_value = rough
    return m

def add(name, bm, mat, smooth=40, uv=None):
    me = bpy.data.meshes.new(name)
    layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for l in f.loops:
            l[layer].uv = uv(l.vert.co) if uv else (l.vert.co.x * 12, l.vert.co.y * 12)
    bm.to_mesh(me); bm.free()
    me.materials.append(mat); me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(smooth))
    o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o)
    wn = o.modifiers.new('normals', 'WEIGHTED_NORMAL'); wn.keep_sharp = True  # flat faces stay flat in the reflections
    return o

def slab(rings, edge):
    """Outline to a solid 1 unit thick with rounded edges, cut across the length so that it can bend."""
    cu = bpy.data.curves.new('c', 'CURVE'); cu.dimensions = '2D'; cu.fill_mode = 'BOTH'
    cu.extrude = .5 - edge; cu.bevel_depth = edge; cu.bevel_resolution = 2; cu.offset = -edge
    for r in rings:
        sp = cu.splines.new('POLY'); sp.points.add(len(r) - 1); sp.use_cyclic_u = True
        for p, (x, s) in zip(sp.points, r): p.co = (x, -s, 0, 1)
    o = bpy.data.objects.new('c', cu); bpy.context.collection.objects.link(o)
    bm = bmesh.new(); bm.from_mesh(o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh())
    bpy.data.objects.remove(o)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    for i in range(1, 50):
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, -i / 50, 0), plane_no=(0, 1, 0), dist=2e-4)
    # Curve edges were rounded in a unit-thick slab, so pull the straight wall in: z keeps only the rounding.
    for v in bm.verts:
        z = abs(v.co.z); v.co.z = math.copysign((z - (.5 - edge)) / edge if z > .5 - edge + 1e-7 else 0, v.co.z)
    return bm

def shape_side(bm, spec):
    for v in bm.verts:
        s = max(0, min(1, -v.co.y)); h = at(spec['thick'], s) / 2; r = min(spec['edge'], h * .8); z = v.co.z
        side = 1 if v.co.z > 0 or (v.co.z == 0 and math.copysign(1, v.co.z) > 0) else -1
        v.co.z = side * (h - r + abs(z) * r) + (at(spec['bend'], s) if 'bend' in spec else 0)

def ribbons(body, lines, width, teeth=None, mat=None):
    """Thin dark lines laid on both faces, for the joint, the closed jaws and the ratchet."""
    tree = BVHTree.FromBMesh(body); bm = bmesh.new()
    for n, line in enumerate(lines):
        pts = [Vector((x, -s)) for x, s in line]; fine = []
        for a, b in zip(pts, pts[1:]):
            k = max(1, round((b - a).length / (.0024 if n == teeth else .008)))
            fine += [a.lerp(b, i / k) for i in range(k)]
        fine.append(pts[-1])
        if n == teeth: fine = [p + Vector(((.0011 if i % 2 else -.0011), 0)) for i, p in enumerate(fine)]
        for up in (1, -1):
            prev = None
            for i, p in enumerate(fine):
                d = (fine[min(i + 1, len(fine) - 1)] - fine[max(i - 1, 0)]).normalized(); nrm = Vector((-d.y, d.x)) * width / 2
                row = []
                for q in (p + nrm, p - nrm):
                    hit = tree.ray_cast(Vector((q.x, q.y, up)), Vector((0, 0, -up)))[0]
                    row.append(hit and bm.verts.new((q.x, q.y, hit.z + up * .0003)))
                if prev and all(prev) and all(row):
                    f = [prev[0], prev[1], row[1], row[0]]; bm.faces.new(f if up > 0 else f[::-1])
                prev = row
    return bm

def revolve(profile, n=40):
    bm = bmesh.new(); rows = [[bm.verts.new((r * math.cos(a), -s, r * math.sin(a))) for a in (i / n * math.tau for i in range(n))] for s, r in profile]
    for a, b in zip(rows, rows[1:]):
        for i in range(n): bm.faces.new((a[i], b[i], b[(i + 1) % n], a[(i + 1) % n]))
    for r in (rows[0], rows[-1]): bm.faces.new(r)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm

def band(path, thick):
    """Bent strip. path: (y, z, half width); used for the Langenbeck blade."""
    bm = bmesh.new(); rows = []
    for i, (y, z, w) in enumerate(path):
        a, b = path[max(i - 1, 0)], path[min(i + 1, len(path) - 1)]; d = Vector((0, b[0] - a[0], b[1] - a[1])).normalized()
        n = Vector((0, -d.z, d.y)) * thick / 2; c = Vector((0, y, z)); e = thick * .3
        ring = [(-w, -.4), (-w, .4), (-w + e, 1), (w - e, 1), (w, .4), (w, -.4), (w - e, -1), (-w + e, -1)]
        rows.append([bm.verts.new(c + Vector((x, 0, 0)) + n * k) for x, k in ring])
    for a, b in zip(rows, rows[1:]):
        for i in range(8): bm.faces.new((a[i], b[i], b[(i + 1) % 8], a[(i + 1) % 8]))
    for r in (rows[0], rows[-1]): bm.faces.new(r)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm

def build(name, traced):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    steel, dark = material('steel', (.60, .62, .64), 1, .3), material('dark', (.012, .014, .016), .3, .7)
    spec = SPEC[name]; bm = slab(traced['rings'], spec['edge']); shape_side(bm, spec)
    if traced['lines']: add('lines', ribbons(bm, traced['lines'], .0016 if name == 'scissors' else .0014, spec.get('teeth')), dark)
    if 'screw' in spec:
        x, s, r = spec['screw']; h = at(spec['thick'], s) / 2
        for up in (1, -1):
            for rad, lift, m in ((r, .0004, dark), (r * .9, .0008, steel)):
                b = bmesh.new(); bmesh.ops.create_circle(b, cap_ends=True, radius=rad, segments=28)
                for v in b.verts: v.co = Vector((v.co.x + x, v.co.y - s, up * (h + lift)))
                if up < 0: bmesh.ops.reverse_faces(b, faces=b.faces)
                add('screw', b, m)
            b = bmesh.new(); q = [b.verts.new((x + a * r * .85 * .5 + c * r * .12 * .87, -s + a * r * .85 * .87 - c * r * .12 * .5, up * (h + .0012))) for a, c in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
            f = b.faces.new(q); f.normal_update()
            if f.normal.z * up < 0: f.normal_flip()
            add('slot', b, dark)
    add('body', bm, steel)
    if name == 'langenbeck':
        w = .0385; path = [(-.02, 0, .030), (-.008, .0005, w), (-.002, .003, w), (.001, .009, w), (.002, .02, w), (.004, .06, w), (.006, .11, w), (.007, .150, w), (.005, .160, w * .97), (-.002, .167, w * .9), (-.016, .172, w * .72), (-.03, .174, w * .4)]
        add('blade', band(path, .012), steel, 50)
    if name == 'elevator':
        knurl = material('knurl', (.45, .45, .44), 1, .45)
        add('shaft', revolve([(.30, .0125), (.485, .0135), (.496, .016), (.503, .022)]), steel)
        add('ferrule', revolve([(.503, .034), (.506, .0395), (.562, .0395), (.563, .036)]), steel)
        add('grip', revolve([(.562, .036), (.564, .0432), (.926, .0432), (.928, .036)]), knurl, uv=lambda c: (math.atan2(c.z, c.x) / math.tau, c.y))
        add('cap', revolve([(.927, .036), (.928, .0405), (.997, .0405), (1, .038)]), steel)
    L = LENGTH_MM[name] / 1000
    for o in bpy.context.scene.objects: o.scale = (L, L, L); o.select_set(True)
    bpy.context.view_layer.objects.active = bpy.context.scene.objects[0]
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    tris = sum(len(p.vertices) - 2 for o in bpy.context.scene.objects for p in o.data.polygons)
    path = os.path.join(OUT, FILE[name] + '.glb'); os.makedirs(OUT, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_yup=True, export_apply=True)
    print('BUILT', name, tris, 'triangles', os.path.getsize(path) // 1024, 'kB')

for name, traced in json.load(open(os.path.join(HERE, 'outlines.json'))).items():
    build(name, traced)
