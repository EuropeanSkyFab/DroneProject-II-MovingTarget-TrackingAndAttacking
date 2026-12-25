# -*- coding: utf-8 -*-
"""
Generate a low-poly Blackbird-like visual mesh (OBJ + COLLADA DAE).

Coordinate frame: +X forward (nose), +Y left, +Z up, meters, origin at CG/body center.
Prop hubs: (±0.17, ±0.17, +0.10) m; prop axis +Z; prop diameter 0.1524 m (6 in).
This is a visual appearance mesh only; collision/inertia/motor dynamics are handled by bridge.
"""
import math
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import numpy as np
import trimesh

OUT_DIR = r"E:\DeepSeekWorkspace\模型文件\blackbird_2026-12-25"
PROP_R = 0.0762          # 6 in / 2
HUB_X = 0.17
HUB_Y = 0.17
HUB_Z = 0.10
BODY_LEN = 0.40

# ----------------------------------------------------------------------------
# Materials
# ----------------------------------------------------------------------------
MATERIALS = {
    "blackbird_carbon": {
        "diffuse": (0.035, 0.036, 0.042, 1.0),
        "ambient": (0.012, 0.012, 0.015, 1.0),
        "specular": (0.16, 0.16, 0.18, 1.0),
        "shininess": 28.0,
    },
    "blackbird_prop": {
        "diffuse": (0.018, 0.018, 0.022, 1.0),
        "ambient": (0.008, 0.008, 0.010, 1.0),
        "specular": (0.08, 0.08, 0.09, 1.0),
        "shininess": 18.0,
    },
    "blackbird_metal": {
        "diffuse": (0.32, 0.33, 0.36, 1.0),
        "ambient": (0.10, 0.10, 0.11, 1.0),
        "specular": (0.70, 0.70, 0.72, 1.0),
        "shininess": 90.0,
    },
}


def mesh_from(verts, faces):
    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=float),
                        faces=np.asarray(faces, dtype=int),
                        process=True)
    # make normals consistent (closed parts)
    try:
        if not m.is_watertight:
            trimesh.repair.fix_normals(m)
        else:
            trimesh.repair.fix_normals(m)
    except Exception:
        pass
    return m


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def lathe_x(profile, sections=36, cap=True):
    """Revolve (x, radius) profile around X axis. Profile x increasing."""
    verts, faces = [], []
    n = len(profile)
    for x, r in profile:
        for j in range(sections):
            a = 2.0 * math.pi * j / sections
            verts.append((x, r * math.cos(a), r * math.sin(a)))
    for i in range(n - 1):
        for j in range(sections):
            a = i * sections + j
            b = i * sections + (j + 1) % sections
            c = (i + 1) * sections + (j + 1) % sections
            d = (i + 1) * sections + j
            faces.append((a, b, c))
            faces.append((a, c, d))
    if cap:
        # end discs
        x0, r0 = profile[0]
        x1, r1 = profile[-1]
        c0 = len(verts); verts.append((x0, 0.0, 0.0))
        c1 = len(verts); verts.append((x1, 0.0, 0.0))
        for j in range(sections):
            a = j
            b = (j + 1) % sections
            faces.append((c0, b, a))
        base = (n - 1) * sections
        for j in range(sections):
            a = base + j
            b = base + (j + 1) % sections
            faces.append((c1, a, b))
    return mesh_from(verts, faces)


def lathe_z(profile_zr, sections=32, cap=True):
    """Revolve (z, radius) profile around Z axis."""
    verts, faces = [], []
    n = len(profile_zr)
    for z, r in profile_zr:
        for j in range(sections):
            a = 2.0 * math.pi * j / sections
            verts.append((r * math.cos(a), r * math.sin(a), z))
    for i in range(n - 1):
        for j in range(sections):
            a = i * sections + j
            b = i * sections + (j + 1) % sections
            c = (i + 1) * sections + (j + 1) % sections
            d = (i + 1) * sections + j
            faces.append((a, b, c))
            faces.append((a, c, d))
    if cap:
        z0, r0 = profile_zr[0]
        z1, r1 = profile_zr[-1]
        c0 = len(verts); verts.append((0.0, 0.0, z0))
        c1 = len(verts); verts.append((0.0, 0.0, z1))
        for j in range(sections):
            a = j
            b = (j + 1) % sections
            faces.append((c0, a, b))
        base = (n - 1) * sections
        for j in range(sections):
            a = base + j
            b = base + (j + 1) % sections
            faces.append((c1, b, a))
    return mesh_from(verts, faces)


def beam(p0, p1, width, height, sections=10):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return None
    m = trimesh.creation.box(extents=[L, width, height])
    z = d / L
    # build orthonormal basis with local x -> d
    x = z
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(x, up)) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    y = np.cross(up, x); y /= np.linalg.norm(y)
    zz = np.cross(x, y)
    R = np.column_stack([x, y, zz])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = (p0 + p1) / 2.0
    m.apply_transform(T)
    return m


def fin(x_center, x_len, radial_center, radial_len, angle_deg, thickness=0.0025):
    """Swept tail fin (trapezoid plate) at angle around X axis."""
    r0 = radial_center - radial_len / 2.0
    r1 = radial_center + radial_len / 2.0
    c_root = x_len * 1.25
    c_tip = x_len * 0.55
    sweep = x_len * 0.55
    t = thickness
    xr_le, xr_te = x_center + c_root / 2.0, x_center - c_root / 2.0
    xt_le, xt_te = x_center + c_tip / 2.0 - sweep, x_center - c_tip / 2.0 - sweep
    verts = [
        (xr_le, -t / 2, r0), (xr_te, -t / 2, r0),
        (xr_le,  t / 2, r0), (xr_te,  t / 2, r0),
        (xt_le, -t / 2, r1), (xt_te, -t / 2, r1),
        (xt_le,  t / 2, r1), (xt_te,  t / 2, r1),
    ]
    faces = [
        # root, tip caps
        (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
        # leading / trailing edges
        (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
        # side faces
        (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
    ]
    m = mesh_from(verts, faces)
    a = math.radians(angle_deg)
    R = trimesh.transformations.rotation_matrix(a, [1, 0, 0])
    m.apply_transform(R)
    return m


def apply_tf(mesh, translate=(0, 0, 0), rotate=None):
    m = mesh.copy()
    if rotate is not None:
        m.apply_transform(rotate)
    m.apply_translation(list(translate))
    return m


# ----------------------------------------------------------------------------
# Fuselage / body parts
# ----------------------------------------------------------------------------
def build_body_parts():
    parts = []  # (mesh, material, name)

    fus_profile = [
        (-0.200, 0.006), (-0.188, 0.018), (-0.170, 0.030), (-0.145, 0.039),
        (-0.110, 0.046), (-0.070, 0.050), (-0.020, 0.052), (0.030, 0.052),
        (0.075, 0.050), (0.115, 0.046), (0.150, 0.039), (0.178, 0.028),
        (0.194, 0.016), (0.200, 0.005),
    ]
    parts.append((lathe_x(fus_profile, sections=44), "blackbird_carbon", "fuselage"))

    pod_profile = [
        (-0.060, 0.010), (-0.052, 0.019), (-0.035, 0.025), (-0.010, 0.028),
        (0.015, 0.028), (0.040, 0.024), (0.055, 0.014), (0.060, 0.005),
    ]
    for sx in (1, -1):
        for sy in (1, -1):
            tx, ty = sx * HUB_X, sy * HUB_Y
            pod = lathe_x(pod_profile, sections=28)
            pod.apply_translation([tx, ty, 0.040])
            parts.append((pod, "blackbird_carbon", f"pod_{sx}_{sy}"))
            # short shaft from pod top to prop hub
            shaft = trimesh.creation.cylinder(radius=0.0075, height=0.050, sections=16)
            shaft.apply_translation([tx, ty, 0.080])
            parts.append((shaft, "blackbird_metal", f"shaft_{sx}_{sy}"))
            # arm from body to pod
            arm = beam((sx * 0.045, sy * 0.038, 0.012), (tx, ty, 0.040),
                       width=0.018, height=0.010)
            parts.append((arm, "blackbird_carbon", f"arm_{sx}_{sy}"))

    # tail fins, 4 at 45-degree X pattern
    for ang in (45, 135, 225, 315):
        parts.append((fin(-0.175, 0.070, 0.048, 0.055, ang, 0.0025),
                      "blackbird_carbon", f"tail_fin_{ang}"))

    # small dorsal spine / sensor fairing (non-functional, visual)
    spine = trimesh.creation.box(extents=[0.10, 0.014, 0.008])
    spine.apply_translation([0.02, 0.0, 0.054])
    parts.append((spine, "blackbird_carbon", "dorsal_spine"))

    return parts


# ----------------------------------------------------------------------------
# Propeller (one 2-blade prop + spinner, origin at hub, axis +Z)
# ----------------------------------------------------------------------------
def build_prop_parts():
    parts = []

    # hub
    hub = lathe_z([(-0.006, 0.0135), (0.006, 0.0135)], sections=24)
    parts.append((hub, "blackbird_metal", "prop_hub"))

    # spinner cone, +Z
    spinner = lathe_z([(0.006, 0.0132), (0.014, 0.0125), (0.026, 0.0100),
                       (0.038, 0.0068), (0.048, 0.0030), (0.053, 0.0008)],
                      sections=24)
    parts.append((spinner, "blackbird_metal", "prop_spinner"))

    # blade stations: (radius, chord, leading-edge serration, pitch deg)
    stations = [
        (0.010, 0.016, 0.000, 24.0),
        (0.016, 0.023, 0.0025, 28.0),
        (0.024, 0.029, 0.000, 32.0),
        (0.032, 0.032, 0.0030, 35.0),
        (0.040, 0.033, 0.000, 38.0),
        (0.048, 0.032, 0.0030, 41.0),
        (0.056, 0.029, 0.000, 43.0),
        (0.064, 0.025, 0.0028, 45.0),
        (0.070, 0.019, 0.000, 47.0),
        (0.075, 0.012, 0.0020, 48.0),
        (0.0762, 0.007, 0.000, 48.0),
    ]
    t = 0.0022
    for sign in (1, -1):
        verts, faces = [], []
        for r, c, extra, pitch in stations:
            th = math.radians(pitch)
            x_te = -c / 2.0
            x_le = c / 2.0 + extra
            # blade plane z=0; pitch by raising leading edge (relative to z=0)
            z_le = x_le * math.tan(th)
            z_te = x_te * math.tan(th)
            # 4 vertices: le_top, le_bot, te_top, te_bot (top = z + t/2)
            verts.extend([
                (x_le, sign * r, z_le + t / 2.0),
                (x_le, sign * r, z_le - t / 2.0),
                (x_te, sign * r, z_te + t / 2.0),
                (x_te, sign * r, z_te - t / 2.0),
            ])
        n = len(stations)
        for i in range(n - 1):
            a = i * 4
            b = (i + 1) * 4
            # top surface
            faces += [(a + 0, b + 0, b + 2), (a + 0, b + 2, a + 2)]
            # bottom surface
            faces += [(a + 1, a + 3, b + 3), (a + 1, b + 3, b + 1)]
            # leading edge
            faces += [(a + 0, a + 1, b + 1), (a + 0, b + 1, b + 0)]
            # trailing edge
            faces += [(a + 2, b + 2, b + 3), (a + 2, b + 3, a + 3)]
        # root and tip caps
        a = 0
        faces += [(a + 0, a + 2, a + 3), (a + 0, a + 3, a + 1)]
        a = (n - 1) * 4
        faces += [(a + 0, a + 1, a + 3), (a + 0, a + 3, a + 2)]
        blade = mesh_from(verts, faces)
        parts.append((blade, "blackbird_prop", f"blade_{sign}"))

    return parts


# ----------------------------------------------------------------------------
# Assembly / export
# ----------------------------------------------------------------------------
def combine_by_material(part_list):
    """part_list: [(mesh, material, name)] -> {material: trimesh.Trimesh}"""
    groups = {}
    for mesh, mat, _name in part_list:
        if mesh is None:
            continue
        groups.setdefault(mat, []).append(mesh)
    out = {}
    for mat, meshes in groups.items():
        out[mat] = trimesh.util.concatenate(meshes)
    return out


def transform_parts(part_list, translate=(0, 0, 0), rotate=None):
    return [(apply_tf(m, translate, rotate), mat, name + "_inst") for m, mat, name in part_list]


def write_obj_mtl(groups, base_path):
    """Write OBJ + MTL from {material: mesh} groups."""
    obj_lines = [f"# Blackbird visual mesh (generated {datetime.now(timezone.utc).isoformat()})",
                 "# Units: meters; +X forward, +Y left, +Z up",
                 f"mtllib {os.path.basename(base_path)}.mtl"]
    v_off = 1
    vn_off = 1
    for mat, mesh in groups.items():
        obj_lines.append(f"o {mat}")
        obj_lines.append(f"usemtl {mat}")
        verts = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
        normals = np.asarray(mesh.vertex_normals)
        for v in verts:
            obj_lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        for n in normals:
            obj_lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        for f in faces:
            # normals indexed per vertex
            obj_lines.append(f"f {f[0]+v_off}//{f[0]+vn_off} {f[1]+v_off}//{f[1]+vn_off} {f[2]+v_off}//{f[2]+vn_off}")
        v_off += len(verts)
        vn_off += len(normals)
    obj_path = base_path + ".obj"
    with open(obj_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(obj_lines) + "\n")
    mtl_lines = [f"# Blackbird materials (generated {datetime.now(timezone.utc).isoformat()})"]
    for mat, spec in MATERIALS.items():
        d = spec["diffuse"]; a = spec["ambient"]; s = spec["specular"]
        mtl_lines += [
            f"newmtl {mat}",
            f"Ka {a[0]:.4f} {a[1]:.4f} {a[2]:.4f}",
            f"Kd {d[0]:.4f} {d[1]:.4f} {d[2]:.4f}",
            f"Ks {s[0]:.4f} {s[1]:.4f} {s[2]:.4f}",
            f"Ns {spec['shininess']:.1f}",
            "d 1.0",
            "illum 2",
            "",
        ]
    with open(base_path + ".mtl", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(mtl_lines) + "\n")
    return obj_path


def write_dae(groups, base_path):
    """Write a simple COLLADA 1.4.1 DAE with positions/normals and phong materials."""
    ns = "http://www.collada.org/2005/11/COLLADASchema"
    root = ET.Element("COLLADA", xmlns=ns, version="1.4.1")
    asset = ET.SubElement(root, "asset")
    contrib = ET.SubElement(asset, "contributor")
    ET.SubElement(contrib, "authoring_tool").text = "DSH Blackbird procedural mesh generator"
    ET.SubElement(asset, "created").text = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ET.SubElement(asset, "modified").text = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ET.SubElement(asset, "unit", name="meter", meter="1")
    ET.SubElement(asset, "up_axis").text = "Z_UP"

    eff_lib = ET.SubElement(root, "library_effects")
    mat_lib = ET.SubElement(root, "library_materials")
    for mat, spec in MATERIALS.items():
        eff = ET.SubElement(eff_lib, "effect", id=f"effect-{mat}")
        prof = ET.SubElement(eff, "profile_COMMON")
        tech = ET.SubElement(prof, "technique", sid="common")
        phong = ET.SubElement(tech, "phong")
        for tag, key in (("ambient", "ambient"), ("diffuse", "diffuse"), ("specular", "specular")):
            el = ET.SubElement(phong, tag)
            ET.SubElement(el, "color").text = " ".join(f"{v:.5f}" for v in spec[key])
        sh = ET.SubElement(phong, "shininess")
        ET.SubElement(sh, "float").text = f"{spec['shininess']:.2f}"
        matel = ET.SubElement(mat_lib, "material", id=f"mat-{mat}", name=mat)
        ET.SubElement(matel, "instance_effect", url=f"#effect-{mat}")

    geom_lib = ET.SubElement(root, "library_geometries")
    geom_ids = []
    for mat, mesh in groups.items():
        gid = f"geom-{mat}"
        gid_mesh = f"{gid}-mesh"
        geom_ids.append((gid, mat))
        geom = ET.SubElement(geom_lib, "geometry", id=gid, name=gid_mesh)
        mesh_el = ET.SubElement(geom, "mesh")
        verts = np.asarray(mesh.vertices, dtype=float)
        normals = np.asarray(mesh.vertex_normals, dtype=float)
        faces = np.asarray(mesh.faces, dtype=int)
        # positions source
        src = ET.SubElement(mesh_el, "source", id=f"{gid}-positions")
        fa = ET.SubElement(src, "float_array", id=f"{gid}-positions-array", count=str(len(verts) * 3))
        fa.text = " ".join(f"{x:.6f}" for x in verts.reshape(-1))
        tc = ET.SubElement(src, "technique_common")
        acc = ET.SubElement(tc, "accessor", source=f"#{gid}-positions-array", count=str(len(verts)), stride="3")
        for name in ("X", "Y", "Z"):
            ET.SubElement(acc, "param", name=name, type="float")
        # normals source
        srcn = ET.SubElement(mesh_el, "source", id=f"{gid}-normals")
        fan = ET.SubElement(srcn, "float_array", id=f"{gid}-normals-array", count=str(len(normals) * 3))
        fan.text = " ".join(f"{x:.6f}" for x in normals.reshape(-1))
        tcn = ET.SubElement(srcn, "technique_common")
        accn = ET.SubElement(tcn, "accessor", source=f"#{gid}-normals-array", count=str(len(normals)), stride="3")
        for name in ("X", "Y", "Z"):
            ET.SubElement(accn, "param", name=name, type="float")
        # vertices
        verts_el = ET.SubElement(mesh_el, "vertices", id=f"{gid}-vertices")
        ET.SubElement(verts_el, "input", semantic="POSITION", source=f"#{gid}-positions")
        # triangles
        tri = ET.SubElement(mesh_el, "triangles", count=str(len(faces)), material=mat)
        ET.SubElement(tri, "input", semantic="VERTEX", source=f"#{gid}-vertices", offset="0")
        ET.SubElement(tri, "input", semantic="NORMAL", source=f"#{gid}-normals", offset="1")
        p = ET.SubElement(tri, "p")
        idx = []
        for f in faces:
            for vi in f:
                idx.append(str(int(vi)))
                idx.append(str(int(vi)))
        p.text = " ".join(idx)

    visual_scenes = ET.SubElement(root, "library_visual_scenes")
    vscene = ET.SubElement(visual_scenes, "visual_scene", id="Scene", name="Scene")
    node = ET.SubElement(vscene, "node", id="Blackbird", name="Blackbird")
    for gid, mat in geom_ids:
        ig = ET.SubElement(node, "instance_geometry", url=f"#{gid}")
        bm = ET.SubElement(ig, "bind_material")
        tcbm = ET.SubElement(bm, "technique_common")
        ET.SubElement(tcbm, "instance_material", symbol=mat, target=f"#mat-{mat}")

    scene_el = ET.SubElement(root, "scene")
    ET.SubElement(scene_el, "instance_visual_scene", url="#Scene")
    ET.indent(root, space="  ")
    xml = ET.tostring(root, encoding="unicode")
    dae_path = base_path + ".dae"
    with open(dae_path, "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="utf-8"?>\n' + xml + "\n")
    return dae_path


def export_model(groups, base_path, with_models=True):
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    obj = write_obj_mtl(groups, base_path)
    dae = write_dae(groups, base_path)
    return obj, dae


def build_and_export():
    os.makedirs(OUT_DIR, exist_ok=True)
    body_parts = build_body_parts()
    prop_parts = build_prop_parts()

    # Body (local / assembled without props)
    body_groups = combine_by_material(body_parts)
    export_model(body_groups, os.path.join(OUT_DIR, "blackbird_body"))

    # Prop (one 2-blade prop + spinner, origin at hub, axis +Z)
    prop_groups = combine_by_material(prop_parts)
    export_model(prop_groups, os.path.join(OUT_DIR, "blackbird_prop"))

    # Full assembly: body + 4 props at hubs
    full_parts = list(body_parts)
    for sx in (1, -1):
        for sy in (1, -1):
            full_parts += transform_parts(prop_parts, (sx * HUB_X, sy * HUB_Y, HUB_Z))
    full_groups = combine_by_material(full_parts)
    export_model(full_groups, os.path.join(OUT_DIR, "blackbird_full"))

    # Stats
    stats = {}
    for name, groups in (("body", body_groups), ("prop", prop_groups), ("full", full_groups)):
        nv = sum(len(m.vertices) for m in groups.values())
        nf = sum(len(m.faces) for m in groups.values())
        mins = np.min(np.vstack([m.vertices for m in groups.values()]), axis=0)
        maxs = np.max(np.vstack([m.vertices for m in groups.values()]), axis=0)
        stats[name] = (nv, nf, mins.tolist(), maxs.tolist())
    for k, v in stats.items():
        print(k, 'verts', v[0], 'faces', v[1], 'bounds', np.round(v[2], 3).tolist(), np.round(v[3], 3).tolist())
    return stats


if __name__ == "__main__":
    build_and_export()
