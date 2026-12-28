# -*- coding: utf-8 -*-
"""
Generate a low-poly Blackbird-like visual mesh (OBJ + COLLADA DAE).

CORRECTED 2026-12-25: Blackbird has FOUR FORWARD-FACING TRACTOR PROPELLERS
whose axes are parallel to the rocket-shaped fuselage (+X), NOT vertical lift
rotors (+Z).  This matches the public photos: propellers sit ahead of the four
nacelles/arms in a puller layout; spinners point forward (+X).  The airframe
appears to be a tail-sitter: on the launch stand it sits nose-up (body vertical,
prop axes up) and transitions to horizontal forward flight.

Coordinate frame: +X forward (nose), +Y left, +Z up, meters, origin at CG/body center.
Prop hubs: (-0.055, ±0.12, ±0.12) m; prop axis +X; prop diameter 0.1524 m (6 in).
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
HUB_X = -0.055           # prop plane ahead of motor/pod; behind rocket nose
HUB_Y = 0.12             # corner coordinates in YZ; radial distance 0.1697 m
HUB_Z = 0.12
BODY_LEN = 0.40

# ----------------------------------------------------------------------------
# Materials (photos: dark carbon body/fins/props, dark gunmetal motor housings/spinners)
# ----------------------------------------------------------------------------
MATERIALS = {
    "blackbird_carbon": {
        "diffuse": (0.045, 0.046, 0.050, 1.0),
        "ambient": (0.015, 0.015, 0.017, 1.0),
        "specular": (0.18, 0.18, 0.20, 1.0),
        "shininess": 26.0,
    },
    "blackbird_prop": {
        "diffuse": (0.018, 0.018, 0.021, 1.0),
        "ambient": (0.008, 0.008, 0.010, 1.0),
        "specular": (0.06, 0.06, 0.07, 1.0),
        "shininess": 16.0,
    },
    "blackbird_metal": {
        "diffuse": (0.14, 0.145, 0.16, 1.0),
        "ambient": (0.045, 0.045, 0.050, 1.0),
        "specular": (0.42, 0.42, 0.44, 1.0),
        "shininess": 70.0,
    },
}


def mesh_from(verts, faces):
    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=float),
                        faces=np.asarray(faces, dtype=int),
                        process=True)
    try:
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


def cyl_x(x_center, radius, length, sections=24):
    """Cylinder with axis parallel to X."""
    m = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)
    # default cylinder axis is Z -> rotate to X
    R = trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0])
    m.apply_transform(R)
    m.apply_translation([x_center, 0.0, 0.0])
    return m


def swept_fin(x_root, x_tip, r0, r1, c_root, c_tip, angle_deg, thickness=0.004):
    """Swept fin/arm plate in the X-radial plane, rotated angle around X."""
    a = math.radians(angle_deg)
    u = np.array([0.0, math.cos(a), math.sin(a)])      # radial direction
    v = np.array([0.0, -math.sin(a), math.cos(a)])     # thickness direction
    t = thickness
    xr_le, xr_te = x_root + c_root / 2.0, x_root - c_root / 2.0
    xt_le, xt_te = x_tip + c_tip / 2.0, x_tip - c_tip / 2.0
    # 8 vertices: root LE ±v, root TE ±v, tip LE ±v, tip TE ±v
    verts = [
        np.array([xr_le, 0, 0]) + r0 * u - t / 2 * v,
        np.array([xr_te, 0, 0]) + r0 * u - t / 2 * v,
        np.array([xr_le, 0, 0]) + r0 * u + t / 2 * v,
        np.array([xr_te, 0, 0]) + r0 * u + t / 2 * v,
        np.array([xt_le, 0, 0]) + r1 * u - t / 2 * v,
        np.array([xt_te, 0, 0]) + r1 * u - t / 2 * v,
        np.array([xt_le, 0, 0]) + r1 * u + t / 2 * v,
        np.array([xt_te, 0, 0]) + r1 * u + t / 2 * v,
    ]
    faces = [
        (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),       # root/tip caps
        (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),       # LE / TE edges
        (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),       # side faces
    ]
    return mesh_from(verts, faces)


# ----------------------------------------------------------------------------
# Fuselage / body parts (rocket body + 4 fins + 4 tractor nacelles + forward props)
# ----------------------------------------------------------------------------
def build_body_parts():
    parts = []

    fus_profile = [
        (-0.200, 0.008), (-0.188, 0.020), (-0.170, 0.032), (-0.145, 0.041),
        (-0.110, 0.047), (-0.070, 0.050), (-0.020, 0.052), (0.030, 0.052),
        (0.075, 0.050), (0.115, 0.046), (0.150, 0.039), (0.178, 0.028),
        (0.194, 0.016), (0.200, 0.005),
    ]
    parts.append((lathe_x(fus_profile, sections=44), "blackbird_carbon", "fuselage"))

    # small nose sensor/pitot fairing (photos show a small nose tip/dark cap)
    nose_tip = lathe_x([(0.200, 0.006), (0.208, 0.004), (0.214, 0.0015)], sections=20)
    parts.append((nose_tip, "blackbird_metal", "nose_tip"))

    # x-axis of prop hubs; radial 0.17 m at 45-degree corners -> y,z = ±0.12
    radial = math.hypot(HUB_Y, HUB_Z)  # 0.1697
    for ang in (45.0, 135.0, 225.0, 315.0):
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        y, z = radial * ca, radial * sa

        # carbon rear bullet of the nacelle: x ~ -0.19 .. -0.095
        pod_profile = [
            (-0.190, 0.006), (-0.181, 0.017), (-0.167, 0.024), (-0.148, 0.028),
            (-0.128, 0.028), (-0.110, 0.025), (-0.098, 0.019), (-0.093, 0.014),
        ]
        pod = lathe_x(pod_profile, sections=28)
        pod.apply_translation([0.0, y, z])
        parts.append((pod, "blackbird_carbon", f"pod_{ang}"))

        # dark motor housing / ribbed front section: x ~ -0.100 .. -0.055
        motor = cyl_x(-0.078, 0.0300, 0.045, sections=24)
        motor.apply_translation([0.0, y, z])
        parts.append((motor, "blackbird_metal", f"motor_{ang}"))
        for rx in (-0.092, -0.078, -0.064):
            rib = cyl_x(rx, 0.0312, 0.0045, sections=24)
            rib.apply_translation([0.0, y, z])
            parts.append((rib, "blackbird_metal", f"rib_{ang}_{rx}"))

        # short shaft from motor face to prop hub
        shaft = cyl_x(-0.052, 0.008, 0.010, sections=16)
        shaft.apply_translation([0.0, y, z])
        parts.append((shaft, "blackbird_metal", f"shaft_{ang}"))

        # large swept carbon fin/arm from rear body to nacelle
        # root near body radius ~0.045 at x~-0.16; tip at nacelle radial 0.16 at x~-0.12
        finm = swept_fin(-0.160, -0.120, 0.045, 0.160, 0.090, 0.135, ang, thickness=0.0045)
        parts.append((finm, "blackbird_carbon", f"fin_{ang}"))

    return parts


# ----------------------------------------------------------------------------
# Propeller (one 2-blade tractor prop + spinner, origin at hub, axis +X)
# Built along +Z then rotated +90 deg about Y -> +Z maps to +X.
# ----------------------------------------------------------------------------
def build_prop_parts():
    parts = []

    # hub
    hub = lathe_z([(-0.006, 0.0135), (0.006, 0.0135)], sections=24)
    parts.append((hub, "blackbird_metal", "prop_hub"))

    # spinner cone points +Z pre-rotation -> +X after rotation
    spinner = lathe_z([(0.006, 0.0132), (0.014, 0.0125), (0.026, 0.0100),
                       (0.038, 0.0068), (0.046, 0.0030), (0.050, 0.0008)],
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
            z_le = x_le * math.tan(th)
            z_te = x_te * math.tan(th)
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
            faces += [(a + 0, b + 0, b + 2), (a + 0, b + 2, a + 2)]
            faces += [(a + 1, a + 3, b + 3), (a + 1, b + 3, b + 1)]
            faces += [(a + 0, a + 1, b + 1), (a + 0, b + 1, b + 0)]
            faces += [(a + 2, b + 2, b + 3), (a + 2, b + 3, a + 3)]
        a = 0
        faces += [(a + 0, a + 2, a + 3), (a + 0, a + 3, a + 1)]
        a = (n - 1) * 4
        faces += [(a + 0, a + 1, a + 3), (a + 0, a + 3, a + 2)]
        blade = mesh_from(verts, faces)
        parts.append((blade, "blackbird_prop", f"blade_{sign}"))

    # rotate every prop part: +Z -> +X, disk plane -> YZ
    R = trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0])
    out = []
    for m, mat, name in parts:
        m = m.copy()
        m.apply_transform(R)
        out.append((m, mat, name))
    return out


# ----------------------------------------------------------------------------
# Assembly / export
# ----------------------------------------------------------------------------
def combine_by_material(part_list):
    groups = {}
    for mesh, mat, _name in part_list:
        if mesh is None:
            continue
        groups.setdefault(mat, []).append(mesh)
    return {mat: trimesh.util.concatenate(ms) for mat, ms in groups.items()}


def transform_parts(part_list, translate=(0, 0, 0), rotate=None):
    return [(apply_tf(m, translate, rotate), mat, name + "_inst") for m, mat, name in part_list]


def apply_tf(mesh, translate=(0, 0, 0), rotate=None):
    m = mesh.copy()
    if rotate is not None:
        m.apply_transform(rotate)
    m.apply_translation(list(translate))
    return m


def write_obj_mtl(groups, base_path):
    obj_lines = [f"# Blackbird visual mesh (generated {datetime.now(timezone.utc).isoformat()})",
                 "# Units: meters; +X forward, +Y left, +Z up; prop axes +X (forward-facing tractor)",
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
    ns = "http://www.collada.org/2005/11/COLLADASchema"
    root = ET.Element("COLLADA", xmlns=ns, version="1.4.1")
    asset = ET.SubElement(root, "asset")
    contrib = ET.SubElement(asset, "contributor")
    ET.SubElement(contrib, "authoring_tool").text = "DSH Blackbird procedural mesh generator (forward-prop corrected)"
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
        src = ET.SubElement(mesh_el, "source", id=f"{gid}-positions")
        fa = ET.SubElement(src, "float_array", id=f"{gid}-positions-array", count=str(len(verts) * 3))
        fa.text = " ".join(f"{x:.6f}" for x in verts.reshape(-1))
        tc = ET.SubElement(src, "technique_common")
        acc = ET.SubElement(tc, "accessor", source=f"#{gid}-positions-array", count=str(len(verts)), stride="3")
        for name in ("X", "Y", "Z"):
            ET.SubElement(acc, "param", name=name, type="float")
        srcn = ET.SubElement(mesh_el, "source", id=f"{gid}-normals")
        fan = ET.SubElement(srcn, "float_array", id=f"{gid}-normals-array", count=str(len(normals) * 3))
        fan.text = " ".join(f"{x:.6f}" for x in normals.reshape(-1))
        tcn = ET.SubElement(srcn, "technique_common")
        accn = ET.SubElement(tcn, "accessor", source=f"#{gid}-normals-array", count=str(len(normals)), stride="3")
        for name in ("X", "Y", "Z"):
            ET.SubElement(accn, "param", name=name, type="float")
        verts_el = ET.SubElement(mesh_el, "vertices", id=f"{gid}-vertices")
        ET.SubElement(verts_el, "input", semantic="POSITION", source=f"#{gid}-positions")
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


def export_model(groups, base_path):
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    return write_obj_mtl(groups, base_path), write_dae(groups, base_path)


def build_and_export():
    os.makedirs(OUT_DIR, exist_ok=True)
    body_parts = build_body_parts()
    prop_parts = build_prop_parts()

    body_groups = combine_by_material(body_parts)
    export_model(body_groups, os.path.join(OUT_DIR, "blackbird_body"))

    prop_groups = combine_by_material(prop_parts)
    export_model(prop_groups, os.path.join(OUT_DIR, "blackbird_prop"))

    # Full assembly: body + one prop at each of the 4 hub centers (axis +X, no extra rotation)
    full_parts = list(body_parts)
    for sx in (1, -1):
        for sy in (1, -1):
            full_parts += transform_parts(prop_parts, (HUB_X, sx * HUB_Y, sy * HUB_Z))
    full_groups = combine_by_material(full_parts)
    export_model(full_groups, os.path.join(OUT_DIR, "blackbird_full"))

    for name, groups in (("body", body_groups), ("prop", prop_groups), ("full", full_groups)):
        nv = sum(len(m.vertices) for m in groups.values())
        nf = sum(len(m.faces) for m in groups.values())
        mins = np.min(np.vstack([m.vertices for m in groups.values()]), axis=0)
        maxs = np.max(np.vstack([m.vertices for m in groups.values()]), axis=0)
        print(name, 'verts', nv, 'faces', nf,
              'bounds', np.round(mins, 3).tolist(), np.round(maxs, 3).tolist())


if __name__ == "__main__":
    build_and_export()
