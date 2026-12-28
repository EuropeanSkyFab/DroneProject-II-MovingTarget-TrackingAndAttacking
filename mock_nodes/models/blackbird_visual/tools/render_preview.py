# -*- coding: utf-8 -*-
"""Simple software renderer for previewing the generated Blackbird meshes."""
import os, math
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

D = r'E:\DeepSeekWorkspace\模型文件\blackbird_2026-12-25'
BG = (236, 240, 245)
COLORS = {
    'blackbird_carbon': np.array([0.10, 0.105, 0.12]),
    'blackbird_prop': np.array([0.045, 0.045, 0.055]),
    'blackbird_metal': np.array([0.28, 0.29, 0.32]),
}


def load_scene(path):
    sc = trimesh.load(path, force='scene')
    tris = []
    for name, g in sc.geometry.items():
        mat = None
        for k in COLORS:
            if k in name:
                mat = k
                break
        if mat is None:
            mat = 'blackbird_carbon'
        v = np.asarray(g.vertices)
        f = np.asarray(g.faces)
        fn = np.asarray(g.face_normals)
        tris.append((v, f, fn, COLORS[mat]))
    return tris


def camera_basis(cam_pos, target=(0, 0, 0.03), up=(0, 0, 1)):
    cam = np.asarray(cam_pos, float)
    tgt = np.asarray(target, float)
    up = np.asarray(up, float)
    fwd = tgt - cam; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0, 0])
    right /= np.linalg.norm(right)
    up2 = np.cross(right, fwd)
    return cam, right, up2, fwd


def render_panel(tris, size, cam_pos, target=(0, 0, 0.03), up=(0, 0, 1), zoom=1.0, bg=BG):
    W, H = size
    im = Image.new('RGB', (W, H), bg)
    dr = ImageDraw.Draw(im)
    cam, right, up2, fwd = camera_basis(cam_pos, target, up)
    light = -fwd + 0.55 * up2 + 0.25 * right
    light /= np.linalg.norm(light)
    project_all = []
    all_pts = []
    for v, f, fn, col in tris:
        all_pts.append(v)
    all_pts = np.vstack(all_pts)
    rel = all_pts - cam
    xs = rel @ right
    ys = rel @ up2
    cx0, cx1 = xs.min(), xs.max()
    cy0, cy1 = ys.min(), ys.max()
    pad = 40
    scale = min((W - 2 * pad) / max(cx1 - cx0, 1e-6), (H - 2 * pad) / max(cy1 - cy0, 1e-6)) * zoom
    ox = W / 2 - (cx0 + cx1) / 2 * scale
    oy = H / 2 + (cy0 + cy1) / 2 * scale

    for v, f, fn, col in tris:
        relv = v - cam
        px = relv @ right
        py = relv @ up2
        pz = relv @ fwd
        sx = px * scale + ox
        sy = -py * scale + oy
        for fi, tri in enumerate(f):
            n = fn[fi]
            # two-sided lighting, slight ambient
            shade = 0.32 + 0.68 * abs(float(n @ light))
            c = np.clip(col * shade * 1.35, 0, 1)
            rgb = tuple(int(255 * x) for x in c)
            pts = [(float(sx[tri[0]]), float(sy[tri[0]])),
                   (float(sx[tri[1]]), float(sy[tri[1]])),
                   (float(sx[tri[2]]), float(sy[tri[2]]))]
            depth = float(np.mean(relv[tri] @ fwd))
            project_all.append((depth, pts, rgb))
    project_all.sort(key=lambda x: x[0], reverse=True)
    for depth, pts, rgb in project_all:
        dr.polygon(pts, fill=rgb)
    return im


def label(im, text, xy=(20, 16), fill=(20, 25, 35)):
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype('arial.ttf', 22)
    except Exception:
        font = ImageFont.load_default()
    dr.text(xy, text, fill=fill, font=font)


def main():
    tris = load_scene(os.path.join(D, 'blackbird_full.dae'))
    panels = [
        ('3/4 front-left', (640, 520), (1.35, -1.25, 0.80), (0, 0, 0.04), (0, 0, 1), 1.0),
        ('side (+X right, +Z up)', (640, 520), (0.0, -2.2, 0.20), (0, 0, 0.04), (0, 0, 1), 1.0),
        ('top (+X right, +Y up)', (640, 520), (0.0, 0.0, 2.2), (0, 0, 0.04), (0, 1, 0), 1.0),
    ]
    ims = []
    for title, size, cam, tgt, up, zoom in panels:
        im = render_panel(tris, size, cam, tgt, up, zoom)
        label(im, title)
        ims.append(im)
    W = sum(i.width for i in ims)
    H = max(i.height for i in ims) + 44
    out = Image.new('RGB', (W, H), BG)
    x = 0
    for im in ims:
        out.paste(im, (x, 44))
        x += im.width
    dr = ImageDraw.Draw(out)
    dr.text((20, 10), 'Blackbird low-poly visual mesh (procedural preview; not high-fidelity / not textured)', fill=(20, 25, 35))
    out.save(os.path.join(D, 'blackbird_preview.png'))
    print('saved', os.path.join(D, 'blackbird_preview.png'))

    # prop-only preview
    tris2 = load_scene(os.path.join(D, 'blackbird_prop.dae'))
    im1 = render_panel(tris2, (560, 360), (0.55, -0.55, 0.65), (0, 0, 0.01), (0, 0, 1), 1.0)
    im2 = render_panel(tris2, (560, 360), (0.0, 0.0, 1.8), (0, 0, 0.01), (0, 1, 0), 1.0)
    label(im1, 'prop 3/4')
    label(im2, 'prop top (+Y up)')
    out2 = Image.new('RGB', (1120, 360), BG)
    out2.paste(im1, (0, 0)); out2.paste(im2, (560, 0))
    out2.save(os.path.join(D, 'blackbird_prop_preview.png'))
    print('saved prop preview')


if __name__ == '__main__':
    main()
