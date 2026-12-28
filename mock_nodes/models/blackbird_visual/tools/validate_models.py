import os, glob, xml.etree.ElementTree as ET
import numpy as np
import trimesh

d = r'E:\DeepSeekWorkspace\模型文件\blackbird_2026-12-25'
for p in sorted(glob.glob(os.path.join(d, '*'))):
    if p.endswith(('.dae', '.obj')):
        try:
            sc = trimesh.load(p, force='scene')
            geoms = sc.geometry
            nv = sum(len(g.vertices) for g in geoms.values())
            nf = sum(len(g.faces) for g in geoms.values())
            bounds = sc.bounds
            print(os.path.basename(p), 'geoms', len(geoms), 'verts', nv, 'faces', nf, 'bounds', np.round(bounds, 3).tolist())
        except Exception as e:
            print(os.path.basename(p), 'ERR', type(e).__name__, str(e)[:300])
    elif p.endswith('.dae'):
        pass
for p in sorted(glob.glob(os.path.join(d, '*.dae'))):
    try:
        ET.parse(p); print('xml ok', os.path.basename(p))
    except Exception as e:
        print('xml ERR', os.path.basename(p), e)
