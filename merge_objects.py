from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement

knife = Path("outputs/knife_17f/recon/camera")
arm = Path("outputs/arm_16f/recon/camera")

out = Path("outputs/merged_17f/camera")
out.mkdir(parents=True, exist_ok=True)

for t in range(17):
    k = PlyData.read(knife / f"{t:04d}.ply")
    vertices = [k["vertex"].data]

    if t >= 1:
        a = PlyData.read(arm / f"{t-1:04d}.ply")
        vertices.append(a["vertex"].data)

    merged = np.concatenate(vertices)

    PlyData([
        PlyElement.describe(merged, "vertex")
    ]).write(out / f"{t:04d}.ply")

    print(f"Frame {t:04d}: {len(merged)} Gaussians")

print("Done:", out)
