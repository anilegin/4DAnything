from pathlib import Path
import json
import cv2
import numpy as np
from plyfile import PlyData, PlyElement

from anything4d.io.gaussians import load_gaussians
from anything4d.render.gaussians import (
    cat, layout_matrix, look_at, render, transform
)
from anything4d.render.videos import writer

KNIFE = Path("outputs/knife_17f")
ARM = Path("outputs/arm_16f")
OUT = Path("outputs/combined_17f")

FPS = 1
WIDTH = 720
MAX_SCENE_POINTS = 1_000_000
MASK_DILATE = 9
SCENE_SCALE = 0.0012

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "dynamic").mkdir(exist_ok=True)
(OUT / "videos").mkdir(exist_ok=True)

# --------------------------------------------------
# 1. Load shared VGGT-Omega scene geometry
# --------------------------------------------------

z = np.load(KNIFE / "precompute/scene.npz")

world = z["world_points"]
conf = z["conf"]
colors = z["colors"].astype(np.float32)
depth = z["depth"]
c2w = z["cam_c2w"].astype(np.float64)

knife_masks = z["object_mask"].astype(bool)

F, Hs, Ws = depth.shape

print("Scene frames:", F)
print("Scene resolution:", Hs, Ws)

# --------------------------------------------------
# 2. Construct union of dynamic masks
# --------------------------------------------------

arm_masks = np.zeros_like(knife_masks)

for t in range(1, F):
    path = ARM / "precompute/masks" / f"{t-1:04d}.png"

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(path)

    mask = cv2.resize(
        mask, (Ws, Hs),
        interpolation=cv2.INTER_NEAREST
    )

    arm_masks[t] = mask > 127

union_masks = knife_masks | arm_masks

np.savez_compressed(
    OUT / "dynamic_masks.npz",
    knife=knife_masks,
    arm=arm_masks,
    union=union_masks
)

print("Union masks generated.")

# --------------------------------------------------
# 3. Build static background
# --------------------------------------------------

xyz_list = []
rgb_list = []

for t in range(F):

    hole = cv2.dilate(
        union_masks[t].astype(np.uint8),
        np.ones((MASK_DILATE, MASK_DILATE), np.uint8)
    ) > 0

    finite_depth = depth[t][np.isfinite(depth[t])]

    dmax = np.percentile(finite_depth, 97)

    valid = (
        np.isfinite(world[t]).all(axis=-1)
        & (conf[t] >= 1.0)
        & (~hole)
        & (depth[t] > 1e-4)
        & (depth[t] <= dmax)
    )

    xyz_list.append(world[t][valid])
    rgb_list.append(colors[t][valid])

    print(
        f"Frame {t:02d}: "
        f"{valid.sum()} static points, "
        f"{union_masks[t].sum()} masked pixels"
    )

xyz = np.concatenate(xyz_list).astype(np.float64)
rgb = np.concatenate(rgb_list)

# Subsample background to limit rendering memory
rng = np.random.default_rng(42)

if len(xyz) > MAX_SCENE_POINTS:
    ids = rng.choice(
        len(xyz), MAX_SCENE_POINTS, replace=False
    )
    xyz, rgb = xyz[ids], rgb[ids]

# Save ordinary colored point cloud
vertices = np.empty(
    len(xyz),
    dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1")
    ]
)

vertices["x"], vertices["y"], vertices["z"] = xyz.T

rgb8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

vertices["red"], vertices["green"], vertices["blue"] = rgb8.T

PlyData([
    PlyElement.describe(vertices, "vertex")
]).write(str(OUT / "static_scene.ply"))

print("Static background saved:", len(xyz), "points")

# --------------------------------------------------
# 4. Use original renderer's scene normalization
# --------------------------------------------------

valid_depth = depth[np.isfinite(depth) & (depth > 0)]

k = 2.0 / float(np.median(valid_depth))

w2c0 = np.linalg.inv(c2w[0])

scene_xyz = (
    xyz @ w2c0[:3, :3].T + w2c0[:3, 3]
) * k

scene = {
    "xyz": scene_xyz,
    "scale": np.full((len(xyz), 3), SCENE_SCALE),
    "quat": np.tile([1., 0., 0., 0.], (len(xyz), 1)),
    "rgb": rgb,
    "opacity": np.full(len(xyz), 0.95)
}

# --------------------------------------------------
# 5. Load and place reconstructed dynamic objects
# --------------------------------------------------

knife_layout = json.load(
    open(KNIFE / "recon/layout.json")
)["layout"]

arm_layout = json.load(
    open(ARM / "recon/layout.json")
)["layout"]

def object_in_world(root, layout, local_t, global_t):

    g = load_gaussians(str(
        root / "recon/object" / f"{local_t:04d}.npz"
    ))

    # Object space -> camera space
    A, b, s = layout_matrix(layout[local_t])
    g = transform(g, A, b, s)

    # Camera space -> shared world space
    M = c2w[global_t]
    g = transform(g, M[:3, :3], M[:3, 3])

    return g

objects = []

for t in range(F):

    parts = [
        object_in_world(KNIFE, knife_layout, t, t)
    ]

    if t >= 1:
        parts.append(
            object_in_world(ARM, arm_layout, t-1, t)
        )

    merged = cat(parts)

    # Save activated world-space Gaussians
    np.savez_compressed(
        OUT / "dynamic" / f"{t:04d}.npz",
        **merged
    )

    # World space -> normalized frame-0 coordinates
    g = transform(
        merged,
        w2c0[:3, :3],
        w2c0[:3, 3]
    )

    g["xyz"] = g["xyz"] * k
    g["scale"] = g["scale"] * k

    objects.append(g)

    print(
        f"Frame {t:02d}: "
        f"{len(g['xyz'])} dynamic Gaussians"
    )

# --------------------------------------------------
# 6. Render complete scene at 1 FPS
# --------------------------------------------------

W = WIDTH
H = int(round(W * Hs / Ws / 2)) * 2

def camera_view(t):
    M = w2c0 @ c2w[t]
    M[:3, 3] *= k
    return np.linalg.inv(M)

def camera_intrinsics(t):
    K = z["intrinsics_px"][t].astype(np.float64).copy()
    K[0] *= W / Ws
    K[1] *= H / Hs
    return K

for mode in ["camera", "orbit"]:

    path = OUT / "videos" / f"combined_{mode}_1fps.mp4"

    w = writer(str(path), W, H, FPS)

    for t in range(F):

        view = camera_view(t)
        K = camera_intrinsics(t)

        if mode == "orbit":
            pivot = np.median(objects[t]["xyz"], axis=0)

            eye = np.linalg.inv(view)[:3, 3]

            v = eye - pivot

            ang = np.radians(30) * np.sin(
                2 * np.pi * t / max(F, 1)
            )

            ca, sa = np.cos(ang), np.sin(ang)

            v = np.array([
                ca*v[0] + sa*v[2],
                v[1],
                -sa*v[0] + ca*v[2]
            ])

            eye = pivot + v

            view = look_at(
                eye, pivot, np.array([0., -1., 0.])
            )

        combined = cat([scene, objects[t]])

        img = render(combined, view, K, W, H)

        w.send(np.ascontiguousarray(img))

        print(f"Rendering {mode}: {t+1}/{F}")

    w.close()

    print("Saved:", path)

print("Combined reconstruction complete.")
