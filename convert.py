import os
import numpy as np
from plyfile import PlyData
import pickle

# -------- MODIFY THIS --------
INPUT_DIR = "plydataset"       # folder containing your .ply files
OUTPUT_DIR = "data"           # RandLA-Net expected folder
# -----------------------------


def read_ply(path):
    ply = PlyData.read(path)
    data = ply["vertex"].data

    xyz = np.vstack([data["x"], data["y"], data["z"]]).T
    rgb = np.vstack([data["red"], data["green"], data["blue"]]).T
    intensity = np.array(data["scalar_Intensity"]).reshape(-1, 1)
    labels = np.array(data["scalar_Classification"]).reshape(-1, 1)

    # pc.pickle format → Nx7: xyz RGB label (intensity removed)
    pc = np.hstack([xyz, rgb, labels])

    return pc, np.unique(labels).tolist()


def convert_all():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith(".ply")]

    print(f"Found {len(files)} PLY files.\n")

    for idx, file in enumerate(files):
        ply_path = os.path.join(INPUT_DIR, file)
        print(f"[{idx+1}/{len(files)}] Processing:", file)

        pc, label_list = read_ply(ply_path)

        # define ID from filename or idx
        pc_id = idx + 1
        pc_dir = os.path.join(OUTPUT_DIR, f"pc_id={pc_id}")
        os.makedirs(os.path.join(pc_dir, "metadata"), exist_ok=True)

        # Save pc.pickle
        with open(os.path.join(pc_dir, "pc.pickle"), "wb") as f:
            pickle.dump(pc.astype(np.float32), f)

        # Save metadata
        metadata = {
            "pc_id": pc_id,
            "labels": sorted(list(set([float(x) for x in label_list]))),
            "name": file
        }

        with open(os.path.join(pc_dir, "metadata", "metadata.pickle"), "wb") as f:
            pickle.dump(metadata, f)

        print(f"Saved → {pc_dir}")

    print("\nConversion completed successfully!")


if __name__ == "__main__":
    convert_all()
