from model.testing import segment_randlanet
from model.hyperparameters import hyp
from model.dataset import RandlanetDataset
from model.training import train_randlanet_model
import os
import pickle

# media/gabri/ext_ssd/nomoko
# train_set = RandlanetDataset(["/media/gabri/ext_ssd/nomoko/datasets/full_pc/pc_id=39/"], **hyp)
train = [
"data/pc_id=3/",
"data/pc_id=7/",
"data/pc_id=8/",
"data/pc_id=9/",
"data/pc_id=12/",
"data/pc_id=13/",
"data/pc_id=14/",
"data/pc_id=16/",
"data/pc_id=17/",
"data/pc_id=18/",
"data/pc_id=19/",
"data/pc_id=20/",
"data/pc_id=21/",
"data/pc_id=23/",
"data/pc_id=24/",
"data/pc_id=25/",
"data/pc_id=26/",
"data/pc_id=27/"
]

# Auto-detect number of classes across all training dataset metadata,
# pick the PC with the largest label set as the first PC, and
# update its metadata to contain the union of all labels so other PCs are subsets.
label_sets = {}
for p in train:
    meta_path = os.path.join(p, "metadata", "metadata.pickle")
    try:
        with open(meta_path, "rb") as f:
            md = pickle.load(f)
        labels = md.get("labels") if isinstance(md, dict) else None
        if labels is None:
            print(f"No 'labels' in metadata of {p}; skipping")
            continue
        label_sets[p] = set(float(x) for x in labels)
    except Exception as e:
        print(f"Could not read metadata at {meta_path}: {e}; skipping")

if not label_sets:
    print("No metadata labels found for any training set; using hyp as-is.")
else:
    union = set().union(*label_sets.values())
    # choose PC with largest existing label set
    first_pc = max(label_sets.items(), key=lambda kv: len(kv[1]))[0]
    first_meta_path = os.path.join(first_pc, "metadata", "metadata.pickle")
    try:
        with open(first_meta_path, "rb") as f:
            md = pickle.load(f)
        md["labels"] = sorted([float(x) for x in union])
        with open(first_meta_path, "wb") as f:
            pickle.dump(md, f)
        # reorder train so chosen PC is first
        train = [first_pc] + [p for p in train if p != first_pc]
        hyp['num_classes'] = len(union)
        print(f"Set first training PC to {first_pc} and updated its metadata labels to union ({hyp['num_classes']} classes).")
    except Exception as e:
        # fallback: use labels of the largest PC without modifying files
        hyp['num_classes'] = len(label_sets[first_pc])
        train = [first_pc] + [p for p in train if p != first_pc]
        print(f"Failed to update metadata for {first_pc}: {e}. Using its labels ({hyp['num_classes']} classes).")

test = ["data/pc_id=1/", "data/pc_id=5/", "data/pc_id=11/", "data/pc_id=10/"]

val = ["data/pc_id=4/", "data/pc_id=22/", "data/pc_id=15/", "data/pc_id=6/"]

# Ensure the test/val datasets use a PC with the full label set first
if 'first_pc' in locals() and first_pc is not None:
    if test[0] != first_pc:
        # place first_pc at front of test list (avoid duplicates)
        test = [first_pc] + [p for p in test if p != first_pc]
        print(f"Prepended {first_pc} to test set to match hyp['num_classes'].")
    if val[0] != first_pc:
        val = [first_pc] + [p for p in val if p != first_pc]
        print(f"Prepended {first_pc} to val set to match hyp['num_classes'].")

train_randlanet_model(train_set_list =train,
                      test_set_list = test,
                      hyperpars=hyp,
                      use_mlflow=False,
                      num_workers=4,
                      model_name="repo_example")


# segment_randlanet("/data/saved_models/model_randlanet_all_pc_lr_sched/",
#                   f"/data/datasets/full_pc/pc_id=50/",
#                   hyp,
#                   8, segmentation_name=f'all_pc_50')
# import pickle
# import torch
# import glob
# from segmentation.deep_learning.randlanet.model.torch_model import RandlaNet
# from segmentation.deep_learning.randlanet.model.torch_dataset import RandlanetDataset
# from segmentation.deep_learning.randlanet.model.torch_sampler import (
#     RandlanetWeightedSampler,
# )
# from segmentation.utils.path_utils import MODEL_SAVES_PATH
# from torch.utils import data
# from segmentation.deep_learning.randlanet.model.asegmentation import (
#     segment,
#     store_results,
# )
# from segmentation.utils.k3d_utils import generate_k3d_plot, color_mapping, name_mapping


# model_name = "all_pc_lr_sched"
# pc_path = "/data/datasets/full_pc/pc_id=50/"
# pc_id = 50
# model_root_folder = MODEL_SAVES_PATH + f"model_randlanet_" f"{model_name}/"
# with open(f"{model_root_folder}output/metadata.pkl", "rb") as f:
#     metadata = pickle.load(f)
# mapping = metadata["label_mapping"]
# best_epoch = metadata["best_epoch"]

# path_to_model = glob.glob(f"{model_root_folder}checkpoints/{best_epoch}_*.pth")[0]
# print(f"Loading model checkpoint: {model_name}")
# inv_mapping = {mapping[l]: l for l in mapping}
# print(f"Label inverse mapping: {inv_mapping}")

# n_classes = len(mapping)
# print(f"Best epoch was {metadata['best_epoch']}")
# print("Setting up pytorch")
# use_cuda = torch.cuda.is_available()
# print(f"Use cuda: {use_cuda}")
# device = torch.device("cuda:1" if use_cuda else "cpu")


# test_params = {
#     "batch_size": hyp["val_batch_size"],
#     "shuffle": False,
#     "num_workers": 4
# }


# test_set = RandlanetDataset([pc_path], **hyp)
# test_sampler = RandlanetWeightedSampler(
#     test_set, hyp["val_batch_size"] * hyp["val_steps"]
# )

# test_loader = data.DataLoader(test_set, sampler=test_sampler, **test_params)
# model = RandlaNet(
#     n_layers=hyp["num_layers"], n_classes=hyp["num_classes"], d_out=hyp["d_out"]
# )

# if device=="cpu":
#     map_location = torch.device("cpu")
#     model.load_state_dict(torch.load(path_to_model, map_location=map_location))
# else:
#     model.load_state_dict(torch.load(path_to_model))
# model = model.to(device)

# # segment tiles, tile by tile, classifying samples in batches of chunk_size
# # sampling each single point
# xyz_tile, xyz_labels, xyz_probs, true_rgb, gt_labels = segment(
#     test_loader, model, device, inv_mapping, hyp, 150
# )
# store_results(
#     model_root_folder,
#     xyz_tile,
#     xyz_labels,
#     xyz_probs,
#     true_rgb,
#     gt_labels,
#     pc_path,
#     f"all_pc_{pc_id}"
# )
# mask_map = {}
# for label in mapping.values():
#     mask = xyz_labels == label
#     mask_map[label] = mask

# plot = generate_k3d_plot(xyz_tile, mask_map=mask_map, mask_color=color_mapping, name_map=name_mapping)
# snapshot = plot.get_snapshot(9)
# snap_path = f"{model_root_folder}output/segmentations/all_pc_{pc_id}/predictions.html"
# with open(snap_path, 'w') as fp:
#     fp.write(snapshot)
#     print(f"Snapshot save at    {snap_path}")

# plot = generate_k3d_plot(xyz_tile, rgb=true_rgb, mask_map=mask_map, name_map=name_mapping)
# snapshot = plot.get_snapshot(9)
# snap_path = f"{model_root_folder}output/segmentations/all_pc_{pc_id}/rgb.html"
# with open(snap_path, 'w') as fp:
#     fp.write(snapshot)
#     print(f"Snapshot save at    {snap_path}")

# print("Segmentation Done")
