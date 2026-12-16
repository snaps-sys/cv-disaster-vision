"""
Split the pictures into data/splits/ train, test
check all classes is exists, delete the DIST folder if exists, split it into (train and validation 80%, 20% test) into DIST path.
"""


import csv
import random
import shutil
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw"
DIST = ROOT / "data" / "splits"
WEIGHTS_PATH = ROOT / "data"/ "photos_weights.csv"
SEED = 42

CLASSES = {
    "disaster": "disaster",
    "non-disaster": "non-disaster"
}

SPLIT_RATE = {
    "train" : 0.8,
    "test" : 0.2
}


photos_per_class = {
    "disaster": [],
    "non-disaster": [],
}

photos_for_each_split = {
    "train" : [],
    "test" : [],
}

def store_sorted_photos(path: Path):
    return sorted([f for f in path.iterdir()])

# check the photo if broken but it slow the script execution time much .
def drop_broken_photos(paths: list[Path]):
    valid = []
    for p in paths:
        try:
            with Image.open(p) as im:
                im.convert("RGB").load()
        except Exception:
            continue
        valid.append(p)
    return valid

def split_chunk_index(list: list, rat:dict):
    """returning the last index of training set, and the first index of test set which is the last index for validate set""" 
    length = len(list)
    training_index = length * rat["train"]


    return int(training_index)


def write_the_files(set: str ):
    total = 0
    for c, photos in photos_per_class.items():
        train_last_index = split_chunk_index(photos, SPLIT_RATE)
        photos_for_each_split["train"] = photos[:train_last_index]
        photos_for_each_split["test"] = photos[train_last_index:]

        dirpath_train = (DIST /set / c)
        dirpath_train.mkdir(parents=True, exist_ok=True) 
        for fname in photos_for_each_split[set]:
            shutil.copy(SOURCE / c/ fname, dirpath_train / f"{c}_{fname.name}")
        total += len(photos_for_each_split[set])
    return total

def export_weights_in_csv(total: int):
    with open(WEIGHTS_PATH, 'w', newline='') as csvfile:
        spamwriter = csv.writer(csvfile)
        spamwriter.writerow(['class', 'weight'])
        for c, p in photos_per_class.items():
            weight = total / (len(CLASSES) * len(p))
            spamwriter.writerow([c,weight])


def main(): 
    # make sure the classes exist in data/raw
    child = [d.name for d in SOURCE.iterdir()]
    for val in CLASSES.values():
        if val not in child:
            raise FileNotFoundError(f"class {val} not Found ")
    
    # sort photos and store it inn 
    for c in CLASSES.values():
        photos_per_class[c] = drop_broken_photos(store_sorted_photos(SOURCE / c,))

    # check if there is empty class 
    empty = [s for s, photos in photos_per_class.items() if not photos] # list of empty classes
    if empty:
        msg = ",".join(empty)
        raise ValueError(f"no photos in classes {msg}")

    # remove the DIST dir if exists .
    if  DIST.exists():
        shutil.rmtree(DIST)

    # shuffle the data .
    rnd = random
    rnd.seed(SEED)
    for c, l in photos_per_class.items():
        rnd.shuffle(l)

    total = 0

    for s in SPLIT_RATE:
        total += write_the_files(s)

    export_weights_in_csv(total)

    for c, photos in photos_per_class.items():
        print(f"class {c} had {len(photos)}")

    print(f"total photos = {total}")
    # done 
        

if __name__ == "__main__":
    main()
