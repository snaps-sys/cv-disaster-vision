"""
Split the pictures into data/splits/ train, validate, test
check all classes is exists, delete the DIST folder if exists, split it into (train 70%, validate 15%, test 15%) into DIST path.
"""
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "row"
DIST = ROOT / "data" / "splits"
SEED = 42

CLASSES = {
    "flood": "flood",
    "fires": "fires",
    "collapsed_structure": "collapsed_structure",
    "normal": "normal",
}

SPLIT_RATE = {
    "train" : 0.8,
    "test" : 0.2
}


SUFFIX = ".jpg"
photos_per_class = {
    "flood": [],
    "fires": [],
    "collapsed_structure": [],
    "normal": [],
}

photos_for_each_split = {
    "train" : [],
    "test" : [],
}

def store_sorted_photos(path: Path):
    return sorted([f for f in path.iterdir()])

def split_chunk_index(list: list, rat:dict):
    """returning the last index of training set, and the first index of test set which is the last index for validate set""" 
    length = len(list)
    training_index = length * rat["train"]


    return int(training_index)

# split
#      |_train
#            |_fires
#            |_flood ...
#      |_test
#               |_fires
#               |_flood

def write_the_files(set: str ):
    total = 0
    for c, photos in photos_per_class.items():
        train_last_index = split_chunk_index(photos, SPLIT_RATE)
        photos_for_each_split["train"] = photos[:train_last_index]
        photos_for_each_split["test"] = photos[train_last_index:]

        dirpath_train = (DIST /set / c)
        dirpath_train.mkdir(parents=True) 
        for fname in photos_for_each_split[set]:
            shutil.copy(SOURCE / c/ fname, dirpath_train)
        total += len(photos_for_each_split[set])
    return total




def main(): 
    # make sure the classes exist in data/row
    child = [d.name for d in SOURCE.iterdir()]
    for val in CLASSES.values():
        if val not in child:
            raise FileNotFoundError(f"class {val} not Found ")
    
    # sort photos and store it inn 
    for c in CLASSES.values():
        photos_per_class[c] = store_sorted_photos(SOURCE / c,)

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

    # split the data into chunks .
    
    # for c, photos in photos_per_class.items():
    #     train_last_index, test_last_index = split_chunk_index(photos, SPLIT_RATE)
    #     training_set = photos[:train_last_index]
    #     testing_set = photos[train_last_index:test_last_index]
    #     validate_set = photos[test_last_index:]

    #     total += len(photos)

    #     dirpath_train = (DIST / c / "train")
    #     dirpath_train.mkdir(parents=True) 
    #     for fname in training_set:
    #         shutil.copy(SOURCE / c/ fname, dirpath_train)

    #     dirpath_test = (DIST / c / "test")
    #     dirpath_test.mkdir(parents=True)
    #     for fname in testing_set:
    #         shutil.copy(SOURCE / c/ fname, dirpath_test)
        
    #     dirpath_validate = (DIST / c / "validate")
    #     dirpath_validate.mkdir(parents=True)
    #     for fname in validate_set:
    #         shutil.copy(SOURCE / c/ fname, dirpath_validate)

    for s in SPLIT_RATE:
        total += write_the_files(s)


        
    print(total)
    # done 
        




if __name__ == "__main__":
    main()
