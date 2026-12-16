# cv-disaster-vision

role: binary classification (disaster, non-disaster) *after disscus*

charter: <https://github.com/Penguins-dev/agenda/tree/main/docs/charter>
rules: GOVERNANCE.md G-01 through G-21

## Overview

This project trains a small image classifier. It looks at a photo and decides if it shows a disaster or not (two classes: `disaster` and `non-disaster`). It starts from a pre-trained MobileNetV3 model, so training is quick. You put your photos in `data/row/`, split them into train and test sets, train the model, and then check how well it work.

## run

### For First run

but you data in this directory form `data/row/ (classes)`

**run :** `uv run scripts/split_dataset.py` 

### run training

to run the training loop use `uv run train`

### evaluation

to run the evaluation use `uv run evaluate`

if you need to test a image classifier use `uv run main.py "<image_path>"`
