# cv-disaster-vision

role: binary classification (disaster = 0, non-disaster = 1) *after discussion*

charter: <https://github.com/Penguins-dev/agenda/tree/main/docs/charter>
rules: GOVERNANCE.md G-01 through G-21

## Overview

This project trains a small image classifier. It looks at a photo and decides if it shows a disaster or not (two classes: `disaster` and `non-disaster`). It starts from a pre-trained MobileNetV3 model, so training is quick. You put your photos in `data/raw/`, split them into train and test sets, train the model, and then check how well it works.

## run

### For First run

put your data in this directory in the form `data/raw/<class>/`

**run :** `uv run scripts/split_dataset.py`

### run training

to run the training loop use `uv run train`

### evaluation

to run the evaluation use `uv run evaluate`

if you need to test an image classifier use `uv run main.py "<image_path>"`

### run the model cut point profile

to run the profile cutter use `uv run profile`
you can use flags `--warmups, --runs, --output`
to change the warmups number and runs number, and output Path

### cut.csv file headers

k,t_first_ms,t_second_ms,t_total_ms,d_bytes

### 
