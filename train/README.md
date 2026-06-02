# Table Detection Model Training

This repository provides instructions to train three different models for table detection using datasets curated on Roboflow.

## Training Datasets  
Download the training datasets from the following Roboflow links:

- Masked Dataset: https://app.roboflow.com/doc-annotations/train-td-masked/2  
- Raw Dataset: https://app.roboflow.com/doc-annotations/train-td-raw/3

Make sure to download the datasets in **YOLO format** or **YAML format**, depending on the model being trained.

---

## 1. Training YOLOv5

To train a YOLOv5 model:

- Download the dataset from Roboflow in **YOLO format** (with a `.yaml` file).
- Use the `train-yolo.py` script.

## 2. Training TATR (Table Transformer)

Microsoft’s Table Transformer (TATR) is recommended for structure-aware table detection.

- Follow the official setup guide at:  
  https://github.com/microsoft/table-transformer

- You can use either the masked or raw dataset linked above.

- After training, save the `.pth` checkpoint.

> The `infer.py` script in this repository handles inference using the trained `.pth` file.


## 3. Training DocLayout

To train a DocLayout model:

- Download the dataset from Roboflow in **YOLO format**.
- Use the `train-doclayout.py` script.
