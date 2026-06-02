# EMBLEM
Enhancing Multilingual Table Detection through Masking

EMBLEM is a framework for evaluating the impact of a novel masking strategy on multilingual table detection across multiple models and document layouts. This repository supports inference and evaluation using three models: YOLO, TATR, and DocLayout.

---

### Step 1: Install Dependencies

Install the required packages using:

```bash
pip install -r requirements.txt
```
### Step 2: Downloading Models

- Download the pretrained models from the **Releases** section of this repository.
- Save them locally on your machine.
- Update the paths in the `config.py` file to point to these models correctly. This includes paths for all 8 models.

> **Note:** The TATR pretrained model does **not** need to be downloaded manually — it is automatically fetched from Hugging Face during inference or training.

---

### Step 3: Run Inference

To run inference, use the `infer.py` script:

```bash
python3 infer.py
```

### Step 4: Run Evaluation

To evaluate any of the supported models on a test dataset, use the `eval.py` script:

```bash
python3 eval.py
```

### Model Nomenclature

Each of the following models can be used in three tuning configurations:

#### Models Supported:
- YOLOv5 (yolo)
- Table Transformer (tatr)
- DocLayout

#### Tuning Types:
- `ptn` — Pretrained (off-the-shelf model without any finetuning)
- `ftn` — Finetuned on raw/original training images
- `emblem` — Finetuned on masked training images (EMBLEM masking strategy)

#### Inference Modes:
- `raw` — Use the original, unmasked document images (**recommended**)
- `masked` — Use masked document images (used for ablation studies)