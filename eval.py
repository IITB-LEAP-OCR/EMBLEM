import os
import json
import tqdm
from infer import infer, load_model
from typing import List, Tuple
from glob import glob

def calculate_metrics(true_boxes, predicted_boxes, iou_threshold=0.5):
    TP, FP, FN = 0, 0, 0

    for pred_box in predicted_boxes:
        max_iou = 0
        for true_box in true_boxes:
            xA = max(pred_box[0], true_box[0])
            yA = max(pred_box[1], true_box[1])
            xB = min(pred_box[2], true_box[2])
            yB = min(pred_box[3], true_box[3])

            interArea = max(0, xB - xA) * max(0, yB - yA)
            boxAArea = (pred_box[2] - pred_box[0]) * (pred_box[3] - pred_box[1])
            boxBArea = (true_box[2] - true_box[0]) * (true_box[3] - true_box[1])
            unionArea = boxAArea + boxBArea - interArea

            iou = interArea / unionArea if unionArea != 0 else 0

            if iou > max_iou:
                max_iou = iou

        if max_iou >= iou_threshold:
            TP += 1
        else:
            FP += 1

    FN = len(true_boxes) - TP
    FN = max(FN, 0)

    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0

    return precision, recall

def get_img_id_from_annots(image_annots, img_path):
    file_name = os.path.basename(img_path)
    for img in image_annots["images"]:
        if img["file_name"] == file_name:
            return img["id"]
    return None

def get_table_annots_from_id(annots, img_id):
    bboxes = []
    for annot in annots["annotations"]:
        if annot["image_id"] == img_id:
            x, y, w, h = annot["bbox"]
            bboxes.append((x, y, x + w, y + h))
    return bboxes

def evaluate(model_name: str, tuning_type: str, dataset_dir: str, mode: str, iou = 0.5):
    # Load annotations
    print(model_name)
    print(tuning_type)
    print(iou)
    print()
    dataset_path = dataset_dir + '/' + mode
    annot_path = os.path.join(dataset_path, "annotations.json")
    with open(annot_path, "r") as f:
        annots = json.load(f)

    image_list = sorted(glob(os.path.join(dataset_path, "*.jpg")))
    P, R = 0.0, 0.0
    N = len(image_list)

    model, postprocessors = load_model(model_name, tuning_type)

    preds = {}

    for img_path in tqdm.tqdm(image_list):
        img_id = get_img_id_from_annots(annots, img_path)
        gt_bboxes = get_table_annots_from_id(annots, img_id)
        if not len(gt_bboxes):
            N = N - 1
            continue
        det_bboxes = infer(model, model_name, tuning_type, img_path, postprocessors)
        preds[img_path.split('/')[-1]] = det_bboxes
        with open("emblem-doclayout-preds.json", "w") as json_file:
            json.dump(preds, json_file, indent=4)
        p, r = calculate_metrics(gt_bboxes, det_bboxes, iou)
        P += p
        R += r

    pr = P / N
    rc = R / N
    f1 = 2 * pr * rc / (pr + rc) if (pr + rc) != 0 else 0

    print(f"Precision: {pr:.4f}")
    print(f"Recall:    {rc:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"Entries: {N}")


# Example usage
if __name__ == "__main__":
    evaluate(
        model_name="doclayout",
        tuning_type="emblem",
        dataset_dir="/home/dhruv/Projects/TD-Dataset/TEST-MANDALA",
        mode="raw",
        iou=0.5
    )
