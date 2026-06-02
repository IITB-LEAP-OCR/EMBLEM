import torch
import numpy as np
import torchvision
from PIL import Image
from transformers import DetrFeatureExtractor, TableTransformerForObjectDetection
import torchvision.transforms as T
from doclayout_yolo import YOLOv10
from config import YOLO_MODELS, DOCLAYOUT_MODELS, TATR_MODELS
from tatr import load_finetuned_tatr_model


CNF_THRESHOLD = 0.75
NMS_THRESHOLD = 0.1

# ---- YOLO Inference ----
def get_yolo_model(tuning):
    path = YOLO_MODELS[tuning]
    model = torch.hub.load('ultralytics/yolov5', 'custom', path=path, device='cpu', force_reload=False)
    model.conf = CNF_THRESHOLD
    model.iou = NMS_THRESHOLD
    return model, None

def get_yolo_preds(model, img_path):
    result = model(img_path)
    res = []
    for r in result.xyxy[0].numpy().astype(np.int32):
        res.append(r[:4].tolist())
    return res

# ---- DocLayout Inference ----
def get_doclayout_model(tuning):
    path = DOCLAYOUT_MODELS[tuning]
    model = YOLOv10(path)
    return model, None

def get_doclayout_preds(model, tuning, image_path, device='cpu'):
    classes_to_search = [5]
    size = 1024
    if tuning == 'emblem' or tuning == "ftn":
        classes_to_search = [0]
        size = 640
    
    det_res = model.predict(
        image_path,
        imgsz=size,
        conf=CNF_THRESHOLD,
        device=device,
        iou=NMS_THRESHOLD,
        save=False,
        classes=classes_to_search,
        verbose=False)
    dets = []
    thresh = CNF_THRESHOLD
    for entry in det_res:
        bboxes = entry.boxes.xyxy
        conf = entry.boxes.conf
        keep = torchvision.ops.nms(bboxes, conf, iou_threshold=NMS_THRESHOLD)
        bboxes = bboxes[keep].cpu().numpy()
        conf = conf[keep].cpu().numpy()
        for i in range(len(bboxes)):
            box = bboxes[i]
            if conf[i] > thresh:
                dets.append([int(box[0]), int(box[1]), int(box[2]), int(box[3])])
    return dets

# ---- TATR Inference ----
def preprocess_image(img_path):
    image = Image.open(img_path).convert("RGB")
    return image

def preprocess_image_finetuned_tatr(image_path):
    image = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.Resize(800),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return image, transform(image)

def get_tatr_model(tuning):
    model_name = TATR_MODELS['ptn']
    model = None
    postprocessors = None
    if tuning == 'ftn' or tuning == 'emblem':
        model, postprocessors = load_finetuned_tatr_model(TATR_MODELS[tuning])
    else:
        model = TableTransformerForObjectDetection.from_pretrained(model_name)
    return model, postprocessors

def get_tatr_preds(model, img_path, threshold=CNF_THRESHOLD):
    feature_extractor = DetrFeatureExtractor()
    image = preprocess_image(img_path)
    encoding = feature_extractor(image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**encoding)
    width, height = image.size
    results = feature_extractor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=[(height, width)]
    )[0]
    boxes = results['boxes']
    scores = results['scores']
    keep = torchvision.ops.nms(boxes, scores, iou_threshold=NMS_THRESHOLD)
    final_boxes = boxes[keep].cpu().numpy()
    dets = [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in final_boxes]
    return dets

def get_tatr_finetuned_preds(model, img_path, postprocessors, threshold=CNF_THRESHOLD, iou_threshold=NMS_THRESHOLD):
    raw_img, img_tensor = preprocess_image_finetuned_tatr(img_path)
    w, h = raw_img.size
    img_tensor = img_tensor.unsqueeze(0).to(next(model.parameters()).device)

    # Inference
    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor)

    # Post-process
    target_size = torch.tensor([[h, w]], device=img_tensor.device)
    results = postprocessors["bbox"](outputs, target_sizes=target_size)[0]

    boxes = results["boxes"]
    scores = results["scores"]

    # Confidence threshold
    keep = scores > threshold
    boxes = boxes[keep]
    scores = scores[keep]

    # NMS
    nms_keep = torchvision.ops.nms(boxes, scores, iou_threshold)
    final_boxes = boxes[nms_keep].cpu().numpy()

    return [[int(x1), int(y1), int(x2), int(y2)] for x1, y1, x2, y2 in final_boxes]

# ---- Model Loader ----
def load_model(base_model, tuning):
    base_model = base_model.lower()
    tuning = tuning.lower()

    if base_model == 'yolo':
        return get_yolo_model(tuning)
    elif base_model == 'doclayout':
        return get_doclayout_model(tuning)
    elif base_model == 'tatr':
        return get_tatr_model(tuning)
    else:
        raise ValueError(f"Unsupported base_model '{base_model}'. Choose from 'yolo', 'doclayout', or 'tatr'.")

# ---- Unified Inference ----
def infer(model, base_model, tuning, img_path, postprocessors):
    base_model = base_model.lower()

    if base_model == 'yolo':
        return get_yolo_preds(model, img_path)
    elif base_model == 'doclayout':
        return get_doclayout_preds(model, tuning, img_path)
    elif base_model == 'tatr' and tuning == 'ptn':
        return get_tatr_preds(model, img_path)
    elif base_model == 'tatr' and tuning != 'ptn':
        return get_tatr_finetuned_preds(model, img_path, postprocessors)
    else:
        raise ValueError(f"Unsupported base_model '{base_model}'.")

# ---- Example usage ----
if __name__ == "__main__":
    base_model = 'doclayout'        # Options: 'yolo', 'doclayout', 'tatr'
    tuning = 'ftn'             # Options: 'ptn', 'ftn', 'emblem'
    img_path = '/home/dhruv/Projects/EMBLEM/sample/image.jpg'

    model, postprocessors = load_model(base_model, tuning)
    boxes = infer(model, base_model, tuning, img_path, postprocessors)
    print("Detected bounding boxes:", boxes)
