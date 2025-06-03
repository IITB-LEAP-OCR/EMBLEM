import torch
import json
import types
from PIL import Image
from tatr.detr.models import build_model

# --- Load Args ---
def load_args(json_path):
    with open(json_path, "r") as f:
        cfg = json.load(f)
    return types.SimpleNamespace(**cfg)

def load_finetuned_tatr_model(model_path, device="cpu"):
    """
    Loads a DETR model from a fixed config file and a given checkpoint.

    Args:
        model_path (str): Path to the model checkpoint (.pth).
        device (str): Device to load the model on ('cpu' or 'cuda').

    Returns:
        model (torch.nn.Module): Loaded DETR model.
        postprocessors (dict): Dictionary of postprocessors.
    """
    config_path = "tatr/detection_config.json"  # fixed location

    # Load config
    with open(config_path, "r") as f:
        cfg = json.load(f)
    args = types.SimpleNamespace(**cfg)
    args.device = device
    device = torch.device(device)

    # Build and load model
    model, _, postprocessors = build_model(args)
    model.to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model_state_dict = model.state_dict()
    model_state_dict.update({
        k: v for k, v in checkpoint.items()
        if k in model_state_dict and model_state_dict[k].shape == v.shape
    })
    model.load_state_dict(model_state_dict, strict=True)
    model.eval()

    return model, postprocessors


# def infer_finetuned_tatr(model, postprocessors, image_path=None, threshold=0.75, device="cpu"):
#     """
#     Performs inference using a preloaded TATR model on a given image.

#     Args:
#         model (torch.nn.Module): Preloaded TATR model.
#         postprocessors (dict): Postprocessors returned by `build_model`.
#         image_path (str): Path to the image file.
#         threshold (float): Confidence threshold for bbox filtering.
#         device (str): Device to run inference on.

#     Returns:
#         List of bounding boxes (above threshold).
#     """
#     if image_path is None:
#         image_path = "/home/dhruv/Projects/EMBLEM/sample/image.jpg"

#     # --- Image Preprocessing ---
#     transform = T.Compose([
#         T.Resize(800),
#         T.ToTensor(),
#         T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
#     ])

#     image = Image.open(image_path).convert("RGB")
#     w, h = image.size
#     img_tensor = transform(image).unsqueeze(0).to(device)

#     # --- Inference ---
#     model.to(device)
#     model.eval()
#     with torch.no_grad():
#         outputs = model(img_tensor)
#         target_size = torch.tensor([[h, w]])
#         results = postprocessors["bbox"](outputs, target_sizes=target_size)[0]

#     # --- Filter by Threshold ---
#     boxes = results["boxes"]
#     scores = results["scores"]
#     bbox_list = boxes[scores > threshold].tolist()

#     print("Detected Bounding Boxes:")
#     print(bbox_list)

#     return bbox_list