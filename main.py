from fastapi import FastAPI, UploadFile, File
from PIL import Image
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v2
import torch
import torch.nn as nn
import torch.nn.functional as F
import io
import cv2
import numpy as np
import time
from collections import Counter
from typing import List, Annotated

app = FastAPI()

torch.set_grad_enabled(False)
torch.set_num_threads(1)

device = "cpu"

class_names = [
    'Bacterial_spot',
    'Early_blight',
    'Late_blight',
    'Leaf_Mold',
    'Septoria_leaf_spot',
    'Spider_mites Two-spotted_spider_mite',
    'Target_Spot',
    'Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato_mosaic_virus',
    'healthy',
    'powdery_mildew'
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

model = mobilenet_v2()
model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
model.load_state_dict(torch.load("tomato_model.h5", map_location="cpu"))
model.to(device)
model.eval()

print("✅ Model Loaded")


dummy = torch.randn(1, 3, 224, 224)

with torch.inference_mode():
    model(dummy)

print("🔥 Warmup Done")


# def predict(img):
#     x = transform(img).unsqueeze(0).to(device)
#     with torch.no_grad():
#         out = model(x)
#         probs = F.softmax(out, dim=1)
#         conf, pred = torch.max(probs, 1)
#     return class_names[pred.item()], round(conf.item() * 100, 2)

def predict(img):

    img = img.resize((224, 224))

    x = transform(img).unsqueeze(0)

    with torch.inference_mode():
        out = model(x)

    probs = F.softmax(out, dim=1)

    conf, pred = torch.max(probs, 1)

    return (
        class_names[pred.item()],
        round(conf.item()*100,2)
    )


def severity(img):

    img = img.resize((224,224))

    img = np.array(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    leaf = cv2.inRange(hsv, (25, 20, 20), (95, 255, 255))
    disease = cv2.inRange(hsv, (0, 40, 20), (50, 255, 220))
    disease = cv2.bitwise_and(disease, disease, mask=leaf)
    leaf_area = np.sum(leaf > 0)
    if leaf_area == 0:
        return 0
    return round(np.sum(disease > 0) / leaf_area * 100, 2)


# ─────────────────────────────────────────────────────────────
# Endpoint جديد: تحليل مجموعة صور لنفس الشجرة
# ─────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status": "running",
        "model": "loaded"
    }



@app.post("/analyze_tree")
async def analyze_tree(
    images: List[UploadFile] = File(...)
):
    if not images:
        return {"error": "ارسل صورة واحدة على الأقل"}

    results = []

    for img_file in images:
        img = Image.open(io.BytesIO(await img_file.read())).convert("RGB")
        disease, conf = predict(img)
        sev = severity(img)
        results.append({
            "filename": img_file.filename,
            "disease": disease,
            "confidence": conf,
            "severity_percent": sev
        })

    # ── إجماليات ──────────────────────────────────────────────

    total = len(results)

    # عدد الصور المريضة والصحية
    diseased = [r for r in results if r["disease"] != "healthy"]
    healthy  = [r for r in results if r["disease"] == "healthy"]

    diseased_count = len(diseased)
    healthy_count  = len(healthy)

    # أكثر مرض متكرر (بين الصور المريضة بس)
    if diseased:
        disease_counter = Counter(r["disease"] for r in diseased)
        main_disease, main_disease_count = disease_counter.most_common(1)[0]
        all_diseases = dict(disease_counter)
    else:
        main_disease       = None
        main_disease_count = 0
        all_diseases       = {}

    # متوسط نسبة الإصابة على كل الصور
    avg_severity = round(sum(r["severity_percent"] for r in results) / total, 2)

    # متوسط نسبة الإصابة على الصور المريضة فقط
    avg_severity_diseased = (
        round(sum(r["severity_percent"] for r in diseased) / diseased_count, 2)
        if diseased_count > 0 else 0
    )

    # الحكم العام على الشجرة
    infection_ratio = diseased_count / total

    if infection_ratio == 0:
        tree_status = "healthy"
        tree_status_ar = "الشجرة سليمة ✅"
    elif infection_ratio <= 0.25:
        tree_status = "slightly_infected"
        tree_status_ar = "إصابة خفيفة 🟡"
    elif infection_ratio <= 0.60:
        tree_status = "moderately_infected"
        tree_status_ar = "إصابة متوسطة 🟠"
    else:
        tree_status = "heavily_infected"
        tree_status_ar = "إصابة شديدة 🔴"

    return {

        # ── الحكم الإجمالي ──
        "tree_status":        tree_status,
        "tree_status_ar":     tree_status_ar,
        "is_infected":        diseased_count > 0,

        # ── إحصائيات الصور ──
        "total_images":       total,
        "diseased_images":    diseased_count,
        "healthy_images":     healthy_count,
        "infection_ratio":    round(infection_ratio * 100, 2),   # %

        # ── المرض الرئيسي ──
        "main_disease":       main_disease,
        "main_disease_count": main_disease_count,
        "all_diseases_found": all_diseases,

        # ── نسبة الإصابة ──
        "avg_severity_all_images":      avg_severity,           # % متوسط على كل الصور
        "avg_severity_diseased_only":   avg_severity_diseased,  # % متوسط على المريضة فقط

        # ── تفاصيل كل صورة ──
        "per_image_details": results
    }


# ─────────────────────────────────────────────────────────────
# Endpoints الأصلية (زي ما هي)
# ─────────────────────────────────────────────────────────────
@app.post("/compare")
async def compare(
    old_image: UploadFile = File(...),
    new_image: UploadFile = File(...)
):
    old = Image.open(io.BytesIO(await old_image.read())).convert("RGB")
    new = Image.open(io.BytesIO(await new_image.read())).convert("RGB")

    disease1, conf1 = predict(old)
    disease2, conf2 = predict(new)

    if disease1 != disease2:
        return {"message": "different disease", "old": disease1, "new": disease2}

    old_percent = severity(old)
    new_percent = severity(new)
    status = "improved" if new_percent < old_percent else "worse"

    return {
        "disease": disease1,
        "old_percent": old_percent,
        "new_percent": new_percent,
        "status": status,
        "confidence_old": conf1,
        "confidence_new": conf2
    }


@app.post("/predict")
async def predict_one(image: UploadFile = File(...)):
    start = time.time()
    img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    disease, confidence = predict(img)
    percent = severity(img)
    print(
        "time:",
        round(
            time.time()-start,
            2
        )
    )
    return {"disease": disease, "confidence": confidence, "disease_percent": percent}
