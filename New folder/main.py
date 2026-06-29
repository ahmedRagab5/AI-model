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
from collections import Counter
from typing import List , Annotated

app = FastAPI()

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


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
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])


model = mobilenet_v2()

model.classifier[1] = nn.Linear(
    model.last_channel,
    len(class_names)
)

model.load_state_dict(
    torch.load(
        "tomato_model.h5",
        map_location=device
    )
)

model.to(device)

model.eval()

print("✅ Model Loaded")


def predict(img):

    x = transform(img)

    x = x.unsqueeze(0)

    x = x.to(device)

    with torch.no_grad():

        out = model(x)

        probs = F.softmax(
            out,
            dim=1
        )

        conf, pred = torch.max(
            probs,
            1
        )

    return (
        class_names[
            pred.item()
        ],

        round(
            conf.item()*100,
            2
        )
    )


def severity(img):

    img = np.array(img)

    hsv = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2HSV
    )

    leaf = cv2.inRange(
        hsv,
        (25,20,20),
        (95,255,255)
    )

    disease = cv2.inRange(
        hsv,
        (0,40,20),
        (50,255,220)
    )

    disease = cv2.bitwise_and(
        disease,
        disease,
        mask=leaf
    )

    leaf_area = np.sum(
        leaf>0
    )

    if leaf_area == 0:
        return 0

    disease_area = np.sum(
        disease>0
    )

    return round(
        disease_area
        /
        leaf_area
        *
        100,
        2
    )


@app.post("/compare")

async def compare(
    old_image: UploadFile = File(...),
    new_image: UploadFile = File(...)
):

    old = Image.open(
        io.BytesIO(
            await old_image.read()
        )
    ).convert("RGB")

    new = Image.open(
        io.BytesIO(
            await new_image.read()
        )
    ).convert("RGB")

    disease1, conf1 = predict(old)
    disease2, conf2 = predict(new)

    if disease1 != disease2:

        return {

            "message":
            "different disease",

            "old":
            disease1,

            "new":
            disease2
        }

    old_percent = severity(old)

    new_percent = severity(new)

    status = (
        "improved"
        if new_percent < old_percent
        else "worse"
    )

    return {

        "disease":
        disease1,

        "old_percent":
        old_percent,

        "new_percent":
        new_percent,

        "status":
        status,

        "confidence_old":
        conf1,

        "confidence_new":
        conf2
    }



@app.post("/predict")

async def predict_one(
    image: UploadFile = File(...)
):

    img = Image.open(
        io.BytesIO(
            await image.read()
        )
    ).convert("RGB")

    disease, confidence = predict(img)

    percent = severity(img)

    return {

        "disease":
        disease,

        "confidence":
        confidence,

        "disease_percent":
        percent
    }







@app.post("/predict-tree")
async def predict_tree(
    images: List[UploadFile] = File(...)
):

    results = []

    diseases = []

    severities = []

    confidences = []

    for file in images:

        content = await file.read()

        img = Image.open(
            io.BytesIO(content)
        ).convert("RGB")

        disease, confidence = predict(img)

        disease_percent = severity(img)

        results.append({

            "image_name":
            file.filename,

            "disease":
            disease,

            "confidence":
            confidence,

            "severity":
            disease_percent
        })

        diseases.append(
            disease
        )

        severities.append(
            disease_percent
        )

        confidences.append(
            confidence
        )

    average_severity = round(

        sum(severities)

        /

        len(severities),

        2
    )

    average_confidence = round(

        sum(confidences)

        /

        len(confidences),

        2
    )

    common_disease = Counter(

        diseases

    ).most_common(1)[0][0]

    infected = sum(

        1

        for x in severities

        if x > 5
    )

    infected_ratio = round(

        infected

        /

        len(images)

        *

        100,

        2
    )

    if infected_ratio < 20:

        status = "Recovered"

    elif infected_ratio < 50:

        status = "Improving"

    else:

        status = "Still Infected"

    return {

        "tree_disease":
        common_disease,

        "average_severity":
        average_severity,

        "average_confidence":
        average_confidence,

        "infected_leaves":
        infected,

        "total_leaves":
        len(images),

        "infected_ratio":
        infected_ratio,

        "tree_status":
        status,

        "details":
        results
    }

