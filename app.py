import json
import torch
import torch.nn.functional as F
import gradio as gr

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ==========================================
# Device
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

# ==========================================
# Load Model
# ==========================================

MODEL_PATH = "./saved_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.to(device)

model.eval()

# ==========================================
# Load Labels
# ==========================================

with open(
    "./saved_model/label_mapping.json",
    "r"
) as file:

    label_info = json.load(file)

label_to_id = label_info["label_to_id"]

id_to_label = label_info["id_to_label"]

# ==========================================
# Prediction Function
# ==========================================

def predict(text):

    encoding = tokenizer(

        text,

        truncation=True,

        padding=True,

        max_length=512,

        return_tensors="pt"

    )

    input_ids = encoding["input_ids"].to(device)

    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():

        outputs = model(

            input_ids=input_ids,

            attention_mask=attention_mask

        )

    logits = outputs.logits

    probabilities = F.softmax(

        logits,

        dim=1

    )

    confidence, prediction = torch.max(

        probabilities,

        dim=1

    )

    predicted_label = id_to_label[
        str(prediction.item())
    ]

    confidence = round(
        confidence.item()*100,
        2
    )

    probability_table = {}

    for i, prob in enumerate(probabilities.squeeze()):

        probability_table[
            id_to_label[str(i)]
        ] = float(prob)

    return predicted_label, confidence, probability_table

# ==========================================
# Gradio Function
# ==========================================

def classify(text):

    label, confidence, probs = predict(text)

    return (

        label,

        f"{confidence}%",

        probs

    )

# ==========================================
# Interface
# ==========================================

demo = gr.Interface(

    fn=classify,

    inputs=gr.Textbox(

        lines=8,

        placeholder="Enter text here..."

    ),

    outputs=[

        gr.Textbox(label="Predicted Class"),

        gr.Textbox(label="Confidence"),

        gr.Label(label="Class Probabilities")

    ],

    title="MentalBERT Suicide Severity Detection",

    description="""
MentalBERT Fine-Tuned on Suicide Severity Dataset

Classes:
• Attempt
• Behavior
• Ideation
• Indicator
• Supportive
"""

)

demo.launch()