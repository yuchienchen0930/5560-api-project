import io
import os
import sys

# Make the project root importable so `model` is found no matter where uvicorn is started
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import helper_lib  # noqa: F401  (sets the OpenMP workaround before torch is imported)

import math
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from torchvision.utils import make_grid

from helper_lib.generator import generate_diffusion_images, generate_ebm_images, generate_images
from helper_lib.model import get_model
from model.cifar_data import CLASSES
from model.predict import predict_digit, predict_image

app = FastAPI(title="Image Classification and Generation API")


def load_weights(filename):
    return torch.load(os.path.join(PROJECT_ROOT, "model", filename), map_location="cpu")

# GAN generator trained on MNIST (Assignment 3)
gan = get_model("GAN")
gan.generator.load_state_dict(load_weights("gan_generator.pth"))
gan.generator.eval()

# Diffusion model and energy-based model trained on CIFAR-10 (Assignment 4)
diffusion = get_model("Diffusion")
diffusion.load_state_dict(load_weights("diffusion_cifar10.pth"))
diffusion.eval()

ebm = get_model("EBM")
ebm.model.load_state_dict(load_weights("ebm_cifar10.pth"))
ebm.model.eval()

def read_image(image_bytes: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(image_bytes))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")

def grid_png(images, scale=4):
    """Arrange images in [0, 1] on a square grid and return PNG bytes (upscaled so small images are visible)."""
    grid = make_grid(images, nrow=math.ceil(math.sqrt(len(images))), padding=2, pad_value=1)
    array = (grid.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
    image = Image.fromarray(array[:, :, 0] if images.shape[1] == 1 else array)
    image = image.resize((image.width * scale, image.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")

PNG_RESPONSE = {200: {"content": {"image/png": {}}}}

@app.get("/")
def home():
    return {"message": "Image Classification and Generation API is running"}

@app.get("/classes")
def classes():
    return {"classes": CLASSES}

@app.post("/predict")
async def predict_api(file: UploadFile = File(...)):
    """Classify an image into one of the 10 CIFAR-10 classes."""
    image = read_image(await file.read())
    top = predict_image(image)
    label, index, confidence = top[0]
    return {
        "filename": file.filename,
        "prediction": label,
        "class_index": index,
        "confidence": round(confidence, 4),
        "top_3": [{"class": c, "confidence": round(p, 4)} for c, _, p in top],
    }

@app.post("/predict-digit")
async def predict_digit_api(file: UploadFile = File(...)):
    """Classify a handwritten digit (0-9) using the MNIST CNN."""
    image = read_image(await file.read())
    prediction, confidence = predict_digit(image)
    return {
        "filename": file.filename,
        "prediction": prediction,
        "confidence": round(confidence, 4),
    }

@app.get("/generate", responses=PNG_RESPONSE)
def generate(num_samples: int = Query(16, ge=1, le=100), seed: int | None = None):
    """Generate MNIST handwritten digits with the GAN (PNG grid)."""
    return grid_png(generate_images(gan, num_samples=num_samples, seed=seed))

@app.get("/generate-diffusion", responses=PNG_RESPONSE)
def generate_diffusion(num_samples: int = Query(16, ge=1, le=64),
                       steps: int = Query(20, ge=1, le=1000, description="Reverse diffusion steps"),
                       seed: int | None = None):
    """Generate CIFAR-10-like images with the diffusion model (PNG grid)."""
    return grid_png(generate_diffusion_images(diffusion, num_samples, diffusion_steps=steps, seed=seed))

@app.get("/generate-ebm", responses=PNG_RESPONSE)
def generate_ebm(num_samples: int = Query(16, ge=1, le=64),
                 steps: int = Query(256, ge=1, le=1000, description="Langevin dynamics steps"),
                 seed: int | None = None):
    """Generate CIFAR-10-like images with the energy-based model via Langevin dynamics (PNG grid)."""
    return grid_png(generate_ebm_images(ebm, num_samples, steps=steps, seed=seed))


# ---------- Text generation with GPT-2 (Module 9 Class Activity and Assignment 5) ----------
# The fine-tuned GPT-2 models (~500 MB each) are not in the repository: create them with
#   python train_assignment5.py
# They are loaded once, on first use.
LLM_DIRS = {"sft": "gpt2_squad", "rl": "gpt2_squad_rl"}
_llms = {}

def get_llm(name):
    if name not in _llms:
        path = os.path.join(PROJECT_ROOT, "model", LLM_DIRS[name])
        if not os.path.isdir(path):
            raise HTTPException(status_code=503, detail=f"model/{LLM_DIRS[name]} not found: run `python train_assignment5.py` first")
        from helper_lib.llm import load_model
        model, tok = load_model(path)
        _llms[name] = (model.eval(), tok)
    return _llms[name]

class QARequest(BaseModel):
    context: str = Field(..., description="Passage that contains the answer")
    question: str
    max_new_tokens: int = Field(40, ge=1, le=200)

def answer_with(name, req: QARequest):
    from helper_lib.llm import answer_question, follows_format
    model, tok = get_llm(name)
    answer = answer_question(model, tok, req.context, req.question, max_new_tokens=req.max_new_tokens)
    return {"model": LLM_DIRS[name], "question": req.question, "answer": answer, "follows_format": follows_format(answer)}

@app.post("/generate_with_llm")
def generate_with_llm(req: QARequest):
    """Answer a question about a passage with GPT-2 fine-tuned on SQuAD (Module 9 Class Activity)."""
    return answer_with("sft", req)

@app.post("/generate_with_rl_llm")
def generate_with_rl_llm(req: QARequest):
    """Same question answering, with the model post-trained by RL to answer in the format
    "That is a great question. ... Let me know if you have any other questions." (Assignment 5)."""
    return answer_with("rl", req)
