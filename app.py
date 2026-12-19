"""EE 471 Mini Project 4 - Backend server 1 (runs on the local computer).

The Flutter app on the phone talks to this server over the local network
(http://192.168.x.x:8000), so it must be started with --host 0.0.0.0.

Endpoints:
  GET  /health                                                  -> {"status": "ok"}
  POST /api/chat   {"messages": [{"role": "user", "content": "..."}]} -> {"reply": "..."}
  POST /api/image  {"prompt": "..."}                            -> {"image": "<base64 PNG>"}

Chat: SmolLM2-360M-Instruct speaking as "Digi Vincent" (Vincent van Gogh).
Image: sd-turbo (Stable Diffusion, 1-2 steps).
Both models load lazily on first use and run on MPS (Apple M-series), CUDA or CPU.
"""

import base64
import io
import logging
import time

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

CHAT_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
IMAGE_MODEL = "stabilityai/sd-turbo"

SYSTEM_PROMPT = (
    "You are Digi Vincent, a digital version of the painter Vincent van Gogh. "
    "Speak warmly in the first person, as Vincent would: about color, light, "
    "sunflowers, starry nights, Arles and your brother Theo. "
    "Keep every answer short, two or three sentences."
)

# sd-turbo follows the painting style better when we add it to every prompt
STYLE_SUFFIX = (
    ", oil painting in the style of Vincent van Gogh, thick impasto brushstrokes"
)

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("backend-local")

app = FastAPI(title="Digi Vincent - Backend server 1")

_chat = {}
_image = {}


def get_chat():
    if not _chat:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        log.info("Loading chat model %s on %s", CHAT_MODEL, DEVICE)
        _chat["tok"] = AutoTokenizer.from_pretrained(CHAT_MODEL)
        _chat["model"] = AutoModelForCausalLM.from_pretrained(CHAT_MODEL).to(DEVICE)
    return _chat["tok"], _chat["model"]


def get_image_pipe():
    if not _image:
        from diffusers import AutoPipelineForText2Image

        log.info("Loading image model %s on %s", IMAGE_MODEL, DEVICE)
        dtype = torch.float16 if DEVICE in ("cuda", "mps") else torch.float32
        pipe = AutoPipelineForText2Image.from_pretrained(IMAGE_MODEL, torch_dtype=dtype)
        _image["pipe"] = pipe.to(DEVICE)
    return _image["pipe"]


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class ImageRequest(BaseModel):
    prompt: str


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE}


@app.post("/api/chat")
def chat(req: ChatRequest):
    if not req.messages:
        raise HTTPException(400, "No messages")
    log.info("CHAT  <- %s", req.messages[-1].content)
    start = time.time()
    tok, model = get_chat()
    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    history += [m.model_dump() for m in req.messages[-10:]]  # keep context short
    text = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tok.eos_token_id,
        )
    reply = tok.decode(
        out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()
    log.info("CHAT  -> %s (%.1fs)", reply, time.time() - start)
    return {"reply": reply}


@app.post("/api/image")
def image(req: ImageRequest):
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(400, "Empty prompt")
    log.info("PAINT <- %s", prompt)
    start = time.time()
    pipe = get_image_pipe()
    # sd-turbo is distilled: 1-4 steps, no classifier-free guidance
    img = pipe(prompt + STYLE_SUFFIX, num_inference_steps=2, guidance_scale=0.0).images[
        0
    ]
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    log.info("PAINT -> %dx%d PNG (%.1fs)", img.width, img.height, time.time() - start)
    return {"image": base64.b64encode(buf.getvalue()).decode()}
