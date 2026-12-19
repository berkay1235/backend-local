# Digi Vincent – Backend server 1 (local)

EE 471 Mini Project 4. FastAPI server that runs on the local computer and serves the Flutter app
over the local network.

- Chat: `HuggingFaceTB/SmolLM2-360M-Instruct` with a Vincent van Gogh persona ("Digi Vincent")
- Text to image: `stabilityai/sd-turbo` (Stable Diffusion)

| Method | URL | Body | Response |
|---|---|---|---|
| GET | `/health` | – | `{"status": "ok"}` |
| POST | `/api/chat` | `{"messages": [{"role": "user", "content": "..."}]}` | `{"reply": "..."}` |
| POST | `/api/image` | `{"prompt": "..."}` | `{"image": "<base64 PNG>"}` |

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

`--host 0.0.0.0` makes the server reachable from the phone. Phone and computer must be on the
same network; the app sends requests to the computer's local IP (`ipconfig getifaddr en0` on macOS),
e.g. `http://192.168.1.23:8000`.
