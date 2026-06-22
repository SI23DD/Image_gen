# Image_gen — Local AI Image Generation API

A locally-hosted REST API that generates images from text prompts using Stable Diffusion, optimized for NVIDIA GTX 1050 Ti (4GB VRAM).

## Features

- Text-to-image generation via a simple POST request
- Uses **Realistic Vision V5.1** model for photorealistic results
- API key authentication
- VRAM optimizations for low-end GPUs (4GB)

## Requirements

- Python 3.8+
- NVIDIA GPU with CUDA support (tested on GTX 1050 Ti, 4GB VRAM)
- CUDA 12.1

## Setup & Run

```bash
chmod +x start.sh
./start.sh
```

This will:
1. Create a Python virtual environment
2. Install PyTorch with CUDA 12.1 support (~2.5GB download)
3. Install all dependencies
4. Start the server on `http://0.0.0.0:8000`

> **Note:** On first run, the AI model (~4GB) will be downloaded automatically.

## API Usage

### Generate an Image

**Endpoint:** `POST /generate`

**Header:**
```
Authorization: sk-siddhi-ai-123456789
```

**Request body:**
```json
{
  "prompt": "a beautiful sunset over the mountains",
  "negative_prompt": "ugly, blurry, poor quality",
  "num_inference_steps": 20,
  "width": 512,
  "height": 512
}
```

**Response:**
```json
{
  "status": "success",
  "prompt": "a beautiful sunset over the mountains",
  "image_base64": "data:image/png;base64,..."
}
```

### Health Check

```
GET /
```

Returns `{"message": "Image Generation API is running!"}` if the server is up.

## Demo

Open `demo.html` in a browser to test the API with a simple UI.

## Dependencies

| Package | Purpose |
|---|---|
| fastapi | Web framework |
| uvicorn | ASGI server |
| diffusers | Stable Diffusion pipeline |
| transformers | Model loading |
| torch (CUDA) | GPU inference |
