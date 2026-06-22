from fastapi import FastAPI, HTTPException, Security, Depends
from fastapi.security import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from diffusers import StableDiffusionPipeline
import torch
import io
import base64

app = FastAPI(title="Local Image Generation API")

# --- API KEY SECURITY ---
# You can change this key to whatever you want your team to use!
MY_SECRET_API_KEY = "sk-siddhi-ai-123456789"
api_key_header = APIKeyHeader(name="Authorization", auto_error=True)

def verify_api_key(api_key: str = Security(api_key_header)):
    # Removes the word "Bearer " if someone includes it standardly
    token = api_key.replace("Bearer ", "")
    if token != MY_SECRET_API_KEY:
        raise HTTPException(status_code=403, detail="Access Denied: Invalid API Key provided.")
    return token

# Allow requests from any frontend project
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PromptRequest(BaseModel):
    prompt: str
    negative_prompt: str = "ugly, blurry, poor quality, bad anatomy, bad art"
    num_inference_steps: int = 20 # Keep it around 20-25 for your hardware to balance speed and quality
    width: int = 512
    height: int = 512

# We define the model globally so it stays in memory after loading
pipe = None

def load_model():
    global pipe
    if pipe is None:
        print("Loading model... this may take some time on the first run.")
        
        # Upgraded to Realistic Vision for hyper-realistic faces!
        model_id = "SG161222/Realistic_Vision_V5.1_noVAE"
        
        # Load model using 16-bit precision to fit into your 4GB VRAM!
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id, 
            torch_dtype=torch.float16
        )
        pipe = pipe.to("cuda")
        
        # VRAM OPTIMIZATIONS (CRITICAL FOR GTX 1050 Ti):
        # Slices attention computation so we don't run out of memory
        pipe.enable_attention_slicing()
        
        # EXPERT FIX FOR GTX 10-SERIES GPUs: 
        # Move ONLY the VAE decoder to the general CPU RAM in 32-bit (float32).
        # This completely fixes the glowing/neon pixel glitch (which happens in float16)
        # AND it prevents "CUDA Out Of Memory" crashes since it doesn't use the GPU for the final step!
        pipe.vae.to(dtype=torch.float32, device="cpu")
        
        print("Model loaded with optimizations successfully!")

# Load model at startup
@app.on_event("startup")
async def startup_event():
    load_model()

@app.post("/generate")
async def generate_image(request: PromptRequest, api_key: str = Depends(verify_api_key)):
    if pipe is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
    
    try:
        # 1. Ask GPU to generate the raw math components (latents)
        latents = pipe(
            prompt=request.prompt, 
            negative_prompt=request.negative_prompt,
            num_inference_steps=request.num_inference_steps,
            width=request.width,
            height=request.height,
            output_type="latent"
        ).images
        
        # 2. Tell the CPU to decode the math into a visible picture
        latents = latents.to(device="cpu", dtype=torch.float32)
        latents = 1 / pipe.vae.config.scaling_factor * latents
        with torch.no_grad():
            decoded_image = pipe.vae.decode(latents).sample
            
        # 3. Post-process into a proper image format
        image = pipe.image_processor.postprocess(decoded_image, output_type="pil")[0]
        
        # Convert image to base64 so it can be sent via JSON API
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        return {
            "status": "success",
            "prompt": request.prompt,
            "image_base64": f"data:image/png;base64,{img_str}"
        }
    except Exception as e:
        # If we hit an out-of-memory error, we catch it here
        print(f"Error generating image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"message": "Image Generation API is running! Send a POST request to /generate"}
