from diffusers import StableDiffusionPipeline
import torch

try:
    print("Loading pipeline...")
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", local_files_only=True, torch_dtype=torch.float16)
    pipe = pipe.to("cuda")
    pipe.enable_attention_slicing()
    
    # Offload VAE to CPU in float32 to avoid NaN overflow AND OOM
    print("Moving VAE to CPU...")
    pipe.vae.to(dtype=torch.float32, device="cpu")

    print("Generating latents...")
    latents = pipe(prompt="test", num_inference_steps=2, output_type="latent").images
    
    print("Decoding latents on CPU...")
    latents = latents.to(dtype=torch.float32, device="cpu")
    latents = 1 / pipe.vae.config.scaling_factor * latents
    with torch.no_grad():
        image = pipe.vae.decode(latents).sample
        
    print("Post-processing...")
    image = pipe.image_processor.postprocess(image, output_type="pil")[0]
    print("Success: ", type(image))
except Exception as e:
    print("ERROR:", e)
