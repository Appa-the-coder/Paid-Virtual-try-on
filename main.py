import io
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from gradio_client import Client, file
from dotenv import load_dotenv



# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")  # Optional if the Hugging Face Space is public

# Initialize FastAPI
app = FastAPI()

# Serve static files (frontend)
app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/")
async def read_index():
    return FileResponse("index.html")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Hugging Face Space client
client = Client("yisol/IDM-VTON", hf_token=HF_TOKEN)

@app.post("/tryon/")
async def try_on_file(
    avatar_image: UploadFile = File(...),
    clothing_image: UploadFile = File(...),
):
    print(f"Received try-on request: avatar={avatar_image.filename}, clothing={clothing_image.filename}")
    try:
        # Read uploaded files
        avatar_bytes = await avatar_image.read()
        clothing_bytes = await clothing_image.read()

        # Save temporary files for gradio_client.file()
        avatar_path = f"temp_avatar_{avatar_image.filename}"
        clothing_path = f"temp_clothing_{clothing_image.filename}"
        with open(avatar_path, "wb") as f:
            f.write(avatar_bytes)
        with open(clothing_path, "wb") as f:
            f.write(clothing_bytes)

        # Call Hugging Face Space
        result = client.predict(
            dict={
                "background": file(avatar_path),
                "layers": [],
                "composite": None
            },
            garm_img=file(clothing_path),
            garment_des="Hello!!",
            is_checked=True,
            is_checked_crop=False,
            denoise_steps=30,
            seed=42,
            api_name="/tryon"
        )

        print("Predict result:", result)

        # result is a tuple of file paths; get the first image path
        img_path = result[0]

        # Open the image file and read bytes
        with open(img_path, "rb") as f:
            img_bytes = f.read()

        # Clean up temporary files
        os.remove(avatar_path)
        os.remove(clothing_path)

        # Return image bytes as streaming response
        return StreamingResponse(io.BytesIO(img_bytes), media_type="image/png")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/validate-images")
async def validate_images(
    avatar_image: UploadFile = File(...),
    clothing_image: UploadFile = File(...),
):
    """Validate uploaded images for quality and compatibility"""
    try:
        # Read images
        avatar_data = await avatar_image.read()
        clothing_data = await clothing_image.read()
        avatar_img = Image.open(io.BytesIO(avatar_data))
        clothing_img = Image.open(io.BytesIO(clothing_data))

        # Basic validation
        validation_results = {
            "avatar": {
                "size": avatar_img.size,
                "format": avatar_img.format,
                "mode": avatar_img.mode,
                "valid": True
            },
            "clothing": {
                "size": clothing_img.size,
                "format": clothing_img.format,
                "mode": clothing_img.mode,
                "valid": True
            },
            "recommendations": []
        }

        # Add recommendations
        if avatar_img.size[0] < 512 or avatar_img.size[1] < 512:
            validation_results["recommendations"].append("Avatar image should be at least 512x512 pixels for best results")
        if clothing_img.size[0] < 256 or clothing_img.size[1] < 256:
            validation_results["recommendations"].append("Clothing image should be at least 256x256 pixels for best results")
        if avatar_img.mode != 'RGB':
            validation_results["recommendations"].append("Avatar image should be in RGB format")
        if clothing_img.mode != 'RGB':
            validation_results["recommendations"].append("Clothing image should be in RGB format")

        return JSONResponse(content=validation_results)

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image validation failed: {str(e)}")

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Virtual Try-On API is running"}

@app.get("/tryon/")
async def try_on_test():
    """Test endpoint for try-on route"""
    return {"message": "Try-on endpoint is accessible"}

# client = Client("yisol/IDM-VTON")
# print(client.get_endpoints())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
