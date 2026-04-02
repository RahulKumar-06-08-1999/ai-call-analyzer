from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from pathlib import Path
import shutil
import os
from call_analyzer import process_call_recording

app = FastAPI(
    title="Call Analysis API",
    description="API for analyzing call recordings using Whisper and speaker diarization",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Create sounds directory if it doesn't exist
SOUNDS_DIR = Path("sounds")
SOUNDS_DIR.mkdir(exist_ok=True)

@app.get("/")
async def root():
    return {"message": "Call Analysis API is running"}

@app.post("/analyze-call/")
async def analyze_call(
    file: UploadFile = File(...),
    hf_auth_token: str = Form(...)
):
    try:
        # Save the uploaded file
        file_path = SOUNDS_DIR / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process the call recording
        result = process_call_recording(file.filename, hf_auth_token)
        
        return JSONResponse(
            status_code=200,
            content={
                "message": "Call analysis completed successfully",
                "result": result
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing call: {str(e)}")

@app.get("/results/{filename}")
async def get_result(filename: str):
    try:
        result_path = Path(f"call_analysis_{filename}.txt")
        if not result_path.exists():
            raise HTTPException(status_code=404, detail="Result file not found")
        
        with open(result_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        return JSONResponse(
            status_code=200,
            content={
                "filename": filename,
                "content": content
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving result: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)