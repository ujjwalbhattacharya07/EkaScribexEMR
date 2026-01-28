import os
import uuid
import asyncio
from pathlib import Path
from typing import Optional
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from ekascribe import EkaScribeClient, TranscriptionConfig

# --- Configuration ---
CLIENT_ID = os.getenv("EKA_CLIENT_ID", "EC_1769271242137")
CLIENT_SECRET = os.getenv("EKA_CLIENT_SECRET", "eka_a04e0dbd36b14d1c9c636418")

# --- App Setup ---
app = FastAPI(title="Eka Scribe Transcription App")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (frontend)
static_path = Path(__file__).parent / "static"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


# --- SDK Client ---
def get_ekascribe_client() -> EkaScribeClient:
    """Creates and returns an EkaScribeClient instance."""
    return EkaScribeClient(
        client_id=CLIENT_ID,
        client_secret=CLIENT_SECRET,
        base_url="https://api.eka.care"
    )


# --- Transcription Logic (using SDK) ---
def run_transcription(audio_file_path: str, txn_id: str, client: EkaScribeClient) -> dict:
    """
    Performs the full transcription workflow using the EkaScribe API.
    This is a blocking function; wrap in asyncio.to_thread for async use.
    """
    try:
        # Step 1: Get presigned URL
        presigned_data = client.get_presigned_url(txn_id=txn_id)
        
        upload_data = presigned_data['uploadData']
        folder_path = presigned_data['folderPath']

        # Step 2: Upload audio file to S3
        upload_result = client.upload_audio(
            upload_data=upload_data,
            folder_path=folder_path,
            audio_file_path=audio_file_path
        )

        # Step 3: Initialize transcription with config
        config = TranscriptionConfig(
            mode="consultation",
            model_type="pro",
            input_languages=["hi", "en-IN"],
            output_language="en-IN",
            speciality="general_medicine",
            templates=[{
                "template_id": "eka_emr_template",
                "codification_needed": True
            }]
        )

        # S3 folder URL = base URL + folder path
        s3_folder_url = upload_data['url'] + folder_path

        client.initialize_transcription(
            txn_id=txn_id,
            config=config,
            audio_files=[Path(audio_file_path).name],
            s3_folder_url=s3_folder_url
        )

        # Step 4: Poll for results
        result = client.poll_results(
            txn_id=txn_id,
            max_attempts=60,
            interval=5
        )

        return result

    except Exception as e:
        raise RuntimeError(f"Transcription failed: {e}")


# --- API Endpoints ---
@app.get("/")
async def serve_frontend():
    """Serves the main HTML page."""
    index_path = static_path / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Eka Scribe App is running. UI at /static/index.html"}


@app.get("/api/health")
async def health_check():
    """Simple health check to verify the API is responding."""
    return {"status": "ok", "message": "Eka Scribe API is healthy"}


@app.post("/api/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """
    Receives an audio file and returns the transcription result.
    Uses the ekascribe-python-sdk for all API interactions.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    allowed_extensions = {".aac", ".wav", ".m4a", ".mp3", ".webm"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(allowed_extensions)}"
        )

    # Save uploaded file to a temporary location using manual path creation
    # This avoids Windows file locking issues with NamedTemporaryFile
    temp_dir = tempfile.gettempdir()
    tmp_filename = f"{uuid.uuid4()}{file_ext}"
    tmp_path = os.path.join(temp_dir, tmp_filename)

    try:
        with open(tmp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        txn_id = str(uuid.uuid4())
        client = get_ekascribe_client()

        # Run the blocking SDK call in a thread pool
        result = await asyncio.to_thread(run_transcription, tmp_path, txn_id, client)

        return {"success": True, "transaction_id": txn_id, "data": result}

    except Exception as e:
        import traceback
        traceback.print_exc()
        
        # Try to extract the display message from the Eka API error if it exists
        error_msg = str(e)
        if "txn_limit_exceeded" in error_msg:
            error_msg = "You're out of free Eka Scribe sessions for today!"
        
        raise HTTPException(status_code=500, detail=error_msg)
    finally:
        # Clean up the temporary file
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass  # Best effort cleanup


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
