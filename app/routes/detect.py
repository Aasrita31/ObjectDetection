from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import shutil

from ..services.detector import detector_service

router = APIRouter()


@router.get("/models")
def list_models():
    return {"models": detector_service.list_models()}

@router.post("/detect")

async def detect_objects(

    model: str = Form(...),

    file: UploadFile = File(...)

):

    # Save Uploaded Image

    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file is missing a filename.")

    upload_path = detector_service.upload_folder
    upload_path.mkdir(parents=True, exist_ok=True)

    file_name = Path(file.filename).name
    file_path = upload_path / file_name

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = detector_service.detect(file_path, model)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return {
        "success": True,
        "model_used": result["model_used"],
        "model_key": result["model_key"],
        "ships_detected": result["ships_detected"],
        "confidence": result["confidence"],
        "uploaded_image": file_name,
    }