import os
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.models.ebm_generator import EBMGeneratorService
from app.models.diffusion_generator import DiffusionGeneratorService

router = APIRouter(prefix="/generate", tags=["generators"])

EBM_CHECKPOINT = os.getenv("EBM_CHECKPOINT_PATH")
DIFFUSION_CHECKPOINT = os.getenv("DIFFUSION_CHECKPOINT_PATH")

ebm_service = EBMGeneratorService(checkpoint_path=EBM_CHECKPOINT)
diffusion_service = DiffusionGeneratorService(checkpoint_path=DIFFUSION_CHECKPOINT)


class EBMGenerateRequest(BaseModel):
    num_images: int = Field(default=8, ge=1, le=16)
    steps: int = Field(default=256, ge=1, le=500)
    step_size: float = Field(default=10.0, gt=0)
    noise_std: float = Field(default=0.01, ge=0.0)
    seed: int | None = None


class DiffusionGenerateRequest(BaseModel):
    num_images: int = Field(default=4, ge=1, le=16)
    diffusion_steps: int = Field(default=50, ge=1, le=1000)
    seed: int | None = None


class ImageGenerationResponse(BaseModel):
    generator: str
    image_base64: str


@router.get("/health")
def generator_health():
    return {
        "status": "ok",
        "ebm_device": str(ebm_service.device),
        "ebm_checkpoint_loaded": bool(EBM_CHECKPOINT),
        "diffusion_device": str(diffusion_service.device),
        "diffusion_checkpoint_loaded": bool(DIFFUSION_CHECKPOINT),
    }


@router.post("/ebm", response_model=ImageGenerationResponse)
def generate_ebm_images(req: EBMGenerateRequest):
    try:
        image_b64 = ebm_service.generate_grid_base64(
            num_images=req.num_images,
            steps=req.steps,
            step_size=req.step_size,
            noise_std=req.noise_std,
            seed=req.seed,
        )
        return ImageGenerationResponse(generator="ebm", image_base64=image_b64)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"EBM generation failed: {exc}") from exc


@router.post("/diffusion", response_model=ImageGenerationResponse)
def generate_diffusion_images(req: DiffusionGenerateRequest):
    try:
        image_b64 = diffusion_service.generate_grid_base64(
            num_images=req.num_images,
            diffusion_steps=req.diffusion_steps,
            seed=req.seed,
        )
        return ImageGenerationResponse(generator="diffusion", image_base64=image_b64)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Diffusion generation failed: {exc}") from exc