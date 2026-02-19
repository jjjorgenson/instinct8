from fastapi import APIRouter

from app.config import settings

router = APIRouter()


@router.get("/health")
async def health_check() -> dict[str, object]:
    backend_status = settings.backend_status()

    return {
        "status": "healthy",
        "service": settings.service_name,
        "version": settings.version,
        "available_strategies": list(settings.available_strategies),
        "available_backends": list(settings.available_backends),
        "backends": backend_status,
    }
