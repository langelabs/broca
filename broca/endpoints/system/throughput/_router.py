"""FastAPI router for inference throughput."""

from fastapi import APIRouter

throughput_router: APIRouter = APIRouter(prefix="/throughput")
