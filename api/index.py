# Vercel deployment instructions:
# To deploy this serverless function on Vercel, simply run:
# vercel --prod
# Make sure your Vercel project has the ANTHROPIC_API_KEY environment variable configured.

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from typing import List
from mangum import Mangum
from api.token_calculator import get_models, calculate_for_model, MODELS

app = FastAPI(title="Token Calculator API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": str(exc), "code": "VALIDATION_ERROR"},
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    # Ensure error is in the exact requested format
    detail = exc.detail
    if isinstance(detail, dict) and "error" in detail and "code" in detail:
        return JSONResponse(
            status_code=exc.status_code,
            content=detail
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": str(detail), "code": f"HTTP_{exc.status_code}"}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": str(exc), "code": "SERVER_ERROR"},
    )


class CalculateRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    text: str = Field(..., description="The input text to tokenize")
    model_id: str = Field(..., description="The ID of the model to calculate costs for")
    output_tokens: int = Field(..., ge=0, description="The estimated number of output tokens")

class CalculateResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str
    provider: str
    input_tokens: int
    output_tokens: int
    input_cost_usd: float
    output_cost_usd: float
    total_cost_usd: float
    cost_per_1000_requests_usd: float
    token_count_estimated: bool

class CompareRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    text: str = Field(..., description="The input text to tokenize")
    output_tokens: int = Field(..., ge=0, description="The estimated number of output tokens")

class CompareResponseItem(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str
    provider: str
    input_tokens: int
    output_tokens: int
    total_cost_usd: float
    token_count_estimated: bool

class CompareResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    results: List[CompareResponseItem]
    sorted_by: str

@app.get("/api/models")
async def list_models():
    """Returns a list of all supported models."""
    return get_models()

@app.post("/api/calculate", response_model=CalculateResponse)
async def calculate_tokens(request: CalculateRequest):
    """Calculates tokens and cost for a single model."""
    try:
        result = calculate_for_model(request.text, request.model_id, request.output_tokens)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail={"error": str(e), "code": "INVALID_MODEL"})

@app.post("/api/compare", response_model=CompareResponse)
async def compare_models(request: CompareRequest):
    """Compares tokens and cost for all supported models."""
    results = []

    for model_id in MODELS.keys():
        try:
            calc_result = calculate_for_model(request.text, model_id, request.output_tokens)
            results.append({
                "model_id": calc_result["model_id"],
                "provider": calc_result["provider"],
                "input_tokens": calc_result["input_tokens"],
                "output_tokens": calc_result["output_tokens"],
                "total_cost_usd": calc_result["total_cost_usd"],
                "token_count_estimated": calc_result["token_count_estimated"]
            })
        except Exception as e:
            # Skip models that fail calculation for some reason
            continue

    # Sort results by total_cost_usd ascending
    results.sort(key=lambda x: x["total_cost_usd"])

    return {
        "results": results,
        "sorted_by": "total_cost_usd ascending"
    }

# Wrap app for Vercel Serverless Functions
handler = Mangum(app)
