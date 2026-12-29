
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, HTTPException
import os

from app.schemas import URLRequest, URLResponse
from app.model_service import url_model_service

app = FastAPI(
    title="URL Phishing Detection API",
    description="API for detecting phishing URLs using Machine Learning and SHAP",
    version="1.1.0"
)

FRONTEND_URL = os.getenv(
    "FRONTEND_URL",
    "http://localhost:5173"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        FRONTEND_URL
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "message": "Welcome to URL Phishing Detection API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "Healthy",
        "application": "URL Phishing Detection"
    }


@app.post("/predict", response_model=URLResponse)
def predict_url(request: URLRequest):

    try:
        prediction = url_model_service.predict_url(request.url)

        return URLResponse(
            url=request.url,
            prediction=prediction,
            message=f"The URL is classified as {prediction}"
        )

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the application logs."
        )


@app.post("/explain")
def explain_url(request: URLRequest):

    try:
        explanation = url_model_service.explain_url(request.url)

        return explanation

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception as error:
        print("SHAP explanation error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="SHAP explanation failed. Check the application logs."
        )
