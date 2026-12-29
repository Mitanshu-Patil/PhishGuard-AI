
from pydantic import BaseModel, Field, field_validator
from urllib.parse import urlparse


class URLRequest(BaseModel):

    url: str = Field(
        ...,
        description="HTTP or HTTPS URL to check for phishing"
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, value):

        value = value.strip()

        parsed = urlparse(value)

        if parsed.scheme not in ("http", "https"):
            raise ValueError("Only HTTP and HTTPS URLs are allowed")

        if not parsed.hostname:
            raise ValueError("Invalid URL: hostname not found")

        return value


class URLResponse(BaseModel):

    url: str
    prediction: str
    message: str
