from pydantic import BaseModel, ConfigDict, Field

from app.schemas.research import MAX_QUERY_CHARS

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# base64 needs 4 characters per 3 bytes.
MAX_UPLOAD_BASE64_CHARS = 4 * -(-MAX_UPLOAD_BYTES // 3)


class DatasetGenerateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    request: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    selected_dataset_path: str | None = None


class DatasetUploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    # Deliberately above MAX_UPLOAD_BASE64_CHARS: the endpoint answers an
    # oversized file with 413 and a clear message. The old limit equalled the
    # endpoint's own check, so that 413 could never be reached (422 instead).
    content_base64: str = Field(min_length=1, max_length=2 * MAX_UPLOAD_BASE64_CHARS)
