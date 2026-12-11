from pydantic import BaseModel, ConfigDict, Field

# Every prompt repeats the query, and Groq's free tier allows 8k tokens a
# minute, so a very long query fails every LLM call downstream.
MAX_QUERY_CHARS = 4000


class ResearchRunRequest(BaseModel):
    # Strip first, so a whitespace-only query fails min_length (422) instead
    # of running the whole graph on an empty question.
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    selected_dataset_path: str | None = None
