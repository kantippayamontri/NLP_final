from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    default_video_id: str


class VideoSummary(BaseModel):
    id: str
    video_url: str
    caption_count: int
    duration: float
    caption_model: str


class TimelineAction(BaseModel):
    id: str
    name: str
    activity_type: str = ""
    predicate: str
    args: dict[str, str]
    start: float
    end: float
    confidence: float
    evidence: list[str]
    raw_event_count: int = 1
    verified: bool = False
    parser_confidence: float = 0.0
    recheck_status: str = "uncertain"
    recheck_confidence: float = 0.0
    recheck_reason: str = ""


class TimelineResponse(BaseModel):
    video_id: str
    video_url: str
    duration: float
    actions: list[TimelineAction]


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    route: str
    answer: list[str] | None
    explanation: str
    confidence: float
    evidence: list[str]
    jump_time: float | None = None


class ActionExplanationResponse(BaseModel):
    action_id: str
    activity_type: str
    time_range: str
    summary: str
    confidence: float
    source: str
    frame_times: list[float] = []
    evidence: list[str]
    explanation: str
    visual_details: list[str] = []
    action_support: str = "uncertain"
    fallback_reason: str = ""
