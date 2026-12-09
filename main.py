import json

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import agent

app = FastAPI(title="Travel Planner")

# Human-friendly labels for each LangGraph node
STEP_LABELS = {
    "intake": "Understanding your request",
    "feasibility_checker": "Checking budget feasibility",
    "flight_agent": "Searching flights",
    "hotel_agent": "Searching hotels",
    "activity_agent": "Finding activities",
    "weather_agent": "Checking weather",
    "cost_breakdown": "Calculating costs",
    "itinerary_writer": "Writing your itinerary",
    "non_feasible_writer": "Preparing response",
}


class PlanRequest(BaseModel):
    message: str = Field(min_length=5, max_length=1000)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/plan")
def plan(req: PlanRequest):
    """Runs the agent and streams progress + final itinerary as Server-Sent Events."""

    def event_stream():
        try:
            final = {}
            for update in agent.stream(
                {"user_messages": req.message}, stream_mode="updates"
            ):
                for node, result in update.items():
                    yield sse("progress", {"node": node, "label": STEP_LABELS.get(node, node)})
                    if result:
                        final.update(result)
            yield sse("result", {"itinerary": final.get("itinerary", "No itinerary generated.")})
        except Exception as e:  # surface errors to the UI instead of hanging
            yield sse("error", {"detail": str(e)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
