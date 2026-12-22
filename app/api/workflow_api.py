from fastapi import APIRouter, Header, HTTPException, Response
from pydantic import BaseModel, Field

from app.workflows.session_service import (
    create_session,
    get_session
)

from app.tools.workflow_tools import execute_workflow_tool


router = APIRouter(
    prefix="/workflow",
    tags=["Claim Workflow"]
)


class ToolRequest(BaseModel):
    tool_name: str = Field(max_length=100)
    arguments: str = Field(max_length=4000)


@router.post("/sessions")
def start_workflow_session(response: Response):
    response.headers["Cache-Control"] = "no-store"
    return create_session()


@router.get("/state")
def read_workflow_state(
    response: Response,
    x_workflow_session: str = Header()
):
    response.headers["Cache-Control"] = "no-store"

    try:
        return get_session(x_workflow_session)
    except ValueError:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )


@router.post("/tool")
def run_workflow_tool(
    request: ToolRequest,
    response: Response,
    x_workflow_session: str = Header()
):
    response.headers["Cache-Control"] = "no-store"

    try:
        get_session(x_workflow_session)
    except ValueError:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    result = execute_workflow_tool(
        x_workflow_session,
        request.tool_name,
        request.arguments
    )

    if not result["success"]:
        raise HTTPException(
            status_code=400,
            detail=result["error"]
        )

    return result
