"""Serve the dashboard's throughput chart module."""

from fastapi.responses import FileResponse

from .._paths import SCRIPTS_DIR
from .._router import ui_router, ui_tool_group


@ui_router.get("/assets/throughput-chart.js", response_class=FileResponse)
@ui_tool_group.meshed
async def get_throughput_chart_asset() -> FileResponse:
    """Return the packaged throughput chart.

    :returns: The chart served as a JavaScript module.
    """
    return FileResponse(
        SCRIPTS_DIR / "dashboard" / "throughput-chart.js", media_type="text/javascript"
    )
