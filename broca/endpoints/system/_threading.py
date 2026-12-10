"""Keep synchronous system metrics reads in FastAPI's worker pool."""

from collections.abc import Awaitable, Callable
from functools import wraps

from fastapi.concurrency import run_in_threadpool


def run_in_worker_thread[**Params, Result](
    handler: Callable[Params, Result],
) -> Callable[Params, Awaitable[Result]]:
    """Make a synchronous metrics handler awaitable for Mesh registration.

    :param handler: Synchronous endpoint handler.
    :returns: Async handler that preserves the endpoint signature and runs in a worker.
    """

    @wraps(handler)
    async def run(*args: Params.args, **kwargs: Params.kwargs) -> Result:
        """Forward the endpoint arguments to the handler in a worker thread.

        :param args: Positional endpoint arguments.
        :param kwargs: Keyword endpoint arguments.
        :returns: The handler's result.
        """
        return await run_in_threadpool(handler, *args, **kwargs)

    return run
