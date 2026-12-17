"""Expose token usage alongside binary inference responses."""

from ..inference._usage import MediaUsage

USAGE_HEADER = "X-Broca-Usage"
USAGE_RESPONSE_HEADERS = {
    USAGE_HEADER: {
        "description": "JSON object containing input_tokens, output_tokens, and total_tokens.",
        "schema": {"type": "string"},
    }
}


def usage_headers(usage: MediaUsage | None) -> dict[str, str]:
    """Encode measured usage in the response header.

    :param usage: Token counts from the inference backend, if available.
    :returns: The headers to add to the binary response.
    """
    return {USAGE_HEADER: usage.model_dump_json()} if usage is not None else {}
