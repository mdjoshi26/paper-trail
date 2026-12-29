from __future__ import annotations

import json
from dataclasses import dataclass

from app.config import Settings
from app.models import Citation


@dataclass(slots=True)
class WebSearchResult:
    text: str
    citations: list[Citation]
    tool_name: str
    called: bool = True


class TavilyMCPClient:
    """Shared Streamable HTTP MCP client used by Research and Data agents."""

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def configured(self) -> bool:
        return self.settings.tavily_endpoint is not None

    async def search(self, query: str, max_results: int = 5, *, id_prefix: str = "web") -> WebSearchResult:
        """Search via Tavily MCP; id_prefix keeps web citation ids unique per calling agent."""
        endpoint = self.settings.tavily_endpoint
        if not endpoint:
            return WebSearchResult(
                text="Tavily MCP is not configured; no live-web evidence was retrieved.",
                citations=[],
                tool_name="tavily_search",
                called=False,
            )

        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        async with streamablehttp_client(endpoint) as streams:
            read_stream, write_stream = streams[0], streams[1]
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools = await session.list_tools()
                tool_names = [tool.name for tool in tools.tools]
                preferred = next(
                    (name for name in tool_names if "search" in name.lower()),
                    tool_names[0] if tool_names else None,
                )
                if not preferred:
                    raise RuntimeError("Tavily MCP exposed no callable tools")
                result = await session.call_tool(
                    preferred,
                    {"query": query, "max_results": max_results},
                )

        if getattr(result, "isError", False):
            raise RuntimeError(f"Tavily MCP tool {preferred} returned an error")
        self._raise_for_error_body(result)

        text_parts: list[str] = []
        items: list[dict] = []
        structured = getattr(result, "structuredContent", None) or getattr(
            result, "structured_content", None
        )
        if structured:
            serialized = json.dumps(structured)
            text_parts.append(serialized)
            items.extend(self._extract_results(serialized))
        for block in result.content:
            raw = getattr(block, "text", None)
            if not raw:
                continue
            text_parts.append(raw)
            items.extend(self._extract_results(raw))

        citations: list[Citation] = []
        evidence: list[str] = []
        seen: set[str] = set()
        for item in items:
            uri = item.get("url")
            key = str(uri or item.get("title") or len(seen))
            if key in seen:
                continue
            seen.add(key)
            source_id = f"{id_prefix}-{len(citations) + 1}"
            title = str(item.get("title") or uri or source_id)
            content = str(item.get("content", ""))
            citations.append(
                Citation(
                    source_id=source_id,
                    title=title,
                    uri=str(uri) if uri else None,
                    excerpt=content[:280] or None,
                    context=f"{title}\n{content[:1_200]}" if content else None,
                )
            )
            evidence.append(f"[{source_id}] {title} ({uri or 'no url'})\n{content[:1_200]}")
        return WebSearchResult(
            # Label each result with its citation id so agents can cite it; fall back to raw text.
            text="\n\n".join(evidence) if evidence else "\n".join(text_parts),
            citations=citations,
            tool_name=preferred,
        )

    @staticmethod
    def _raise_for_error_body(result: object) -> None:
        """Tavily reports failures such as rate limits as a successful MCP result with an error body."""
        structured = getattr(result, "structuredContent", None)
        payloads = [structured] if isinstance(structured, dict) else []
        for block in getattr(result, "content", []):
            try:
                payload = json.loads(getattr(block, "text", "") or "")
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                payloads.append(payload)
        for payload in payloads:
            if "error" in payload and "results" not in payload:
                detail = payload.get("detail")
                if isinstance(detail, dict):
                    detail = detail.get("error")
                raise RuntimeError(
                    f"Tavily search failed (status {payload.get('status', 'unknown')}): {detail or payload['error']}"
                )

    @staticmethod
    def _extract_results(raw: str) -> list[dict]:
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return []
        if isinstance(payload, dict):
            candidates = payload.get("results", [])
        elif isinstance(payload, list):
            candidates = payload
        else:
            candidates = []
        return [item for item in candidates if isinstance(item, dict)]
