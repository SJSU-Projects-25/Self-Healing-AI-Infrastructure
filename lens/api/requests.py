"""Bound request bodies before FastAPI's normal model validation reads them."""

from __future__ import annotations

import asyncio

from fastapi import HTTPException, Request
from fastapi.routing import APIRoute
from starlette.requests import ClientDisconnect

from lens.contracts import parse_json_object
from lens.contracts.telemetry import MAX_BODY_BYTES


class BoundedJSONRoute(APIRoute):
    def get_route_handler(self):
        original = super().get_route_handler()

        async def handler(request: Request):
            if request.headers.get("content-encoding", "identity").lower() != "identity":
                raise HTTPException(415, "Compressed requests are not supported")
            if (
                request.headers.get("content-type", "").split(";")[0].strip().lower()
                != "application/json"
            ):
                raise HTTPException(415, "Content-Type must be application/json")
            length = request.headers.get("content-length")
            if length is not None:
                if not length.isascii() or not length.isdecimal():
                    raise HTTPException(400, "Invalid Content-Length")
                if len(length) > 20 or int(length) > MAX_BODY_BYTES:
                    raise HTTPException(413, "Request exceeds the batch size limit")
            parts = []
            total = 0
            try:
                async with asyncio.timeout(10):
                    async for chunk in request.stream():
                        total += len(chunk)
                        if total > MAX_BODY_BYTES:
                            raise HTTPException(413, "Request exceeds the batch size limit")
                        parts.append(chunk)
            except TimeoutError:
                raise HTTPException(408, "Request body timed out") from None
            except ClientDisconnect:
                raise HTTPException(400, "Request body was interrupted") from None
            body = b"".join(parts)
            try:
                parse_json_object(body)
            except ValueError:
                raise HTTPException(
                    422, "Invalid JSON, duplicate keys, or non-finite numbers"
                ) from None

            delivered = False

            async def receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await request.receive()

            return await original(Request(request.scope, receive=receive))

        return handler
