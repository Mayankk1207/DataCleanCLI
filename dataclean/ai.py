import json
import os

import httpx
from pydantic import BaseModel, ConfigDict, Field


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    reason: str = Field(max_length=300)


class Response(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selections: list[Selection]


class ProviderError(Exception):
    pass


def request(payload):
    key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("DATACLEAN_MODEL", "google/gemini-2.5-flash-lite")
    if not key:
        raise ProviderError("Set OPENROUTER_API_KEY locally")
    try:
        with httpx.Client(
            base_url="https://openrouter.ai/api/v1/",
            timeout=30,
            headers={"Authorization": "Bearer " + key},
        ) as client:
            models = client.get("models").raise_for_status().json()["data"]
            if not any(
                m["id"] == model
                and "structured_outputs" in m.get("supported_parameters", [])
                for m in models
            ):
                raise ProviderError(
                    "Select an available structured-output model via DATACLEAN_MODEL"
                )
            schema = Response.model_json_schema()
            if payload["allowed"]:
                schema["$defs"]["Selection"]["properties"]["id"]["enum"] = payload["allowed"]
            else:
                schema["properties"]["selections"]["maxItems"] = 0
            body = dict(
                model=model,
                max_tokens=2048,
                provider={"require_parameters": True},
                messages=[
                    dict(
                        role="system",
                        content=(
                            "Copy exact operation IDs from allowed. Never return bare column IDs. "
                            "Use dropna alone only for requests to remove rows with missing values. "
                            "It removes rows missing any eligible field. Never use it for imputation. "
                            "Choose at most one fill per field. Omit uncertain changes. "
                            "Return empty selections if no operation fits. Explain briefly."
                        ),
                    ),
                    dict(role="user", content=json.dumps(payload)),
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "plan",
                        "strict": True,
                        "schema": schema,
                    },
                },
            )
            msg = (
                client.post("chat/completions", json=body)
                .raise_for_status()
                .json()["choices"][0]["message"]
            )
            if not msg.get("content") or msg.get("refusal"):
                raise ProviderError("No plan returned")
            return msg["content"]
    except httpx.HTTPStatusError as e:
        raise ProviderError(f"OpenRouter HTTP {e.response.status_code}") from None
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
        raise ProviderError("OpenRouter connection or response failed") from None
