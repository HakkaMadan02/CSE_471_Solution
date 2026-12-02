import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env", override=True)

token = os.getenv("ASTRA_API_KEY")
if not token:
    raise RuntimeError("ASTRA_API_KEY is missing from .env")

payload = {
    "query": (
        "Call lookup_test_value with key='demo'. "
        "The value is unknown until the application executes the tool. "
        "Do not guess the value."
    ),

    # Required by the documentation when overriding service-token
    # project settings with request-specific parameters.
    "request_source": "override_params",

    "enable_search": False,
    "enable_history": False,

    "model_params": {
        "system_prompt": (
            "Use the supplied function to obtain the requested value. "
            "Return a tool request instead of inventing an answer."
        ),
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "lookup_test_value",
                    "description": (
                        "Retrieve an otherwise unknown test value "
                        "for a specified key."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"}
                        },
                        "required": ["key"],
                        "additionalProperties": False
                    },
                    "strict": True
                }
            }
        ]
    },

    "response_format": {"type": "json"}
}

response = requests.post(
    "https://api-main.aiml.asu.edu/query",
    headers={
        "Authorization": f"Bearer {token.strip()}",
        "Content-Type": "application/json"
    },
    json=payload,
    timeout=120
)

print("HTTP status:", response.status_code)

try:
    data = response.json()
except ValueError:
    print(response.text)
    raise SystemExit(1)

print(json.dumps(data, indent=2, ensure_ascii=False))

output_dir = PROJECT_DIR / "output"
output_dir.mkdir(exist_ok=True)

(output_dir / "astra_tool_test.json").write_text(
    json.dumps(data, indent=2, ensure_ascii=False),
    encoding="utf-8"
)