import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(
    Path(__file__).resolve().parent / ".env",
    override=True,
)

# Change this to your actual .env variable name.
KEY_VARIABLE = "ASTRA_API_KEY"

token = os.getenv(KEY_VARIABLE)
if not token:
    raise RuntimeError(f"{KEY_VARIABLE} is missing from .env")

# Use the environment specified in your CreateAI access instructions.
BASE_URL = "https://api-main.aiml.asu.edu"

url = f"{BASE_URL}/query"

print("Request URL:", url)
print("Key variable:", KEY_VARIABLE)
print("Key loaded:", bool(token.strip()))

response = requests.post(
    url,
    headers={
        "Authorization": f"Bearer {token.strip()}",
        "Content-Type": "application/json",
    },
    json={
        "query": "Reply with exactly: CreateAI connection works."
    },
    timeout=60,
)

print("\nHTTP status:", response.status_code)

try:
    print(json.dumps(response.json(), indent=2))
except ValueError:
    print(response.text)