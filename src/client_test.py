import os
from pathlib import Path

from openai import OpenAI


ROOT_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT_DIR / ".env"

if ENV_FILE.exists():
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

port = os.getenv("PORT", "8000")
base_url = os.getenv("BASE_URL", f"http://127.0.0.1:{port}/v1")
api_key = os.getenv("API_KEY", "local-qwen3")
model = os.getenv("SERVED_MODEL_NAME", "qwen3-1.7b")

client = OpenAI(base_url=base_url, api_key=api_key)

response = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content": "You are a concise Chinese assistant."},
        {"role": "user", "content": "用三句话介绍一下 vLLM。"},
    ],
    temperature=0.6,
    max_tokens=512,
)

message = response.choices[0].message
reasoning = getattr(message, "reasoning_content", None)

if reasoning:
    print("reasoning_content:")
    print(reasoning)
    print()

print("content:")
print(message.content)
