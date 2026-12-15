import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
key = os.getenv("GROQ_API_KEY")
if not key:
    raise SystemExit("GROQ_API_KEY missing in .env")

client = Groq(api_key=key)
resp = client.chat.completions.create(
    model=os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
    messages=[{"role": "user", "content": 'Return only JSON: {"hello": "world"}'}],
    temperature=0.2,
    response_format={"type": "json_object"},
)
print(resp.choices[0].message.content)