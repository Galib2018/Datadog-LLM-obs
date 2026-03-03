import os
from dotenv import load_dotenv
from openai import OpenAI
from ddtrace.llmobs import LLMObs



load_dotenv()

os.environ["DD_LLMOBS_ENABLED"] = "1"
os.environ["DD_LLMOBS_ML_APP"] = "quickstart-app"

# Initialize Datadog LLM Observability
LLMObs.enable(
    ml_app="quickstart-app",
    api_key=os.environ.get("DD_API_KEY"),
    site="datadoghq.com"
)

oai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
completion = oai_client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
     {"role": "system", "content": "You are a helpful customer assistant for a furniture store."},
     {"role": "user", "content": "I'd like to buy a chair for my living room."},
 ],
)

print(completion.choices[0].message.content)



