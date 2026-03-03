import os
from dotenv import load_dotenv
from openai import OpenAI
from ddtrace.llmobs import LLMObs
#-----------------------
from ddtrace.llmobs.decorators import workflow, llm

#from ddtrace.llmobs.decorators import llm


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



@workflow
def process_message():
    ... # user application logic
    return



@llm(model_name="gpt-5.1", model_provider="openai")
def llm_call(prompt):
    resp = ... # llm call here
    # Annotate token metrics
    LLMObs.annotate(
        metrics={
          "input_tokens": 50,
          "output_tokens": 120,
          "total_tokens": 170,
          "non_cached_input_tokens": 13,  # optional
          "cache_read_input_tokens": 22,  # optional
          "cache_write_input_tokens": 15, # optional
        },
    )
    return resp