import os
from dotenv import load_dotenv
from openai import OpenAI
from ddtrace.llmobs import LLMObs
#-----------------------
from ddtrace.llmobs.decorators import workflow, llm
from ddtrace.llmobs.types import Prompt
from ddtrace.llmobs import LLMObs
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


# Example 1: Translation function with annotation_context
def answer_question(text):
    # Attach prompt metadata to the upcoming LLM span using LLMObs.annotation_context()
    with LLMObs.annotation_context(prompt={
        "id": "translation-template",
        "version": "1.0.0",
        "chat_template": [{"role": "user", "content": "Translate to {{lang}}: {{text}}"}],
        "variables": {"lang": "fr", "text": text},
        "tags": {"team": "nlp"}
    }):
        # Example provider call
        completion = oai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": f"Translate to fr: {text}"}]
        )
    return completion


# Test the translation function
test_text = "Hello, how are you today?"
translation_result = answer_question(test_text)
print(f"\nOriginal: {test_text}")
print(f"Translation: {translation_result.choices[0].message.content}")


# Example 2: if your llm call is auto-instrumented...
user_question = "What is the capital of France?"
article = "France is a country in Europe. Paris is the capital and largest city of France."

with LLMObs.annotation_context(
        prompt=Prompt(
            id="generate_answer_prompt",
            template="Generate an answer to this question: {user_question}. Only answer based on the information from this article: {article}",
            variables={"user_question": user_question, "article": article},
            rag_query_variables=["user_question"],
            rag_context_variables=["article"]
        ),
        name="generate_answer"
):
    rag_completion = oai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant that answers questions based only on the provided article."},
            {"role": "user", "content": f"Question: {user_question}\n\nArticle: {article}\n\nAnswer:"}
        ]
    )
    print(f"\nRAG Example - Question: {user_question}")
    print(f"RAG Example - Answer: {rag_completion.choices[0].message.content}")


# Example 3: if your llm call is manually instrumented ...
@llm(name="generate_answer_manual")
def generate_answer_manual(question, context):
    LLMObs.annotate(
        prompt=Prompt(
            id="generate_answer_prompt",
            template="Generate an answer to this question: {user_question}. Only answer based on the information from this article: {article}",
            variables={"user_question": question, "article": context},
            rag_query_variables=["user_question"],
            rag_context_variables=["article"]
        ),
    )
    result = oai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Question: {question}\n\nContext: {context}"}
        ]
    )
    return result


# Test the manually instrumented function
manual_result = generate_answer_manual(
    "What is Paris?",
    "Paris is the capital and largest city of France, known for the Eiffel Tower."
)
print(f"\nManual Instrumentation Example:")
print(f"Answer: {manual_result.choices[0].message.content}")