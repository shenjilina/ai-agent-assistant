import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

load_dotenv()

model = ChatOpenAI(
    model=os.getenv("MODEL_NAME", ""),
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=(SecretStr(key) if (key := os.getenv("OPENAI_API_KEY")) else None),
    temperature=0,
    streaming=True,
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个专业的{role}"),
        ("human", "{question}"),
    ]
)

chain = prompt | model

print("开始流式输出...\n")

for chunk in chain.stream(
    {
        "question": "解释什么是装饰器",
        "role": "Python 开发工程师",
    }
):
    if chunk.content:
        print(chunk.content, end="", flush=True)

print("\n\n完成")
