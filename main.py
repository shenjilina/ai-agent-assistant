import os

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from pydantic import BaseModel, Field


load_dotenv()

class Task(BaseModel):
    title: str = Field(description="任务标题")
    priority: str = Field(description="任务优先级")
    description: str = Field(description="任务描述")


model = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0,
)
structured_model = model.with_structured_output(Task)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你是一个专业的{role}"),
        ("human", "{question}"),
    ]
)

chain = prompt | structured_model


response = chain.invoke(
    {
        "question": "解释什么是装饰器",
        "role": "Python 开发工程师",
    }
)

print(response.model_dump())
