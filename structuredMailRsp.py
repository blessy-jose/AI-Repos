from dotenv import load_dotenv
load_dotenv()
from pydantic import BaseModel
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver 


class MailResponse(BaseModel):
  subject: str
  body: str


agent = create_agent(
 model="groq:openai/gpt-oss-120b",
 tools=[],
 response_format = MailResponse
)


response = agent.invoke(
 {"messages": [{"role": "user", "content": "write a mail applying leave for travel"}]},
)


print(response)
print("------------------------------")
print(response["structured_response"])


print("------------------------------")
print(response["structured_response"].subject)


print("------------------------------")
print(response["structured_response"].body)

