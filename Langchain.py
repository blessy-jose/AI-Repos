openai/gpt-oss-120b


import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model("openai/gpt-oss-120b", model_provider="groq")
response = model.invoke("Cam you create a file on my system")
print(response.content)



from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent

agent = create_agent(
  model="groq:llama-3.3-70b-versatile",
  tools=[]
)
# Run the agents
response = agent.invoke(
  {"messages": [{"role": "user", "content": "what are large language models"}]}
)
print(response["messages"][-1].content)


import os
from dotenv import load_dotenv
load_dotenv()


from langchain.agents import create_agent

def addFile(filename: str) -> str:
  """Create a new file in current directory"""
  if not os.path.exists(filename):
     with open(filename, "w") as f:
         pass
     print(f"File '{filename}' created.")
  else:
     print(f"File '{filename}' already exists.")


agent = create_agent(
  model="groq:openai/gpt-oss-120b",
  tools=[addFile]
)
# Run the agents
response = agent.invoke(
  {"messages": [{"role": "user", "content": "Create a file with name AI_learning"}]}
)
print(response["messages"][-1].content)

