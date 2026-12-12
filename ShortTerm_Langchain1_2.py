import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver  

#model = init_chat_model("openai/gpt-oss-120b", model_provider="groq")
#response = model.invoke("Cam you create a file on my system")
#print(response.content)



from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent

agent = create_agent(
   model="groq:openai/gpt-oss-120b",
   tools=[],
   checkpointer=InMemorySaver(),
)

thread_config1 = {"configurable": {"thread_id": "1"}} 

thread_config2 = {"configurable": {"thread_id": "2"}} 
# Run the agents
response = agent.invoke(
   {"messages": [{"role": "user", "content": "Who is Dhoni in one line"}]},
   thread_config1,
)
print(response["messages"][-1].content)
print ("-----------------------------------------------------------")

# Run the agents
response = agent.invoke(
   {"messages": [{"role": "user", "content": "Who is Kohli in one line"}]},
   thread_config2,
)
print(response["messages"][-1].content)
print ("-----------------------------------------------------------")

# Run the agents
load_dotenv()
response = agent.invoke(
  {"messages": [{"role": "user", "content": "Who is he married to ? "}]},
  thread_config1,
)
print(response["messages"][-1].content)
print ("-----------------------------------------------------------")

# Run the agents
load_dotenv()
response = agent.invoke(
  {"messages": [{"role": "user", "content": "Who is he married to ? "}]},
  thread_config2,
)
print(response["messages"][-1].content)
print ("-----------------------------------------------------------")`
