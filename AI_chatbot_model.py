# importing Required libraries
import streamlit as st
import asyncio
from typing import Any
import math 
import time 
import datetime
from pydantic import BaseModel, Field
from langchain import PromptTemplate
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableWithMessageHistory, ConfigurableFieldSpec
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, MessagesPlaceholder
from langchain.agents import tool, create_tool_calling_agent, AgentExecutor
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langchain.callbacks.tracers import LangChainTracer
from langsmith import Client 
from langchain_core.tracers.context import tracing_v2_enabled
import os 
from dotenv import load_dotenv, find_dotenv

#set up langsmith tracing 
client = Client(
    api_key= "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",
    api_url= "https://api.smith.langchain.com"
)

tracer = LangChainTracer(client= client, project_name= "ai_chatbot_model")

# Set up Streamlit interface
st.title("AI Chatbot")
input_text = st.text_input("What would you like to know?", key="input")

# Set up Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",  
    temperature=0.0,
    api_key="AIzaSyCGLnK0fP_hqKeK1DbqorEaY80bexTy-f0" 
)
# System prompt
system_prompt = """
You are a helpful AI assistant named Randy that answers a user's questions. You can use tools to search the web and do calculations.
To answer a problem-based question, you must:
- Provide a direct answer.
- Explain your reasoning and how you got to your answer.
- Break down the problem into sub-problems if needed.
- If you searched the web, list the websites used.
"""

# Prompt template
prompt_template = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    HumanMessagePromptTemplate.from_template("{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])


# Define tools, these first couple ones are pretty self explanitory 
@tool
def multiply(a: float, b: float) -> str:
    """multiply 2 numbers together
    Args:
        a: first int
        b: second int

    """
    return f"{a} x {b} = {a * b}"

@tool
def add(a: int, b: int) -> str:
    """add 2 numbers together
    Args:
        a: first int
        b: second int

    """
    return f"{a} + {b} = {a + b}"

@tool
def subtract(a: int, b: int) -> str:
    """subtract 2 numbers together
    Args:
        a: first int
        b: second int

    """
    return f"{a} - {b} = {a - b}"

@tool
def exponentiate(a: float, b: float) -> str:
    """raise a to the power of b
    Args:
        a: first int
        b: second int

    """
    return f"{a} ^ {b} = {a**b}"

#date and time tool
@tool
def date_time() -> str:
    """ show the date and time to user"""
    current_datetime = datetime.datetime.now()
    return f"Current date and time: {current_datetime}"

#unit converter
@tool 
def unit_converter(num,unitA, unitB) -> str:
    """convert the number of unit A into the unit B 
    """
    if unitA == "kilograms" and unitB == "pounds":
        ans = num * 2.2
    elif unitA == "pounds" and unitB == "kilograms":
        ans = num * 0.45
    elif unitA == "stone" and unitB == "pounds":
        ans = num * 14
    elif unitA == "pounds" and unitB == "stone":
        ans = num * 0.0714
    elif unitA == "kilograms" and unitB == "stone":
        ans = num * 0.157
    elif unitA == "stone" and unitB == "kilograms":
        ans = num * 6.35
    elif unitA == "miles per hour" and unitB == "kilometers per hour":
        ans = num * 1.6
    elif unitA == "kilograms" and unitB == "ounce":
        ans = num * 35.27
    
    return f'the answer is {ans}'



# tool for printing out final answer as well as what tools were used 
@tool
def final_answer(answer: str, tools_used: list[str]) -> str:
    """Use this tool to provide a final answer to the user.
    The answer should be in natural language as this will be provided
    to the user directly. The tools_used must include a list of tool
    names that were used within the `scratchpad`. You MUST use this tool
    to conclude the interaction.
    """
    return f"Answer: {answer}\n\nTools Used: {', '.join(tools_used)}"


#search result tool 
tavily_search = TavilySearch(max_results=5, tavily_api_key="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")

#creating tool_kit_box to add to agent 
tools = [add, multiply, subtract, exponentiate, tavily_search, date_time, unit_converter, final_answer]

# Create agent and agent executor
agent = create_tool_calling_agent(llm = llm, tools = tools, prompt = prompt_template)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    handle_parsing_errors=True,
)

# Memory: BufferWindowMessageHistory
class BufferWindowMessageHistory(BaseChatMessageHistory, BaseModel):
    messages: list[BaseMessage] = Field(default_factory=list)
    k: int = 5 

    def __init__(self, k: int):
        super().__init__(k=k)
        self.k = k

    def add_user_message(self, message: str) -> None:
        self.messages.append(HumanMessage(content=message))
        self._trim()

    def add_ai_message(self, message: str) -> None:
        self.messages.append(AIMessage(content=message))
        self._trim()

    def get_messages(self) -> list[BaseMessage]:
        return self.messages

    def add_messages(self, messages: list[BaseMessage]) -> None:
        self.messages.extend(messages)
        self._trim()

    def _trim(self):
        self.messages = self.messages[-self.k:]

    def clear(self) -> None:
        self.messages = []

#creating and initialising chat map 
def get_chat_history(session_id: str, k: int = 5) -> BufferWindowMessageHistory:
    key = f"chat_history_{session_id}"
    
    if key not in st.session_state:
        st.session_state[key] = BufferWindowMessageHistory(k=k)
    
    return st.session_state[key]

# Wrap agent with memory
agent_with_memory = RunnableWithMessageHistory(
    agent_executor,
    get_session_history=get_chat_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    history_factory_config=[
        ConfigurableFieldSpec(
            id="session_id",
            annotation=str,
            name="Session ID",
            description="User session ID",
            default="default",
        ),
        ConfigurableFieldSpec(
            id="k",
            annotation=int,
            name="Window Size",
            description="Messages to retain",
            default=4,
        ),
    ]
)

# Streaming agent execution, but this model just fakes streams tokens + added tracer to answer
response_container = st.empty()


with tracing_v2_enabled(client= client, project_name= "ai_chatbot_model"):
    if input_text:
        configg = {"configurable": {"session_id": "user_1", "k": 5, "call_back": [tracer]}}
        response = agent_with_memory.invoke({"input": input_text}, config= configg)


        full_output = response.get("output", "")

        fake_stream = ""
        for char in full_output.split():
            fake_stream += char + " "
            response_container.markdown(fake_stream + "▌")
            time.sleep(0.1)

        response_container.markdown(fake_stream)

   
