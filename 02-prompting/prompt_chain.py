"""Compose a LangChain prompt with message history."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01-llms"))
from chat_model import chat

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Classify the ticket as billing or account. Output one label."),
        MessagesPlaceholder("examples"),
        ("human", "{ticket}"),
    ]
)
model = chat("account", "billing")
chain = prompt | model | StrOutputParser()
for examples in ([], [("human", "Wrong price on my bill"), ("ai", "billing")]):
    data = {"examples": examples, "ticket": "Account invoice shows an incorrect price"}
    print([m.type for m in prompt.invoke(data).to_messages()])
    # The two scripted labels illustrate how to grade a prompt change.
    label = chain.invoke(data)
    print("Predicted", label, "matches expected", label == "billing")
