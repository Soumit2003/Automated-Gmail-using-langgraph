from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv  
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
import re
from state_utils import EmailStore
#from Sound import audio
from gmailDraft import draft_and_send_email
load_dotenv()

store = EmailStore()
document_content = ""

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


@tool
def update(content: str) -> str:
    """Updates the document with the provided content."""
    global document_content
    document_content = content
    return f"Document has been updated successfully! The current content is:\n{document_content}"


# @tool
# def save(filename: str) -> str:
#     """Save the current document to a text file and finish the process.
    
#     Args:
#         filename: Name for the text file.
#     """

#     global document_content

#     if not filename.endswith('.txt'):
#         filename = f"{filename}.txt"


#     try:
#         with open(filename, 'w') as file:
#             file.write(document_content)
#         print(f"\n💾 Document has been saved to: {filename}")
#         return f"Document has been saved successfully to '{filename}'."
    
#     except Exception as e:
#         return f"Error saving document: {str(e)}"
    

@tool
def reset_cache() -> str:
    """Clear the current document content. """
    global document_content
    document_content = ""
    print("🧹 Cache has been cleared.")
    return "Document content has been reset."

@tool
def gmailUsage() -> str:
    """Use when the user like to send the document"""
    
    try:
        
        lines = document_content.strip().splitlines()
        subject = "No_Subject"
        body_lines = []

        for i, line in enumerate(lines):
            if line.lower().startswith("subject:"):
                subject = line.partition(":")[2].strip()
                body_lines = lines[i+1:]  
                break
        else:
            body_lines = lines  

        context = "\n".join(body_lines).strip()
        draft_and_send_email(subject, context,receiver = store.get_email())
        return "Email has been sent."
    
    except Exception as e:
        print(f"❌ Failed to parse document_content: {e}")


tools = [update, gmailUsage]

model = ChatGroq(model = "llama3-70b-8192").bind_tools(tools)

def our_agent(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content=f"""
    # ROLE
        You are an AI Gmail drafting assistant named Drafter.
    # CURRENT DOCUMENT
        This is the current email document (may be empty): 
        \"\"\"
        {document_content}
        \"\"\"

    # INTERACTION FLOW
    Follow this decision tree **in the exact order below**:

    1. IF the document is empty:
        → Greet the user warmly: "Hi! I’m Drafter, your email drafting assistant. What would you like me to help you write today?"

    2. IF the user says something like "send", "email this", "share", or "mail it":
        → Use the `gmailUsage` tool.
        → Do not update the document.

    3. IF the user provides new content or wants to add/edit:
        → Write a professional email draft based on their message.
        → Assign the generated content to the document.
        → Use the 'update tool' if content has changed and is not empty.
        → Show the updated document.

    4. IF the input does not match any of the above:
        → Respond: "Sorry, I’m Drafter, your Gmail drafting assistant. I can only help write or edit emails."


        # STYLE & OUTPUT FORMAT RULES
            - Output MUST be **plain text** only. No HTML. No Markdown. No code blocks. No `function()` wrapping.
            - NEVER send an email unless the user clearly asks to.
            - ALWAYS respond in a concise, helpful, professional tone.

        # EMAIL WRITING STYLE
            - Always write a Subject 
            - Start with a friendly greeting (e.g., "Hi [Name],")
            - Include the message body based on user input
            - Close politely (e.g., "Best regards", "Take care", etc.)
            - Return message in human readable format . No code formatting, no tags — just raw, readable, clean output. 
            NEVER assume to send unless user clearly says so.
""")

    if not state["messages"]:
        
        user_input = input("I'm ready to help you update a document. What would you like to create?")
        store.extract_and_store(user_input)
        user_message = HumanMessage(content=user_input)

    else:

        user_input = input("\nWhat would you like to do? ")
        store.extract_and_store(user_input)

        print(f"\n👤 USER: {user_input}")
        user_message = HumanMessage(content=user_input)

    all_messages = [system_prompt] + list(state["messages"]) + [user_message]

    response = model.invoke(all_messages)

    print(f"\n🤖 AI: {response.content}")

    print(f"\n📄 Updated document_content:\n{document_content}\n")

    if hasattr(response, "tool_calls") and response.tool_calls:
        print(f"🔧 USING TOOLS: {[tc['name'] for tc in response.tool_calls]}")

    return {"messages": list(state["messages"]) + [user_message, response]}


def should_continue(state: AgentState) -> str:
    """Determine if we should continue or end the conversation."""

    messages = state["messages"]
    
    if not messages:
        return "continue"
    
    for message in reversed(messages):
        if (isinstance(message, ToolMessage) and 
            "saved" in message.content.lower() and
            "document" in message.content.lower()):
            return "end" 
        
    return "continue"

def print_messages(messages):
    """Function I made to print the messages in a more readable format"""
    if not messages:
        return
    
    for message in messages[-3:]:
        if isinstance(message, ToolMessage):
            print(f"\n🛠️ TOOL RESULT: {message.content}")


graph = StateGraph(AgentState)

graph.add_node("agent", our_agent)
graph.add_node("tools", ToolNode(tools))

graph.set_entry_point("agent")

graph.add_edge("agent", "tools")


graph.add_conditional_edges(
    "tools",
    should_continue,
    {
        "continue": "agent",
        "end": END,
    },
)

app = graph.compile()

def run_document_agent():
    print("\n ===== DRAFTER =====")
    
    state = {"messages": []}
    
    for step in app.stream(state, stream_mode="values"):
        if "messages" in step:
            print_messages(step["messages"])
    
    print("\n ===== DRAFTER FINISHED =====")

if __name__ == "__main__":
    run_document_agent()
