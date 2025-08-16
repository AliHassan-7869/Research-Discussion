# app.py
import streamlit as st
from pathlib import Path
import os
from dotenv import load_dotenv

from agno.agent import Agent
from agno.models.groq import Groq
from agno.team.team import Team
from agno.tools.arxiv import ArxivTools
from agno.tools.googlesearch import GoogleSearchTools
from agno.tools.hackernews import HackerNewsTools

# --- Load environment variables ---
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# --- Setup download folder for Arxiv ---
arxiv_download_dir = Path(__file__).parent / "tmp"
arxiv_download_dir.mkdir(parents=True, exist_ok=True)

# --- Define Agents ---
reddit_agent = Agent(
    name="Reddit Researcher",
    role="Research a topic on Reddit",
    model=Groq(id="qwen/qwen3-32b"),
    tools=[GoogleSearchTools()],
    instructions="Find the most relevant Reddit posts about the topic.",
    show_tool_calls=True,
    markdown=True,
)

hackernews_agent = Agent(
    name="HackerNews Researcher",
    role="Research a topic on HackerNews",
    model=Groq(id="qwen/qwen3-32b"),
    tools=[HackerNewsTools()],
    instructions="Find the most relevant HackerNews posts.",
    show_tool_calls=True,
    markdown=True,
)

academic_agent = Agent(
    name="Academic Paper Researcher",
    role="Research academic papers",
    model=Groq(id="qwen/qwen3-32b"),
    tools=[GoogleSearchTools(), ArxivTools(download_dir=arxiv_download_dir)],
    instructions="Find peer-reviewed academic papers and reliable sources.",
    show_tool_calls=True,
    markdown=True,
)

twitter_agent = Agent(
    name="Twitter Researcher",
    role="Research trending discussions",
    model=Groq(id="qwen/qwen3-32b"),
    tools=[GoogleSearchTools()],
    instructions="Find trending and credible Twitter/X discussions.",
    show_tool_calls=True,
    markdown=True,
)

# --- Team Agent (All working together) ---
discussion_team = Team(
    name="Discussion Team",
    mode="collaborate",
    model=Groq(id="qwen/qwen3-32b"),
    members=[reddit_agent, hackernews_agent, academic_agent, twitter_agent],
    instructions=["You are a discussion master. Stop when consensus is reached."],
    show_tool_calls=True,
    markdown=True,
)

# --- Streamlit UI ---
st.set_page_config(page_title="Multi-Agent Research Tool", page_icon="🤖")
st.title("🤖 Multi-Agent Research Discussion Tool")

# Sidebar agent selection
st.sidebar.header("Agent Selection")
agent_choice = st.sidebar.radio(
    "Choose which agent to use:",
    ("Reddit Researcher", "HackerNews Researcher", "Academic Paper Researcher", "Twitter Researcher", "All Agents (Team)")
)

# Map user choice to the actual agent
if agent_choice == "Reddit Researcher":
    selected_agent = reddit_agent
elif agent_choice == "HackerNews Researcher":
    selected_agent = hackernews_agent
elif agent_choice == "Academic Paper Researcher":
    selected_agent = academic_agent
elif agent_choice == "Twitter Researcher":
    selected_agent = twitter_agent
else:
    selected_agent = discussion_team

# User input
topic = st.text_area(
    "Enter your discussion topic:",
    placeholder="Example: What is the best way to learn to code?"
)

# Run button
if st.button("Run Research"):
    if topic.strip():
        with st.spinner(f"Running {agent_choice}... please wait"):
            try:
                result = selected_agent.run(topic)

                # Display clean markdown output
                if result and hasattr(result, "content"):
                    st.markdown(result.content)
                else:
                    st.warning("No content returned from the agent.")

            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.warning("Please enter a topic first.")
