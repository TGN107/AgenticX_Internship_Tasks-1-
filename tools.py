import os
import httpx
from bs4 import BeautifulSoup
from tavily import TavilyClient

failed_once = False
HEADERS = {"User-Agent": "Mozilla/5.0 (research-agent for coursework)"}


def web_search(query):
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    results = client.search(query=query, max_results=5).get("results", [])
    return [{"title": r.get("title", ""), "url": r.get("url", "")} for r in results]


def fetch_page(url):
    global failed_once
    if os.getenv("SIMULATE_FAIL") and not failed_once:   # for the failure example
        failed_once = True
        raise RuntimeError("Simulated HTTP 404")

    response = httpx.get(url, timeout=10, follow_redirects=True, headers=HEADERS)
    response.raise_for_status()
    if "html" not in response.headers.get("content-type", ""):
        raise ValueError("Not an HTML page (PDF or file), skipped")

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()
    paragraphs = [" ".join(p.get_text(" ").split()) for p in soup.find_all("p")]
    text = " ".join(p for p in paragraphs if len(p) > 40)   # drop menu fragments
    if not text:
        raise ValueError("Page has no readable text")
    return text[:4000]


def make_tool(name, description, arg):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": {arg: {"type": "string"}},
                       "required": [arg]}}}


TOOLS = [
    make_tool("web_search", "Search the web. Use a short, specific query.", "query"),
    make_tool("fetch_page", "Read ONE page. The url must come from web_search results.", "url"),
    make_tool("summarize_source", "Summarize a fetched source, e.g. S1.", "source_id"),
]