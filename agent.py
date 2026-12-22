import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from typing import TypedDict
from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import StateGraph, START, END
import tools

load_dotenv()
HERE = os.path.dirname(os.path.abspath(__file__))

# Main model: chooses tools, extracts quotes, writes the final answer
if os.getenv("OPENROUTER_API_KEY"):
    client = OpenAI(base_url="https://openrouter.ai/api/v1",
                    api_key=os.environ["OPENROUTER_API_KEY"])
    # tried in order. For Flint only: MODELS = ["recursive/flint-v1.1:free"]
    MODELS = ["recursive/flint-v1.1:free",
              "google/gemma-4-26b-a4b-it:free",
              "nvidia/nemotron-3.5-lightning:free",
              "openrouter/free"]
else:
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    MODELS = ["llama3.2"]

# Local model: writes the summaries (needs Ollama running)
local_client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
SUMMARY_MODEL = "llama3.2"

ENOUGH_PAGES = 3        # stop researching after this many pages are read
MIN_QUOTE_CHARS = 40    # shorter quotes are too vague to count as evidence


class State(TypedDict):
    question: str
    messages: list
    steps: int
    max_steps: int
    urls: list
    sources: dict
    answer: str


# ---------- helpers ----------
def ask_llm(messages, **options):
    """Try each main model in turn. Skip to the next if one is busy or missing."""
    last_error = None
    for model in MODELS:
        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model=model, messages=messages, temperature=0, **options)
                print(f"  [answered by {model}]")
                return response.choices[0].message.model_dump(exclude_none=True)
            except Exception as error:
                last_error = error
                if "429" in str(error) and attempt == 0:
                    print(f"  ({model} busy, waiting 10s)")
                    time.sleep(10)
                else:
                    print(f"  ({model} failed: {str(error)[:80]}, trying next model)")
                    break
    raise last_error


def clean(text):
    return " ".join(text.lower().split())


def norm(url):
    return url.split("#")[0].rstrip("/").lower()


def parse_json(raw):
    return json.loads(raw[raw.find("{"):raw.rfind("}") + 1])


# ---------- DECIDE ----------
def decide(state):
    messages = list(state["messages"])
    print(f"\n--- DECIDE: asking the model what to do next "
          f"(steps used {state['steps']}/{state['max_steps']}) ---")
    try:
        reply = ask_llm(messages, tools=tools.TOOLS)
        calls = reply.get("tool_calls")
        if calls:
            for c in calls:
                print("MODEL CHOSE TOOL:", c["function"]["name"],
                      c["function"]["arguments"])
        else:
            print("MODEL CHOSE: stop calling tools")
            print("Model notes (unverified):", (reply.get("content") or "")[:300])
    except Exception as error:
        print("LLM error:", error)
        reply = {"role": "assistant", "content": "LLM failed"}

    # if the model stops too early, Python reads the next untried page
    tried = str([m.get("tool_calls") for m in messages])
    read = {norm(s["url"]) for s in state["sources"].values()}
    untried = [u for u in state["urls"] if u not in tried and norm(u) not in read]
    if (not reply.get("tool_calls") and len(state["sources"]) < ENOUGH_PAGES
            and untried and state["steps"] < state["max_steps"]):
        print("PYTHON CHOSE (model stopped early): fetch_page", untried[0])
        reply = {"role": "assistant", "tool_calls": [{
            "id": f"auto{state['steps']}", "type": "function",
            "function": {"name": "fetch_page",
                         "arguments": json.dumps({"url": untried[0]})}}]}
    return {"messages": messages + [reply]}


def route(state):
    wants_tool = state["messages"][-1].get("tool_calls")
    if wants_tool and state["steps"] < state["max_steps"]:
        return "execute_tool"
    return "finalize"


def after_tool(state):
    if len(state["sources"]) >= ENOUGH_PAGES:
        print(f"\n[ENOUGH EVIDENCE] {len(state['sources'])} pages read, "
              "moving to the answer")
        return "finalize"
    return "decide"


# ---------- TOOLS ----------
def run_tool(name, args, urls, sources):
    if name == "web_search":
        results = tools.web_search(args["query"])
        urls.extend(r["url"] for r in results)
        return results or "No results. Try a different query."
    if name == "fetch_page":
        url = args["url"]
        if url not in urls or not url.startswith(("http://", "https://")):
            return "Blocked: only URLs from web_search can be fetched."
        if any(norm(s["url"]) == norm(url) for s in sources.values()):
            return "Already read this page. Choose a different URL."
        text = tools.fetch_page(url)
        source_id = f"S{len(sources) + 1}"
        sources[source_id] = {"url": url, "text": text}
        return f"{source_id}: {text[:500]}"
    if name == "summarize_source":
        source = sources[args["source_id"]]
        prompt = "Summarize using only this text:\n" + source["text"]
        return ask_llm([{"role": "user", "content": prompt}])["content"]
    return f"Unknown tool: {name}"


def show(name, args, result):
    if name == "web_search" and isinstance(result, list):
        print(f"=== STAGE 1: WEB SEARCH === query: {args.get('query')}")
        for i, r in enumerate(result, 1):
            print(f"  {i}. {r['title']}\n     {r['url']}")
    elif name == "fetch_page":
        print(f"=== STAGE 2: FETCH PAGE === {args.get('url')}")
        print("  Extracted text (first 300 chars):", str(result)[:300])
    else:
        print(f"=== TOOL: {name} === {str(result)[:300]}")


def execute_tool(state):
    messages = list(state["messages"])
    urls, sources = list(state["urls"]), dict(state["sources"])
    steps = state["steps"]

    for call in state["messages"][-1]["tool_calls"]:
        name = call["function"]["name"]
        if name == "fetch_page" and len(sources) >= ENOUGH_PAGES:
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": "Enough pages already read."})
            continue
        args = {}
        if steps >= state["max_steps"]:
            result = "Step limit reached."
            print(f"\n[STEP LIMIT REACHED] skipped tool: {name}")
        else:
            steps += 1   # failed calls count too
            print(f"\n[Step {steps} of {state['max_steps']}] running {name}")
            try:
                args = json.loads(call["function"]["arguments"])
                result = run_tool(name, args, urls, sources)
                show(name, args, result)
            except Exception as error:
                result = f"Tool failed: {error}"
                print(f"!!! TOOL FAILED ({name}): {error}")
                print("    The failure is recorded and the agent will try another source.")
        messages.append({"role": "tool", "tool_call_id": call["id"],
                         "content": str(result)})

    return {"messages": messages, "urls": urls, "sources": sources, "steps": steps}


# ---------- FINALIZE ----------
def extract_quotes(question, text):
    """Main model copies exact sentences. Python verifies them afterwards."""
    messages = [
        {"role": "system", "content":
            "You extract evidence from a web page. You never use outside "
            "knowledge. You only copy text that is really in the page."},
        {"role": "user", "content":
            f"Question: {question}\n\nPage text:\n{text}\n\n"
            "Task: find up to 3 sentences in the page text that state specific "
            "facts which help answer the question.\n"
            "Rules:\n"
            "1. Copy each sentence EXACTLY, character for character. Do not "
            "shorten, fix or paraphrase it.\n"
            "2. Skip introductions, general praise, adverts and navigation text.\n"
            "3. If no sentence in the page text helps answer the question, "
            "return an empty list.\n"
            'Return only JSON: {"quotes": ["...", "..."]}'}]
    raw = ask_llm(messages).get("content") or ""
    return parse_json(raw).get("quotes", [])


def summarize_with_llama(question, quotes):
    """llama3.2 summarizes ONLY the verified quotes, never the whole page."""
    facts = "\n".join(f"- {q}" for q in quotes)
    messages = [
        {"role": "system", "content":
            "You are a careful summarizer. You use only the facts you are given."},
        {"role": "user", "content":
            f"Question: {question}\n\nFacts copied from a web page:\n{facts}\n\n"
            "Write 1 or 2 sentences that summarize these facts as they relate to "
            "the question.\n"
            "Rules:\n"
            "- Use ONLY information in the facts above.\n"
            "- Do not add background knowledge, examples, numbers or names that "
            "are not in the facts.\n"
            "- If the facts do not answer the question, reply exactly: "
            "No relevant facts."}]
    try:
        response = local_client.chat.completions.create(
            model=SUMMARY_MODEL, messages=messages, temperature=0)
        print(f"  [summary written by {SUMMARY_MODEL}, running locally]")
        return (response.choices[0].message.content or "").strip()
    except Exception as error:
        print(f"  (local {SUMMARY_MODEL} unavailable: {str(error)[:60]}; "
              "using the main model instead)")
        return (ask_llm(messages).get("content") or "").strip()


def write_answer(question, kept):
    """Write the final answer from kept quotes only, then check its citations."""
    evidence = "\n".join(f"[{sid}] {q}" for sid, q in kept)
    valid_ids = {sid for sid, _ in kept}
    messages = [
        {"role": "system", "content":
            "You write answers using only the evidence you are given. You never "
            "add facts from your own knowledge."},
        {"role": "user", "content":
            f"Question: {question}\n\nVerified evidence:\n{evidence}\n\n"
            "Write a short answer of 3 to 6 lines.\n"
            "Rules:\n"
            "- Each line states ONE specific fact taken from the evidence.\n"
            "- End every line with the tag of the source it came from, like [S1].\n"
            "- Prefer specific facts over general statements.\n"
            "- Do not add any fact, number or name that is not in the evidence.\n"
            "- If the evidence answers only part of the question, answer only "
            "that part."}]
    for attempt in range(2):
        text = (ask_llm(messages).get("content") or "").strip()
        lines = [l for l in text.splitlines() if l.strip()]
        bad = [l for l in lines
               if not set(re.findall(r"\[(S\d+)\]", l))
               or not set(re.findall(r"\[(S\d+)\]", l)) <= valid_ids]
        if lines and not bad:
            print("  Citation check passed: every line cites a verified source")
            return "\n".join(lines)
        print("  Citation check FAILED on:", (bad or ["(empty answer)"])[0][:100])
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content":
            "Every line must end with a source tag from the evidence, like [S1]. "
            "Rewrite the answer."})
    return None


def finalize(state):
    print("\n" + "-" * 60)
    print(f"RESEARCH DONE: {len(state['sources'])} page(s) read, "
          f"{state['steps']}/{state['max_steps']} steps used")
    if state["steps"] >= state["max_steps"]:
        print("(the step limit was reached)")

    blocks, kept, seen = [], [], set()
    for source_id, source in state["sources"].items():
        print(f"\n=== STAGE 3: EXTRACT QUOTES from {source_id} ===")
        print("  Page:", source["url"])
        try:
            quotes = extract_quotes(state["question"], source["text"])
        except Exception as error:
            print(f"  Could not use {source_id}: {error}")
            continue

        print(f"=== STAGE 4: VERIFY QUOTES for {source_id} (checked against the page) ===")
        good = []
        for q in quotes[:3]:
            found = clean(q) in clean(source["text"])
            if not found:
                label = "DROP (not found on page)"
            elif len(q) < MIN_QUOTE_CHARS or clean(q) in seen:
                label = "DROP (too short or repeated)"
            else:
                label = "KEEP (found on page)"
                good.append(q)
                seen.add(clean(q))
            print("  ", label, "-", q[:100])
        if not good:
            print(f"  No verified quotes for {source_id}, so it is not used.")
            continue

        kept += [(source_id, q) for q in good]
        print(f"=== STAGE 5: SUMMARIZE {source_id} from its verified quotes ===")
        try:
            summary = summarize_with_llama(state["question"], good)
        except Exception as error:
            summary = "No summary (model error)"
            print("  Summary failed:", error)
        print("  Summary:", summary)

        lines = [f"[{source_id}] {source['url']}"]
        if summary and "No relevant facts" not in summary:
            lines.append(f"Summary ({SUMMARY_MODEL}, from the verified quotes only): {summary}")
        lines += [f'- "{q}" [{source_id}]' for q in good]
        blocks.append("\n".join(lines))

    if not blocks:
        print("\n=== STAGE 6: no verified evidence ===")
        return {"answer": "Insufficient evidence to answer this question."}

    print("\n=== STAGE 6: WRITE ANSWER FROM VERIFIED QUOTES ===")
    try:
        combined = write_answer(state["question"], kept)
    except Exception as error:
        print("  Could not write the answer:", error)
        combined = None

    print("\n=== STAGE 7: FINAL OUTPUT ===")
    out = [f"Question: {state['question']}", ""]
    if combined:
        out += ["ANSWER (written only from the verified quotes below):", combined, ""]
    else:
        out += ["(No checked combined answer. Showing the verified evidence only.)", ""]
    out += ["SOURCES AND EVIDENCE:", "\n\n".join(blocks)]
    return {"answer": "\n".join(out)}


# ---------- GRAPH ----------
builder = StateGraph(State)
builder.add_node("decide", decide)
builder.add_node("execute_tool", execute_tool)
builder.add_node("finalize", finalize)
builder.add_edge(START, "decide")
builder.add_conditional_edges("decide", route, ["execute_tool", "finalize"])
builder.add_conditional_edges("execute_tool", after_tool, ["decide", "finalize"])
builder.add_edge("finalize", END)
app = builder.compile()

SYSTEM_PROMPT = """You are a research agent. You answer questions ONLY from web pages you have read with your tools. Never answer from your own knowledge.

Rules:
1. First call web_search with a short, specific query (3 to 8 words).
2. Then call fetch_page on ONE url at a time, using only urls from the search results. Prefer encyclopedias, documentation, universities, news and textbooks over forums and video pages.
3. Never fetch the same url twice. If a fetch fails, choose a different url.
4. If a search returns nothing useful, search again with different words.
5. After you have read 3 useful pages, stop calling tools.
6. Do not write the final answer yourself. It is written later from the pages you read."""


def run_agent(question, max_steps=8):
    return app.invoke({
        "question": question,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": question}],
        "steps": 0, "max_steps": max_steps,
        "urls": [], "sources": {}, "answer": "",
    }, config={"recursion_limit": 50})


class Tee:
    """Write to the terminal and the text file at the same time."""
    def __init__(self, file):
        self.file = file

    def write(self, text):
        sys.__stdout__.write(text)
        self.file.write(text)

    def flush(self):
        sys.__stdout__.flush()
        self.file.flush()


def load_questions(path):
    with open(os.path.join(HERE, path), encoding="utf-8") as file:
        return [l.strip() for l in file if l.strip() and not l.startswith("#")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="*", help="one or more questions in quotes")
    parser.add_argument("--file", help="text file with one question per line")
    parser.add_argument("--steps", type=int, default=8, help="step limit")
    parser.add_argument("--log", default="results.txt", help="log file name")
    cli = parser.parse_args()

    questions = list(cli.questions)
    if cli.file:
        questions += load_questions(cli.file)
    if not questions:
        questions = ["What are the limitations of RAG?"]

    log_path = os.path.join(HERE, cli.log)
    with open(log_path, "a", encoding="utf-8") as file:
        sys.stdout = Tee(file)
        try:
            print(f"Run started: {datetime.now():%Y-%m-%d %H:%M:%S}")
            print(f"Saving log to: {log_path}")
            print(f"Main models in order: {MODELS}")
            print(f"Summary model: {SUMMARY_MODEL} (local)")
            total = len(questions)
            for number, question in enumerate(questions, 1):
                print("\n" + "#" * 70)
                print(f"QUESTION {number} of {total}: {question}")
                print(f"Step limit: {cli.steps}")
                print("#" * 70)
                started = time.time()
                try:
                    print("\n" + run_agent(question, cli.steps)["answer"])
                except Exception as error:
                    print("\nThis question failed:", error)
                print(f"\n(question {number} took {time.time() - started:.0f}s)")
                if number < total:
                    print("\n>>>>>> QUESTION DONE, MOVING TO THE NEXT ONE >>>>>>")
            print("\nALL QUESTIONS DONE")
        finally:
            sys.stdout = sys.__stdout__