# Tool-Using Research Agent

A LangGraph agent that answers research questions from the open web. A language model **chooses** which tool to call next (`web_search`, `fetch_page`, or stop). Python enforces the rules: a hard step limit, an allow-list of tools, verbatim quote checking and citation checking. Every line of the final answer carries a source tag such as `[S1]` that points to a page the agent really fetched.

> **Rule of the project:** the LLM decides what to do, Python decides what is allowed.

- Author: Tehreem Ghulam Nabi


---

## Features

- **Dynamic tool selection.** The model picks between `web_search`, `fetch_page` and stopping, based on what it has read so far.
- **Hard step limit.** Every tool attempt counts, including failed ones. The router refuses to run a tool once the budget is used up.
- **Traceable claims.** Each fetched page gets an ID (`S1`, `S2`, ...). Quotes are copied by the model, then Python checks that each quote really appears on that page. The final answer is built only from verified quotes.
- **Graceful failure handling.** HTTP 403, timeouts, dropped connections, empty search results, invalid tool names and model rate limits are all caught, logged and survived.
- **Readable logs.** Every stage is labelled, so you can see what the model chose and what Python did.
- **Model fallback.** The main model is tried first, then three backups. If no OpenRouter key exists, everything runs locally on Ollama.

## Architecture

```
START -> decide --(tool requested and budget left)--> execute_tool --(< 3 pages read)--> decide
           |                                              |
           |                                              +--(3 pages read)--> finalize
           +--(no tool requested, or budget used up)--------------------------> finalize -> END
```

| Node | What it does |
|---|---|
| `decide` | Asks the model for the next action. If the model stops before reading anything, Python may fetch the next unread URL (logged as `PYTHON CHOSE`). |
| `execute_tool` | Runs the requested tool inside `try/except`, counts the step, stores the page as `S<n>`. |
| `finalize` | Extracts quotes, verifies them, writes summaries, writes the final answer, checks its citations. |

**Stages printed in the log**

| Stage | Meaning |
|---|---|
| `DECIDE` | The model chooses the next tool |
| `STAGE 1: WEB SEARCH` | Search results with titles and links |
| `STAGE 2: FETCH PAGE` | A page was fetched and its text extracted |
| `STAGE 3: EXTRACT QUOTES` | The model copies up to 3 sentences from a page |
| `STAGE 4: VERIFY QUOTES` | Python checks each quote against the page text: KEEP or DROP |
| `STAGE 5: SUMMARIZE` | `llama3.2` (local) summarizes the verified quotes only |
| `STAGE 6: WRITE ANSWER` | The final answer is written from verified quotes, then citation-checked |
| `STAGE 7: FINAL OUTPUT` | Answer, sources and evidence |

## Technology stack

| Part | Technology |
|---|---|
| Orchestration | LangGraph |
| Main model (decisions, quote extraction, final answer) | `recursive/flint-v1.1:free` on OpenRouter, with fallbacks `google/gemma-4-26b-a4b-it:free`, `nvidia/nemotron-3.5-lightning:free`, `openrouter/free` |
| Summaries | `llama3.2` running locally through Ollama |
| Search | Tavily |
| Page fetching | HTTPX + BeautifulSoup |
| Tests | pytest |

## Project files

```
agent.py          graph, decisions, step limit, quote and citation checks, command line
tools.py          web_search, fetch_page, tool definitions
test_agent.py     tests with a scripted fake model (no internet or API needed)
questions.txt     sample questions from many subjects
requirements.txt  libraries
.env.example      names of the keys you need
```

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull llama3.2
```

`requirements.txt` contains: `openai`, `langgraph`, `tavily-python`, `httpx`, `beautifulsoup4`, `python-dotenv`, `pytest`.

## Environment variables

Create `.env` (never commit it). `.env.example` shows the names only:

```
TAVILY_API_KEY=your_tavily_key
OPENROUTER_API_KEY=your_openrouter_key
```

- Without `OPENROUTER_API_KEY` the agent uses only `llama3.2` on Ollama.
- `SIMULATE_FAIL=1` makes the first `fetch_page` call fail on purpose, for testing failure handling.

## Running the agent

Ollama must be running (it writes the summaries).

```powershell
python agent.py "What causes tides on Earth?"
python agent.py "Question one" "Question two"          # several questions, run one after another
python agent.py "Compare classical physics with quantum physics" --steps 3 --log run_3.txt
python agent.py --file questions.txt                   # long run, see the note below
```

| Option | Meaning |
|---|---|
| `--steps N` | Hard step limit (default 8) |
| `--log NAME` | Log file name, saved next to `agent.py` (default `results.txt`) |
| `--file NAME` | Text file with one question per line (`#` starts a comment line) |

The log is appended to on every run, so one file can hold several runs.

## Safeguards

| Requirement | How it is enforced | Where it shows in the logs |
|---|---|---|
| Chooses between at least two tools | The model returns tool calls for `web_search` and `fetch_page` | Runs 1, 2, 3 show `MODEL CHOSE TOOL` for both tools |
| Hard step limit | `route` sends the graph to `finalize` once `steps >= max_steps`; `execute_tool` also refuses tools past the limit; failed calls are counted; LangGraph `recursion_limit=50` is a second guard | Run 1 stops at 8/8, Run 3 at 3/3 |
| No infinite loops | Step budget plus stop after 3 pages read | Every run terminated |
| Claims traceable to fetched pages | Quotes must appear verbatim in the fetched text (case and spacing ignored, minimum 40 characters, no duplicates); each answer line must end with a valid `[S<n>]` tag | `KEEP` and `DROP` lines in Stage 4, `Citation check passed` in Stage 6 |
| Failed or empty results handled | Tool errors become a message the model sees, the step is still counted, the agent tries another page | HTTP 403, timeouts, a dropped connection and rate limits in the runs below |
| Unknown tools rejected | `run_tool` returns `Unknown tool: <name>` and runs nothing | Covered by a test |
| Only searched URLs can be fetched | A URL must appear in earlier search results, must start with `http(s)`, and the same page is never fetched twice | Covered by tests |

---

## Example Run 1: Successful research, with recovery on the way

**Question:** What causes tides on Earth? (step limit 8, every model call answered by `recursive/flint-v1.1:free`)

```
Step 1  web_search  "What causes tides on Earth"                      ok
Step 2  web_search  "causes of tides moon sun gravitational pull NOAA" ok
Step 3  fetch_page  noaa.gov/education/.../tides                      FAILED  read operation timed out
Step 4  fetch_page  noaa.gov/jetstream/ocean/tides                    FAILED  read operation timed out
Step 5  fetch_page  oceanservice.noaa.gov/.../moon_made_me.html       ok -> S1
Step 6  web_search  (rephrased query)                                 ok
Step 7  fetch_page  oceanservice.noaa.gov/.../ups_downs.html          ok -> S2
Step 8  web_search  (rephrased query)                                 ok
The model then asked to fetch science.nasa.gov/moon/tides. Not run: step limit reached.
RESEARCH DONE: 2 page(s) read, 8/8 steps used
```

**Quote verification:** S1 kept 3 of 3 quotes. S2 dropped 1 (a repeat of an S1 quote) and kept 2.

**Final answer**

```
Tides are the periodic rising and falling of ocean waters. [S1]
Tides are caused by the gravitational forces of the sun and moon. [S1]
The moon's effect is about twice that of the sun because the moon is closer to the Earth. [S1]
Ocean waters on the closer side of the Earth experience a greater gravitational pull from the moon than waters on the opposite side. [S1]
The sun also exerts a gravitational force on ocean waters. [S2]

[S1] https://oceanservice.noaa.gov/education/tutorial_tides/lessons/moon_made_me.html
[S2] https://oceanservice.noaa.gov/education/tutorial_tides/lessons/ups_downs.html
```

Each source also lists its verified quotes and a `llama3.2` summary written from those quotes only.

**What this run shows:** the model chose both tools itself (no `PYTHON CHOSE` line). Two timeouts were recorded, counted against the budget and worked around. The step limit stopped the run while the model wanted another page. Total time: 573 s. Tool calls: 8 attempted, 6 succeeded, 2 failed.

---

## Example Run 2: Tool failure recovery

**Question:** How do children acquire their first language? (step limit 8, main model `recursive/flint-v1.1:free`)

```
Step 1  web_search  ok
Step 2  web_search  ok
Step 3  web_search  ok
Step 4  fetch_page  en.wikipedia.org/wiki/First_language_acquisition  FAILED  403 Forbidden
Step 5  web_search  ok
Step 6  web_search  FAILED  connection aborted, remote end closed connection
Step 7  web_search  ok (rephrased)
Step 8  fetch_page  static.hlt.bme.hu/.../Language_acquisition.html (a mirror of the Wikipedia article)  ok -> S1
RESEARCH DONE: 1 page(s) read, 8/8 steps used
```

**Final answer**

```
Language acquisition usually refers to first-language acquisition. [S1]
First-language acquisition studies infants' acquisition of their native language. [S1]
Speech perception always precedes speech production. [S1]
The gradually evolving system by which a child learns a language is built up one step at a time. [S1]
It begins with the distinction between individual phonemes. [S1]
The capacity to successfully use language requires one to acquire a range of tools including phonology, morphology, syntax, semantics, and an extensive vocabulary. [S1]
```

**What this run shows:** a blocked page (403) and a failed search were both recorded and counted, and the agent found another route (a mirror of the same article) instead of crashing or making up an answer. Total time: 575 s. Tool calls: 8 attempted, 6 succeeded, 2 failed.

**Weakness shown:** the answer rests on a single source, so it is thinner than Run 1.

---

## Example Run 3: Hard step limit

**Question:** Compare classical physics with quantum physics, with `--steps 3`. This run used only `llama3.2` (the OpenRouter key was switched off because the free daily limit was used up, see the additional runs).

```
Step 1  web_search  "classical physics vs quantum physics"                 ok
Step 2  fetch_page  thelifesciencesmagazine.com/physics-vs-quantum-physics  ok -> S1
Step 3  fetch_page  sciencenewstoday.org/quantum-physics-vs-classical-...   ok -> S2
RESEARCH DONE: 2 page(s) read, 3/3 steps used  (the step limit was reached)
```

The model chose all three tools itself. After step 3 no further tool could run.

**Quote verification:** 3 quotes kept from each page, all found verbatim on the page.

**What happened next:** `llama3.2` was asked to write the combined answer, but both of its attempts started with a chatty line ("Here is a short answer...") that has no source tag. The citation check rejected both attempts, so the agent did **not** print an unchecked answer. It printed the verified evidence only:

```
(No checked combined answer. Showing the verified evidence only.)

[S1] https://thelifesciencesmagazine.com/physics-vs-quantum-physics
- "Quantum physics, or quantum mechanics, is the branch of physics that describes the strange and unpredictable behaviors of ..." [S1]
- ...
[S2] https://www.sciencenewstoday.org/quantum-physics-vs-classical-physics-what-is-the-difference
- "The central difference is that classical physics generally describes physical quantities as continuous and objects as ..." [S2]
- ...
```

**What this run shows:** the budget stopped the agent at exactly 3 tool actions, and a failed citation check fell back to evidence instead of an unverified answer. Total time: 261 s.

---

## Additional runs

| Question | Setup | Result |
|---|---|---|
| What is the difference between saturated and unsaturated fats? | Flint, 8 steps | **Insufficient evidence.** 6 searches, then two pages (Wikipedia, Northwell) returned 403. No page was read, so nothing was answered. The model asked for a third page, which was not run because the limit was reached. 111 s. |
| How SQL Injection is prevented | `llama3.2`, `--steps 3`, run twice | **Insufficient evidence** both times. Step 1 searched. The model replied with text instead of a tool call, so Python fetched a result (`PYTHON CHOSE`); that page and the next both returned 403. The model's next fetch was refused because 3/3 steps were used. 35 s and 84 s. |
| What are the limitations of RAG | Flint and all fallbacks | All four models returned `429 free-models-per-day` before any step ran. The run printed "Insufficient evidence" with 0 steps used. 54 s. See Limitations. |

An earlier version of the agent (before the local summaries were added) answered *What are the limitations of RAG?* from 3 verified pages after a Medium 403, so the same behaviour held on a technical topic. That log is not part of the final code's results.

## Testing

```powershell
python -m pytest .\test_agent.py -v
```

The tests replace the model and the tools with scripted fakes, so they need no internet, API keys or Ollama. They check: the step limit holds, an unknown tool name is rejected, a failed fetch is recorded and produces no source, the same page is not read twice, and the citation check accepts valid tags and rejects invalid ones.

**Latest test run:** 5 tests collected, 5 passed, 0 failed (4.65 s).

```text
test_agent.py::test_step_limit PASSED
test_agent.py::test_unknown_tool PASSED
test_agent.py::test_failed_fetch_is_recorded PASSED
test_agent.py::test_same_page_not_read_twice PASSED
test_agent.py::test_citation_check PASSED
5 passed in 4.65s
```

## Limitations

- **Fetch success depends on the website.** Wikipedia, Medium, Quora, Northwell and others returned 403 to the scripted request even with a browser-style header, and NOAA timed out twice in Run 1. Two runs ended with no page read.
- **The model can waste its budget on searches.** The saturated-fats run used 6 of 8 steps on searches. `llama3.2` sometimes answers with text instead of a tool call, which is why `PYTHON CHOSE` exists. Those fetches are the code's choice, not the model's.
- **"Insufficient evidence" does not say why.** The same message appears when evidence is missing and when the model service is unavailable, as in the rate-limit run. Check the lines above it in the log.
- **Verified quotes prove the words are on the page, not that they support the claim.** Some kept quotes are weak, for example a generic sentence from a page introduction. The final answer lines and the `llama3.2` summaries are model-written from those quotes; the citation check only confirms each line carries a valid tag. The summaries are not verified.
- **Page text is cut to 4,000 characters,** so facts later in a long page are never seen. Some extracted text still includes navigation links (see S2 in Run 1).
- **Free model limits.** OpenRouter's free models have a daily request limit, and the free list changes over time.
- **Slow.** Runs took between 35 s and 575 s.
- **Not safe to expose publicly yet.** Fetching follows redirects and has no private-address blocking, content-size limit or per-host rate limit. Do not put it behind a public API as it is.

## Future improvements

- Report model or rate-limit failures separately from "insufficient evidence".
- Skip sites that block scripted requests, or try a second fetch method.
- Check that each quote entails its claim (for example with a second model or human review).
- Block private IP addresses and limit response size and redirects before any public deployment.
- Compare against a fixed Search, Fetch, Summarize workflow on tool calls, latency and citation correctness.
- Add a FastAPI endpoint.
