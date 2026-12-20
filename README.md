# Financial Research Agent

A command-line agent that answers questions about Apple using its 10-K filing (fiscal year 2026) and live web search. It shows its plan and every tool call, and cites the page or web address behind each claim.

**Demo video (12 min):** [Watch the walkthrough](https://youtu.be/x2upk1I3Ohg)

## Setup

Requires Python 3.12 or 3.13 (`onnxruntime`, needed by chromadb, has no build for 3.15 yet).

1. Clone the repository
2. Install dependencies, ideally in a virtual environment: `pip install -r requirements.txt`
3. The 10-K is included as `data/apple_10k_2026.htm` ([source](https://www.sec.gov/Archives/edgar/data/0000320193/000032019326000026/aapl-20260926.htm))
4. Copy `.env.example` to `.env` and add your API keys:
   - `GEMINI_API_KEY`, from [Google AI Studio](https://aistudio.google.com) ("Get API key")
   - `TAVILY_API_KEY`, from [tavily.com](https://tavily.com)
5. Run: `python src/main.py`

The first run embeds the filing and saves the index in `.index/`. Later runs reuse it.

If Gemini embeddings hit a quota limit, set `EMBEDDING_PROVIDER=local` in `.env` to embed on your own computer with a small model (an 80 MB download on first use).

## How to Run Test Queries

```bash
python src/main.py --test-queries                                # both required queries, full output
python src/main.py "What is Apple's current stock price?"        # any single question
python src/main.py                                               # interactive; type "exit" to quit
```

Real output for both queries is in [example_outputs.md](example_outputs.md).

Add `--verbose` for detailed logs.

Automated tests:

```bash
pytest                                                           # offline: no keys, no quota
RUN_LIVE_TESTS=1 pytest tests/test_queries.py -m live -s         # both queries and a P/E comparison, real APIs
```

## Architecture Overview

```
question
   |
   v
 1. Plan ............ Gemini lists its steps, which are printed
   |
   v
 2. Tool loop ....... Gemini requests tools; agent.py runs them and returns the results
   |      |-- document_qa .......  10-K search: Chroma vectors + BM25 keywords
   |      |-- document_outline ..  10-K headings of a section, in order
   |      |-- tavily_search .....  live web search
   |      `-- calculate .........  exact arithmetic, plain Python
   v
 3. Answer check .... figures and citations must come from tool results;
   |                  if not, one round of correction, then a visible warning
   |
   v
answer + source links
```

**How tools are registered.** Each tool is a `Tool` object (`src/tools/base.py`) with a name, a description, a JSON schema and a Python function. `src/main.py` creates them and passes the list to the agent, which declares them to Gemini. Adding a tool needs no change to the agent.

**How the agent picks a tool.** Gemini chooses, using function calling. It is guided by the tool descriptions and the system prompt: facts Apple reported come from the 10-K, anything current or about another company comes from the web. The loop ends when Gemini answers in text, or after 8 rounds, when it must answer with what it has.

**How information flows.** Each passage or web page a tool returns gets an id such as `S3`. Gemini cites only these ids, and code replaces them with the section, page and link. Page numbers are therefore never written by the model.

**How answers are checked.** Before an answer is shown, code compares every money amount, percentage and decimal with the tool results (`src/utils/number_check.py`) and looks for missing or unknown citations. In testing, the model sometimes altered a digit of Apple's revenue while citing the right page, and this catches it. The calculator likewise refuses inputs that no tool returned. A faulty answer goes back once for correction, and any figure that still has no source, or an answer that cites none, is flagged to the reader. The check proves that a figure and a source were retrieved, not that they are used correctly, so the links are there to check.

**Where prompts are stored.** All prompts are text files in `prompts/`: the system prompt, tool descriptions, examples, and short prompts for planning, the step limit and corrections.

### How the 10-K is processed

| Question | Approach |
| --- | --- |
| Tables vs. text | Tables become Markdown with their headers, years and units, and are never split. Split cells such as `$` + `45,765` are rejoined. |
| Section context | Each chunk stores its Item, Note, headings and page. The same path is put in front of the text before it is embedded. |
| Chunk size | Up to 500 tokens (estimated), cut between paragraphs and never across headings. See the comparison below. |
| Related chunks | Chunks link to their neighbours. When the top hit's section was cut in two, the adjoining part is returned too. |
| Narrative and tables | A commentary hit brings the table under the same heading, so "R&D expense increased" arrives with the amounts. |
| Cross-references | "Note 8", "Item 1A" and internal links are resolved, and the best matching passage behind them is added (one hop, two at most). |

`tests/eval_chunk_size.py` compares chunk sizes on 15 questions whose correct passage is known. With the local embedding model (all-MiniLM-L6-v2):

| Max tokens | Right passage in top 5 | Mean reciprocal rank | Tokens returned |
| --- | --- | --- | --- |
| 300 | 13/15 | 0.68 | 917 |
| **500** | **14/15** | **0.76** | **1,176** |
| 800 | 14/15 | 0.77 | 1,367 |
| 1,000 | 14/15 | 0.80 | 1,517 |

With Gemini embeddings, 500 and 800 both found 14/15, with 1,365 and 1,655 tokens returned. 500 finds as many passages as the larger sizes while sending less text. The set is small, so this is a sanity check and not a benchmark.

### Bonus features

When a question uses one of these, the terminal shows it in yellow, for example `[Bonus 3: Planning Step]`.

1. **Structured tables:** `src/utils/tables.py`
2. **Page-level citations:** pages come from the filing's printed footers; links open the cited place on sec.gov
3. **Planning step:** `_make_plan` in `src/agent.py`
4. **Cross-references:** `_follow_references` in `src/tools/document_qa.py`

### My own bonus: an independent AI tester

`/quiz-app` is a [Claude Code](https://claude.com/claude-code) skill, included in `.claude/skills/quiz-app/`. Claude reads the 10-K, invents its own questions, types them into the running app and judges the answers. The app runs on Gemini, so its model never grades its own work.

To try it (macOS with the built-in Terminal app, and Claude Code installed):

1. Finish the setup above and check that `python src/main.py` works
2. In another terminal, run `claude` in the repository folder
3. Type `/quiz-app`

macOS may ask for permission to control Terminal. Each batch has 10 questions: 6 about the 10-K, 2 that need the web and 2 that need both. They include calculations, facts that are not in the filing, and sometimes typos or false premises. Claude works out the expected answer before it asks, checks that the app chose the right tools, and only reports: it never changes the app. Results are saved in `quiz_log.txt`. A batch uses your Gemini, Tavily and Claude quotas.

In my runs on December 18, 2026, with an earlier version that asked mostly about the 10-K, 28 of 36 questions passed. Two answers had a wrong detail, two took over 60 seconds, two were cut off when the app was suspended, and two were never judged.

### When something goes wrong

- Temporary API errors are retried, waiting as long as Google asks, and a stalled request is abandoned after 50 seconds.
- If the main model (`gemini-3.8-flash`) is overloaded or out of free quota, a backup (`gemini-3.5-flash-lite`) takes over for the rest of the session and a message says so. Both can be changed in `.env`.
- A bad key gives a clear message.
- A failed tool is reported to Gemini, which answers what it can and says what is missing.
- If query embeddings fail, search continues with keywords only.
- If neither source has the information, the agent is told to say so and not to guess.

### Security

The model's output and web pages are treated as untrusted. The calculator parses expressions and never runs them as code, all tools are read-only, API keys never enter a prompt, and the system prompt tells the model to ignore instructions found in web results. Prompt injection cannot be ruled out completely, so web claims always show their source.

## Dependencies

- **google-genai:** Google's official SDK. The agent loop is written directly on it, without LangChain, to keep every step visible.
- **chromadb:** vector database that runs inside the program and saves to a folder, so there is no server to set up.
- **rank-bm25:** keyword search, which complements vectors on exact terms such as "Note 8".
- **lxml:** fast HTML parsing that copes with the filing's XBRL tags.
- **tavily-python:** official client for the required web search API.
- **python-dotenv:** loads keys from `.env`.
- **pytest:** tests.
- **requests, httpx2:** used by the Tavily and Gemini clients; listed because their errors are handled here.
- **tokenizers:** pinned below 1.0 because chromadb 1.5.9's local embedding model does not work with newer versions.
