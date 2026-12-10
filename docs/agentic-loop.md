# The agentic ask loop

How `Paperbook.ask` (in `src/paperbookai/core.py`) answers a question. The model finds its own excerpts by calling one tool, `search_notebook`, in a loop that is capped at 4 searches. For how the prompts and the answers were scored, see [prompt-evaluation.html](prompt-evaluation.html).

## Why a loop instead of retrieve-then-answer

A fixed pipeline retrieves once, with the user's words, and then answers. That breaks down in two cases:

- **Multi-part or comparison questions.** One query rarely lands on both topics. With a tool, the model can search for each part on its own.
- **A weak first query.** Follow-up questions such as "and what about the second one?" need rewriting before they can be embedded. Here the model writes the query itself, so there is no separate rewrite step and no retrieval before its first reply.

The loop is bounded: one tool, at most 4 searches, only the open notebook. It cannot fetch anything from outside the notebook.

## The tool

Defined as `SEARCH_TOOL` in `ask.py`:

```json
{
  "name": "search_notebook",
  "description": "Search the notebook's documents. Returns the most relevant excerpts, each with a number like [S1], its file and its pages. Call it again with a different query when the excerpts do not answer the question or the question has several parts.",
  "input_schema": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "What to look for, written as a short standalone question or phrase."
      }
    },
    "required": ["query"]
  }
}
```

`run_search` embeds the query and takes the top 5 chunks (`TOP_K`) from the open notebook. If the best similarity is below the 0.25 cutoff, the result is "No relevant passages were found in this notebook for that query." Otherwise each hit comes back as `[S<n>] <file>, page(s) <a>-<b>` followed by its text. A blank or non-text query, or a tool with any other name, gets a `tool_result` with `is_error` set instead of a search.

## The rounds

```mermaid
sequenceDiagram
    participant U as CLI
    participant C as Paperbook.ask
    participant M as claude-sonnet-5-5
    participant R as Retriever

    U->>C: question
    Note over C: Empty notebook: reply "not found" with no model call
    C->>M: system + last 3 turns + question, tool listed
    M-->>C: tool_use search_notebook(query)
    C-->>U: SearchStarted(query)
    C->>R: embed query, top 5, cutoff 0.25
    R-->>C: numbered excerpts or "No relevant passages"
    C->>M: assistant reply unmodified + tool_result
    M-->>C: tool_use (another query) or text
    Note over C,M: Repeat up to 4 searches
    C->>M: final round: tool still listed, tool_choice none
    M-->>C: text answer with [S<n>] markers
    C-->>U: TextDelta...
    C->>C: save answer + citations
    C-->>U: AnswerSources, AnswerDone
```

Details that matter:

- The model's own reply goes back unmodified, thinking blocks included, followed by a user message holding the `tool_result` blocks. Several `tool_use` blocks in one reply are all answered.
- Text streams to the user in every round. Text from separate rounds is joined with a blank line.
- A `tool_use` past the limit, even within one reply, gets an error result ("the search limit is reached") instead of running.

## The search cap and the forced final round

`MAX_SEARCHES` is 4. The loop runs at most 5 model calls: up to 4 rounds that may search, plus a last call that must answer. On that last call the request sends `tool_choice: {"type": "none"}`.

The tool is still listed on that call because the API requires the tool definition to be present whenever the message history holds `tool_use` blocks. Removing it would fail the request, so the app forbids it with `tool_choice` instead. If the model still tries to search on that call, the stop reason is `tool_use`, which is not a clean stop, and the answer is cut off (not saved).

## Citation numbers: `SeenChunks`

Several searches feed one answer, so `[S<n>]` cannot be a chunk's rank in one search. `SeenChunks` numbers each chunk in the order it is first seen in this answer, shared across all searches. A chunk found again keeps its first number. After the loop, `parse_citations` maps the markers in the final text back to chunks. Markers that match no chunk are ignored.

An answer with no valid marker is flagged `uncited` and still saved, unless the last reply was "not found".

## "Not found" is judged on the last reply

`is_not_found` is applied only to the text of the last reply, not the whole answer. Earlier rounds can hold a preamble, so judging the joined text would miss a refusal that follows one. It also keeps a preamble from hiding an uncited answer.

A notebook with no documents skips the model entirely and replies "not found in this notebook".

## Cut-off handling

An answer is not saved or shown as complete when:

- the final reply has `stop_reason == "max_tokens"` (the answer limit is 2048 tokens);
- the final reply has any other stop reason that is not a clean stop, such as the model asking to search on the forced round;
- all rounds together produced no text ("The model returned no answer.").

Each case raises `AnswerCutOff`, and nothing is written to the chat.

## Ctrl+C and errors

The answer and its sources are saved only after the stream finishes, in one step. Ctrl+C makes the CLI close the `ask` generator and never resume it. Nothing is saved: not the answer, not the question. The same holds for a Fuel iX error partway through. Text already on screen stays on screen, but the chat history does not contain that exchange. An exchange that was already saved keeps its outcome if the generator is closed afterwards.

## Cost

Every question with documents costs at least two Sonnet calls: one that searches and one that answers, even for a question outside the documents. A multi-part question can use up to 5 calls (4 searches plus the final answer), plus one embedding call per search. The short-circuit for an empty notebook is the only path with no Claude call.

## Evidence

Scores for the agent loop on the 10 hard cases, one run, graded by `claude-opus-5-5` on a 1 to 5 scale:

| Criterion | Score |
| --- | --- |
| Grounded | 4.88 |
| Correct | 4.88 |
| Focused | 4.25 |
| Refusal | 5.00 |

7 of 8 answerable cases were right and 2 of 2 out-of-scope cases were refused.

How to read this:

- It is one run on 10 cases, so it is within noise of the older prompt-on-saved-excerpts setup. The measured gain over that setup is nil. The benefit is flexibility: several searches for multi-part questions, and no rewrite step.
- The grader is a model, not a person.
- The eval lives in `tests/test_agent_eval.py`. It is opt-in and paid (`PAPERBOOKAI_LIVE=1`). It records scores and asserts nothing about them.

### What is verified, and how

- **Verified against a fake only:** the loop mechanics, including the forced final round with `tool_choice: none` and the tool still listed, the search cap, error results, the cut-off paths and the "nothing saved" paths. `tests/test_ask.py` and `tests/test_search_tool.py` use a scripted fake chat client. No test shows that the live Fuel iX endpoint accepts `tool_choice: none` with `tool_use` blocks in the history, or that the model obeys it. The live agent eval may never have reached that round, since most questions finish in fewer than 4 searches.
- **Verified live, once:** the end-to-end scores above, from a single run.
