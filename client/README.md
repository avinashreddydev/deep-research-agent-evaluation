# renux-client

Client for the deep research corpus API. It gives an agent three tools over a fixed corpus (`search`, `open`, `find`) and gives an evaluation harness the benchmark questions grouped by category.

It talks to a running corpus server (by default `http://127.0.0.1:8090`); it does not contain any corpus or benchmark data.

```bash
pip install renux-client
```

## Agent tools

```python
from renux import CorpusClient

client = CorpusClient(corpus="synthcomp_en")        # or "browsecomp_plus"

hits = client.search("Tim Tebow Broncos starting quarterback", topn=5)
for hit in hits:
    print(hit.url, hit.title, hit.snippet)

doc = client.open(hits[0].url)                       # full text of the document
found = client.find(hits[0].url, "Tebow")            # text around each match
```

`search` is hybrid by default. Pass `semantic_ratio=0` for keyword search or `1` for vector search, per call or once on the client.

### In a function-calling loop

`TOOLS` holds the three tool definitions, and `client.call` runs a tool call and returns text for the model:

```python
from renux import CorpusClient, TOOLS

client = CorpusClient(corpus="synthcomp_en")
response = llm.chat.completions.create(model=..., messages=messages, tools=TOOLS)
for call in response.choices[0].message.tool_calls or []:
    result = client.call(call.function.name, call.function.arguments)
    messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
```

Errors (a bad url, a missing argument, the server being down) come back as text starting with `error:`, so the model can correct itself.

## Benchmark questions

For the evaluation harness, not for the agent:

```python
from renux import DatasetClient

synth = DatasetClient("synthcomp_en")
for c in synth.categories():                         # bridge, temporal, star, container
    print(c.name, c.questions)
for q in synth.questions(category="bridge"):
    print(q.query_id, q.query)

bcp = DatasetClient("browsecomp_plus")               # grouped by number of gold documents
for q in bcp.questions(gold_docs=3, include_answers=True):
    print(q.query_id, q.answer, q.gold_docs)
```

Answers and the gold/evidence document urls are returned only with `include_answers=True`.
