# steam-insights

Answers questions about what players say in Steam reviews, and how that changed after a patch. A LangGraph agent searches 10 979 English reviews of 8 games with hybrid retrieval (Qdrant vectors plus BM25, then a cross-encoder reranker), compares the week before and after each major patch and counts complaint topics. Every answer cites the reviews it used, and every citation is checked against what the tools actually returned.

The same set of 58 questions runs through a local Qwen model in Ollama and through a cloud Gemini model, so the choice between them is measured on accuracy, cost and latency.

## Data

Two genres, four games each. Free-to-play live service: Marvel Rivals, The First Descendant, Once Human, THE FINALS. Paid co-op survival: HELLDIVERS 2, Palworld, Lethal Company, Valheim.

For every game `scripts/fetch_data.py` takes the two longest patch announcements of the last year from `ISteamNews/GetNewsForApp` (Lethal Company had one) and downloads English reviews written 7 days before and 7 days after each patch from `IUserReviewsService/GetAppReviews`. That gives 15 patches and 30 review windows. The whole download took 195 requests at one request per 1.5 s, and raw pages are cached on disk, so a rerun costs nothing.

| Game | Reviews kept |
|---|---|
| HELLDIVERS 2 | 2 224 |
| Marvel Rivals | 1 912 |
| Palworld | 1 588 |
| Valheim | 1 549 |
| THE FINALS | 1 440 |
| Once Human | 1 238 |
| Lethal Company | 771 |
| The First Descendant | 257 |

A window is capped at 800 reviews, and 9 of the 30 windows hit the cap. For sentiment the agent therefore reports Steam's own counts for the whole window (`query_summary` over the date range), and uses the stored sample only for topics and quotes. Reviews shorter than 20 characters are dropped.

The old store endpoint `store.steampowered.com/appreviews/<appid>?json=1` was switched off on 22 October 2026 and now redirects to the store front page. The WebAPI method that replaced it needs no key, takes `filter` as a number (1 means newest first) and accepts `date_range_start` / `date_range_end`, which is what makes the before and after windows possible.

The clearest case in the data: in the week after HELLDIVERS 2 patch 7.2.0 (20 October 2026) the share of positive English reviews fell from 75 % of 793 reviews to 17 % of 6 037. Reviews in that window are about the new kernel-level Easy Anti-Cheat, broken mods and a game that no longer launches.

## Retrieval

58 queries, each a hand-written paraphrase of one randomly sampled review, searched within that review's game. The source review is the only relevant document, so another review saying the same thing counts as a miss and the scores are a lower bound. CPU only (Ryzen 7 5700U), embeddings `bge-small-en-v1.5`, rerank pool of 30.

| Mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 | p50 latency |
|---|---|---|---|---|---|---|
| BM25 | 0.621 | 0.828 | 0.828 | 0.845 | 0.712 | 26 ms |
| Dense (Qdrant) | 0.500 | 0.707 | 0.776 | 0.879 | 0.623 | 177 ms |
| Hybrid (RRF) | 0.603 | 0.759 | 0.810 | 0.879 | 0.695 | 205 ms |
| Hybrid + bge-reranker-base | 0.534 | 0.776 | 0.879 | 0.914 | 0.667 | 12.6 s |
| Hybrid + ms-marco-MiniLM-L-6 | **0.776** | **0.845** | **0.897** | **0.948** | **0.827** | 2.7 s |

What this says:

- BM25 alone beats dense search on this data. Reviews are short and full of game words (warbond, EAC, Onslaught, team-up) that a small general embedding model does not separate well.
- Fusion without a reranker sits between the two and adds recall at depth 10.
- The small MiniLM cross-encoder gives the biggest gain, +0.13 MRR over hybrid, and becomes the default. bge-reranker-base costs 12.6 s per query on this CPU and improves recall at 5 and 10 while hurting the first position, so on this hardware it is the wrong trade.
- With 58 queries one query is 1.7 points of hit@k, so differences of a few points between the first three rows are noise.

## Complaint topics

Five topics: bugs, balance, monetization, performance, content. A review may carry several or none. The test set is 200 reviews (two thirds negative), labelled by hand and kept out of all training.

| Classifier | macro F1 | micro F1 | bugs | balance | monetization | performance | content |
|---|---|---|---|---|---|---|---|
| Keyword rules (current tool) | 0.488 | 0.522 | 0.603 | 0.633 | 0.333 | 0.556 | 0.314 |

The keyword rules behind the `complaint_topics` tool are weak on monetization and content, so topic shares in the agent's answers are rough. `notebooks/lora_topics.ipynb` fine-tunes Qwen2.5-0.5B with LoRA (PyTorch, PEFT, free Kaggle T4) on 3 000 reviews labelled by the cloud model, and `scripts/eval_topics.py` puts it next to the rules and the cloud model on the same 200 reviews.

## Agent

LangGraph loop: the model either calls a tool or answers, at most 8 steps.

```
question ──> agent (Qwen in Ollama | Gemini) ──tool call──> tools ──┐
                ^                                                   │
                └───────────────────────────────────────────────────┘
tools: search_reviews (hybrid + rerank, filters by game, dates, verdict)
       list_patches, compare_patch (Steam window counts + sample topics)
       complaint_topics (share of negative reviews per topic)
answer ──> citations [r:<id>] checked against ids the tools returned ──> URLs
```

Every call goes through a Langfuse callback when keys are set, which records the trace, tokens, cost and latency per request.

## Question set

`eval/qa.jsonl`, 58 questions:

| Type | Count | Reference answer |
|---|---|---|
| patch_change | 15 | computed from Steam window counts |
| complaint_topic | 15 | computed from the topic tool |
| patch_list | 8 | official announcements |
| qualitative | 20 | written by hand after reading the cited reviews |

`scripts/eval_qa.py <ollama|gemini>` runs the agent and grades each answer with a different, stronger model (Gemini 3.6 Flash) that sees the reference and its key facts. It reports accuracy, citation validity, p50 / p95 latency and cost per question.

## Not measured yet

- Agent accuracy, cost and latency for local Qwen2.5-3B against Gemini 3.5 Flash-Lite on the 58 questions.
- Langfuse traces of those runs.
- The LoRA classifier and the cloud model on the 200 hand-labelled reviews.

## Run it

```
uv sync
uv run python scripts/fetch_data.py      # ~5 min, cached
uv run python scripts/build_index.py     # ~40 min on a laptop CPU
uv run python scripts/eval_retrieval.py
uv run uvicorn steam_insights.api:app    # POST /search, POST /ask, GET /patches
```

Copy `.env.example` to `.env` for the cloud model and Langfuse. `docker compose up` starts the API with Qdrant and Ollama as separate services. Tests use a six-review corpus with fake models and need no network: `uv run pytest`.
