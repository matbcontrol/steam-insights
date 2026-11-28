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
| Gemini 3.5 Flash-Lite, zero-shot | 0.677 | 0.701 | 0.800 | 0.854 | 0.571 | 0.667 | 0.494 |

The keyword rules behind the `complaint_topics` tool are weak on monetization and content, so topic shares in the agent's answers are rough. Gemini zero-shot is better on every topic; labelling the 200 reviews took 8 requests, $0.012 at paid prices. Content is the hardest topic for both, partly because the label covers praise as well as complaints about the amount of content. `notebooks/lora_topics.ipynb` fine-tunes Qwen2.5-0.5B with LoRA (PyTorch, PEFT, free Kaggle T4) on 3 000 reviews labelled by the cloud model, and `scripts/eval_topics.py` puts it next to the rules and the cloud model on the same 200 reviews.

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

`scripts/eval_qa.py run <ollama|gemini>` runs the agent. The 38 questions with a numeric, topic or date reference are graded by rules (`steam_insights/grading.py`): the answer has to contain the expected percentages within one point, the expected topic with its share next to it, or every release date in any common format. `scripts/eval_qa.py judge <provider>` sends all 58 answers to Gemini 3.1 Flash-Lite with the reference and its key facts. The judge is not the model under test. A stronger judge (Gemini 3.6 Flash) was the plan, but the free tier allows it 20 requests a day. How far the judge can be trusted is checked on the 38 rule-graded questions, where both grades exist.

## Agent results

Qwen2.5-3B (Q4, Ollama 0.40) runs on the laptop CPU, Gemini 3.5 Flash-Lite through the API. Both use the same tools, retrieval and prompt, one run per version. Qwen runs at temperature 0. Gemini 3.5 Flash-Lite ignores the temperature setting (the API warns that the model has fixed sampling), so its answers are not deterministic between runs. Retrieval and reranking run locally in both cases and are part of the latency.

| | Qwen2.5-3B, local | Gemini 3.5 Flash-Lite |
|---|---|---|
| Rule-graded accuracy, 38 questions | 0.895 | 0.895 |
| patch_change / complaint_topic / patch_list | 1.00 / 0.73 / 1.00 | 1.00 / 0.80 / 0.88 |
| Judge accuracy, all 58 | 0.509 | 0.793 |
| Judge accuracy, 20 qualitative | 0.05 | 0.63 |
| Qualitative questions where it searched reviews | 10 of 20 | 20 of 20 |
| Citations / pointing to a review the tools returned | 2 / 0 | 41 / 41 |
| Empty answers | 0 | 4 |
| Latency p50 / p95 | 13.1 s / 43.1 s | 2.2 s / 10.9 s |
| Tokens in / out, 58 questions | 107 440 / 9 577 | 115 344 / 9 209 |
| Cost of 58 questions | $0 API, CPU time | $0.058 at paid prices |

Judge cost was $0.007 per run of 58 answers. All runs used the free tier.

What this says:

- On questions that come down to one tool call and reading numbers off the result, the local 3B model matches the cloud model: 0.895 each by the rules. Its typical miss on topic questions is quoting the share from the week before the patch.
- On open questions the gap is large. Qwen searched the reviews in half of them and mostly answered from patch statistics. Its two citations both point to reviews the tools never returned. Gemini searched every time and all 41 of its citations are real.
- Gemini returned an empty answer with no tool call on 4 questions in this run (none in the previous run). They count as wrong and cost it 0.10 of rule accuracy. A retry on empty output would fix this and is not in the measured code.
- Qualitative judge scores moved between runs (Gemini 0.70 in v1, 0.63 in v2) with no change that touches those questions. With 20 questions one question is 0.05, so treat these as rough.

### What changed between v1 and v2

In v1 `compare_patch` returned two positive shares for each week: Steam's count for the whole window and the share in the stored sample, which is capped at 800 reviews. Both models quoted both numbers, and the judge marked the answers as contradictory. v2 returns one share, Steam's, and keeps the sample only for complaint topics. The question set did not change. This fix was made after reading v1's errors, so the v2 gain is an upper estimate until it is checked on new questions.

| | Qwen v1 | Qwen v2 | Gemini v1 | Gemini v2 |
|---|---|---|---|---|
| Judge accuracy on patch_change | 0.40 | 0.63 | 0.43 | 1.00 |
| Judge agrees with rules (38 questions) | 26 | 31 | 22 | 37 |

Before v1 there was one more fix: `compare_patch` first took only a patch id, and Qwen guessed ids instead of calling `list_patches`. It now accepts a game plus a version, date or title fragment and lists the known patches on a miss.

## Not measured yet

- Langfuse traces. The callback is wired in and runs when keys are set; no traced run yet.
- The LoRA classifier on the 200 hand-labelled reviews. Training labels exist: 2 600 reviews labelled by Gemini 3.5 Flash-Lite ($0.15 at paid prices). The free tier's 500 requests a day ran out before the last 400. The notebook was checked end to end on CPU with 32 reviews; the T4 run is pending.
- A second run of each configuration, to see how much the numbers move.

## Run it

```
uv sync
uv run python scripts/fetch_data.py      # ~5 min, cached
uv run python scripts/build_index.py     # ~40 min on a laptop CPU
uv run python scripts/eval_retrieval.py
uv run uvicorn steam_insights.api:app    # POST /search, POST /ask, GET /patches
```

Copy `.env.example` to `.env` for the cloud model and Langfuse. `docker compose up` starts the API with Qdrant and Ollama as separate services. Tests use a six-review corpus with fake models and need no network: `uv run pytest`.
