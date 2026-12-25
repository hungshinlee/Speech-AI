<!-- 此檔由 scripts/build_weeks.py 從課程大綱過濾產生，請勿直接編輯。大綱正本在 private repo（$COURSE_OUTLINE），改完請重跑腳本。 -->

## The Latency Budget: The Course's Shared Coordinate System

Week 1 introduces the diagram below; each later week fills in what its module contributes.

Human turn transitions are a distribution, not a single mean. Across ten languages on five continents, informal conversation follows one norm — *minimal gap, minimal overlap*. From the end of a yes/no question to the start of the answer, the most common value is 0, the median is 100 ms and the mean 208 ms, and each language's own average stays within about a quarter of a second of that mean. In all ten, an answer that confirms what was asked comes sooner than one that does not (Stivers et al., *PNAS* 106(26): 10587–10592, 2009), and listeners read the extra wait as meaning (W12). The engineering target for "natural" comes from that distribution, not from any one of those numbers.

Each cell holds the time that elapses **after** the user stops speaking — not the module's total processing time. A streaming ASR has already consumed most of the utterance by then; counting that work again inflates the whole budget by an order of magnitude.

The template is cascade-shaped. A native full-duplex model has no endpoint-detection cell and no ASR tail: it emits on every frame. The budget stops fitting in W13, and that is the definition of full duplex rather than a flaw in the table.

```
user stops speaking
      ──▶ [endpoint detection] ──▶ [ASR tail]
      ──▶ [LLM prefill + first token]
      ──▶ [TTS first packet] ──▶ [playout buffer]
      ──▶ user hears
```
