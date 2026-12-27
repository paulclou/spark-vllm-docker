# DeepSeek V4.1 Flash 1214 on DGX Spark

## 2026-12-18 compatibility review

The [1214 snapshot](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
and [1017 snapshot](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)
have identical `config.json`, `tokenizer.json` and `tokenizer_config.json`
hashes. Their indexes list the same 96,085 tensor names and total tensor
size. The shard assignments changed for 256 vision tensors, and all 48
weight shard hashes differ. Use the full 1214 snapshot and its matching
disk Engram tables on every node. Keep 1017 artifacts separate for rollback.

The official recipes retain the [1017 settings](deepseek-v4.1-flash-1017.md) for
each topology, including B12X, seven DSpark speculative tokens, automatic
KV sizing, a 1,048,576-token context and five images per request. TP3
allows two active sequences and TP4 allows eight. These are scheduling
limits. Available KV memory determines how much context requests can share.

The [1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214#prompt-encoding)
designates the Python encoder as authoritative and includes a reference
Jinja template. All three recipes use `--tokenizer-mode deepseek_v41` with the
matching reasoning and tool parsers, as in the [vLLM recipe](https://github.com/vllm-project/vllm/pull/74276).
The [1214 encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md)
treats literal special-token spellings in user text and tool results as
ordinary text. The [B12X tokenizer inspected](https://github.com/local-inference-lab/vllm/blob/8244d1c44348ae8a5bbfc9f1b607021652283ed4/vllm/tokenizers/deepseek_v41.py#L101-L114)
tokenizes the rendered prompt as a whole. Verify this edge case against the
reference encoder before relying on identical token IDs.

## Four-Spark abliterated checkpoint

The [mrfakename snapshot](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated/tree/3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7)
matches official 1214 on model config, tokenizer files and tensor index.
Published SHA-256 hashes match for eight of 48 safetensors shards, including
the three MTP shards (44–46) and both Engram shards (47–48). The other
40 shards differ. Use a complete snapshot from one revision on all nodes.
Identical draft weights do not guarantee the same DSpark acceptance rate
after edits to the target model.

For a coding comparison, run the same tasks from clean checkouts with
the same agent, tools, reasoning effort and time budget. Compare official
and abliterated 1214 to isolate the edits. Include abliterated 1017 as the
upgrade baseline. Record first-pass test results, elapsed time to a correct
patch, retries, invalid or repeated tool calls and unintended file changes.
Count timeouts and unresolved tasks separately so fast failures do not
improve the timing results.

## Four-Spark image limit checks

The four-Spark abliterated recipe sets `--limit-mm-per-prompt` to
`{"image":64}` to keep more of an image-heavy conversation unchanged across
tool calls. The [checkpoint configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json)
limits each image to 1,024 language model tokens. The processor can also
cache image patches before downsampling. Token counts alone cannot predict
peak memory use. The [previous 16-image results](#2026-12-27-four-spark-image-test)
show memory pressure with two concurrent cold requests. Test a single
growing conversation before considering additional concurrency.

Preview the [probe](../../tools/probe-image-limit.py) offline from the repo
root. It generates distinct 1920×1080 PNGs in memory. Each single-request
case preserves the previous images and appends new ones. The paired case
uses two separate sets.

```bash
python3 tools/probe-image-limit.py 16
python3 tools/probe-image-limit.py 17
python3 tools/probe-image-limit.py 32
python3 tools/probe-image-limit.py 48
python3 tools/probe-image-limit.py 64
python3 tools/probe-image-limit.py 65
```

For a live test, export `VLLM_API_KEY` and verify the intended checkpoint
on port 8000. Run on the head node or supply `--host <tailnet-hostname>`
from a workstation for HTTPS. Add `--send` to **one command at a time**.
After relaunch, verify health and the served model, then start at 16.

1. Confirm the first and last colors at each step. Repeat 64 once to check
   warm reuse. Check that 65 returns HTTP 400 for the 64-image limit.
2. Watch available memory, swap activity and memory stalls on every node
   throughout each step. Compare time to first token, prefix hits, queue
   depth and preemptions with the baseline. Stop on sustained memory
   pressure, stalled generation, restarts, errors or incorrect answers.
3. Only after the server passes, set `imageCountBudget: 64` for this model
   in omp. Verify a conversation spanning more than 16 images.
   The synthetic checks do not cover long histories or eight simultaneous
   requests. To revert, restore the client's 16-image budget first,
   then relaunch the server with the previous recipe.

## 2026-12-27 single-request 64-image test

Recipe `a7b83ef` kept the image, checkpoint and four-Spark settings from
the [16-image test](#2026-12-27-four-spark-image-test) with GPU memory
utilization at 0.87. The only serving change was the image limit. vLLM
profiled four maximum-size images with a 4,096-token encoder budget and
reported a KV capacity of 20,167,412 tokens.

Each row is one 1080p request. The elapsed time includes the short answer.
The 64-image step appended 16 images to a cached 48-image prefix.

| Images | Elapsed seconds | Reused / total prompt tokens | Result |
| --- | ---: | ---: | --- |
| 16 after restart | 11.17 | 0 / 15,534 | Correct colors |
| 17 | 0.81 | 15,360 / 16,503 | Incorrect last color |
| 32 | 6.00 | 16,128 / 31,038 | Correct colors |
| 48 | 6.65 | 30,720 / 46,542 | Correct colors |
| 64 | 7.00 | 46,336 / 62,046 | Correct colors |
| 64 repeated | 0.49 | 61,696 / 62,046 | Correct colors |
| 65 | 0.06 | No generation | Expected HTTP 400 |

The server counted all 17 images, but the model twice returned red and blue
when both endpoints were red. Numbering the images or explicitly allowing
identical answers produced the correct result. In the numbered control,
changing only the last image to blue changed the answer correctly. Treat
this as a prompt-sensitive accuracy failure when repeating the check.

During the 64-image step the head briefly reached 0.81 GiB available and
swapped out 4.2 MiB. Across the full sequence, including warmup and controls,
the largest swap-out total on a single node was 698 MiB. Sampling every
0.5 seconds showed no OOM kills. There were no request preemptions or
unexpected restarts. A fresh omp client sent all 64 smaller 640×360 images
in a single request and answered correctly. These tests leave cold 64-image
1080p requests, sustained concurrency and long histories unverified.

## 2026-12-27 four-Spark image test

Tested recipe revision `e153fd4` on four Sparks with the 1214 abliterated
checkpoint `3c7192a49e3babdabdab4df1a7b60ccd4e2e96a7`,
B12X, TP4, 1,048,576 context tokens, eight sequence slots and
4,096 batched tokens. The running image ID was
`sha256:a7f76ae9f18c7701c9cde5f72c606393d9a21ca94dd8e53b27589935f64fcbe2`.
vLLM profiled four maximum-size images with a 4,096-token encoder budget,
the same as the five-image configuration.

The table shows individual observations from the 1080p probe. Each
accepted request returned the correct first and last colors. Times are
end-to-end, including the short answer. Prefix hits come from server
counter deltas, summed across requests for the paired cases.

| Images per request | Elapsed seconds | Reused / total prompt tokens |
| --- | ---: | ---: |
| 5 after restart | 5.91 | 0 / 4,875 |
| 5 repeated | 0.34 | 4,608 / 4,875 |
| 6 | 0.81 | 4,608 / 5,844 |
| 8 | 1.01 | 5,632 / 7,782 |
| 16 | 3.45 | 7,424 / 15,534 |
| 16 repeated | 0.30 | 15,360 / 15,534 |
| 16 each, two new sets | 8.87 and 17.64 | 0 / 31,068 |
| 16 each, same sets repeated | 0.70 and 0.95 | 30,720 / 31,068 |

The cold pair briefly pushed one node down to 0.84 GiB available.
Two nodes swapped out 579 and 535 MiB respectively. The largest cumulative
full memory stall on a node was 0.64 seconds during the pair. The repeated
pair had no new swap-outs or measurable full stalls. Samples were taken
every 0.5 seconds. There were no OOM kills, preemptions or service restarts
during the probes. Recheck memory under sustained concurrency before
raising the cap further.

The server rejected 17 images with the expected HTTP 400. A fresh omp
19.8.14 client with the per-model budget sent all 16 images in one request,
confirmed by the server's multimodal query counter, and answered correctly.

## Validation scope

Synthetic three- and four-node dry-runs check command generation only.
The image test covers only the four-Spark abliterated checkpoint. Before
switching clients, verify startup, the model ID in `/v1/models`, usable context and KV
capacity on the selected topology. Check text, reasoning, streamed parallel
tool calls, tool-result replay, multi-image history and DSpark acceptance.
Record the image digest and checkpoint revision with the results.
