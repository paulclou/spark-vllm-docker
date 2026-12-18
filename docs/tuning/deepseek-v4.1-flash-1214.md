# DeepSeek V4.1 Flash 1214 on DGX Spark

## 2026-12-18 compatibility review

The [1214 snapshot](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
and [1017 snapshot](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)
have identical `config.json`, `tokenizer.json` and `tokenizer_config.json`
hashes. Their indexes list the same 96,085 tensor names and total tensor
size. The shard assignments changed for 256 vision tensors, and all 48
weight shard hashes differ. Use the full 1214 snapshot and its matching
disk Engram tables on every node. Keep 1017 artifacts separate for rollback.

The recipes retain the [1017 settings](deepseek-v4.1-flash-1017.md) for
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

## Validation

Synthetic three- and four-node dry-runs check command generation only.
No live Spark measurements are available for these recipes. Before switching
clients, verify startup, the model ID in `/v1/models`, usable context and KV
capacity on the selected topology. Check text, reasoning, streamed parallel
tool calls, tool-result replay, multi-image history and DSpark acceptance.
Record the image digest and checkpoint revision with the results.
