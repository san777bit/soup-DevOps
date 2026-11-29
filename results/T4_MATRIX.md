# T4 matrix

| config | start s | API | GPU mem MB | S3 TTFT s | S3 TPOT ms | greedy match | S2 all done s (n) | S2 prefill tok/s | S1 TPOT p50/p95 ms | S1 out tok/s | GPU util % | quality | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16-tp2 | 228 | ok | 12743,12743 | 0.06 | 33.1 |  | 222.1 (64/64) | 856 | 128.5/142.9 | 211 | 99.9,99.8 |  |  |
| awq | 146 | ok | 12341,0 | 0.04 | 26.1 |  | 204.7 (32/32) | 464 | 100.4/118.5 | 131 | 100,0 |  |  |
| awq-kv8 | 46 |  |  |  |  |  |  |  |  |  |  |  | did not start:   File "/usr/local/lib/python3.13/dist-packages/vllm/v1/engine/utils.py", line 1393, in launch_core_engin |
| awq-eager | 84 | ok | 12939,0 | 0.12 | 56.1 | 0.56 | 204.3 (32/32) | 465 | 100.6/119.0 | 130 | 98.7,0 |  |  |
| awq-tp2 | 152 | ok | 12773,12773 | 0.04 | 14.2 | 0.69 | 221.5 (64/64) | 858 | 99.2/115.1 | 259 | 100,99.8 |  |  |
| awq-ngram | 170 | ok | 12343,0 | 0.04 | 25.5 | 0.94 | 222.8 (32/32) | 427 | 125.1/153.6 | 96 | 99.7,0 |  |  |
| awq-draft06 | 224 | ok | 12339,0 | 0.13 | 21.6 | 0.77 | 279.5 (32/32) | 340 | 144.6/159.1 | 85 | 100,0 |  |  |
| awq-draft17 | 236 |  |  |  |  |  |  |  |  |  |  |  | did not start:   File "/usr/local/lib/python3.13/dist-packages/vllm/v1/engine/utils.py", line 1393, in launch_core_engin |
| awq-eagle3 | 196 | ok | 12247,0 | 0.08 | 16.5 | 0.78 | 201.5 (32/32) | 472 | 61.1/82.5 | 171 | 100,0 |  |  |
| w4a16 | 140 | ok | 12341,0 | 0.04 | 26.0 |  | 204.7 (32/32) | 464 | 100.3/118.2 | 131 | 99.8,0 |  |  |
| gptq8 | 150 | chat_nonstream_64,chat_stream_usage_64 | 12361,0 |  |  |  | 0.1 (0/32) |  | / | 0 | 100,0 |  |  |
| w8a8 | 142 | chat_nonstream_64,chat_stream_usage_64 | 12351,0 |  |  |  | 0.1 (0/32) |  | / | 0 | 100,0 |  |  |

greedy match: share of the plain config's temperature=0 answers reproduced before the first difference (1.00 = identical). Spec decoding must be lossless; small drift late in the answer can be fp16 noise from different batch shapes, an early split is a red flag.

Engine log highlights per config are in t4_matrix.jsonl (`log`) and logs/<config>.log.
