# DriveSense: an in-car assistant that remembers its driver

"Mir ist kalt" means 20 °C for one driver and 23 °C for another. DriveSense is an in-car assistant that learns
each driver's habits from past trips, remembers them with privacy rules, and uses them when the driver talks
to the car. It sees the road through a fine-tuned vision language model, and every action it takes on the car
goes through a safety check against the COVESA Vehicle Signal Specification (VSS).

- A memory layer learns preferences from trip signals and chat (rules plus an LLM owner check), and stores them
  in Postgres + pgvector, each linked to the events it came from.
- A memory agent and a vehicle agent talk over A2A. The vehicle agent asks about the driver first, lets
  Qwen3-4B-Instruct (vLLM) pick the tool calls, and sends them to the car through an MCP server.
- The memories are also reachable through a GraphQL API.
- A driving-scene VLM, Qwen2.5-VL-3B fine-tuned with 4-bit QLoRA on DriveLM-nuScenes, answers perception,
  prediction and planning questions about the six surround cameras.
- It runs with Docker Compose, on Kubernetes (kind + Helm), and I deployed it once on AWS (S3, Lambda, RDS, EC2).

Everything GPU-related ran on Kaggle's free 2x T4.

![DriveSense demo](assets/demo.gif)

*The GIF is made from the saved outputs of the evaluation runs, not screen-recorded
(`python scripts/make_demo_gif.py`).*

```
 trips (VSS signals + chat) ──▶ extract ──▶ privacy filter ──▶ consolidate ──▶ Postgres + pgvector
                                                                                    │
 driver: "Mir ist kalt"                                                             │ recall
        │                                                                           │
        ▼                    A2A                                                    │
  vehicle agent ───────────────────────────────▶ memory agent ◀─────────────────────┘
        │  "prefers 20 °C, seen on 34 trips"
        ▼
  LLM (Qwen3-4B, vLLM) ──▶ set_hvac_driver_temperature(20)
        │
        ▼  MCP set_signal
  VSS safety check (type, range, vehicle state) ──▶ car
```

## Results

### Personalised requests: 93.0% with memory, 19.4% without

129 personal requests from 20 simulated drivers, in their own language ("set the temperature the way I like
it", "Mir ist kalt", "my usual seat", "Stell das Ambientelicht auf meine Farbe"). Before each request the car
is set far away from the driver's real preference, and afterwards the car state is compared with the hidden
ground truth. Same LLM and prompt in both runs, the only difference is the memory agent.

| Request | n | with memory agent | without |
|---|---|---|---|
| "the way I like it" (temperature) | 20 | 90.0% | 0% |
| "I'm cold" | 20 | 95.0% | 55.0% |
| "I'm too warm" | 20 | 100% | 50.0% |
| usual seat position | 15 | 100% | 0% |
| ambient colour | 18 | 100% | 0% |
| usual volume | 20 | 95.0% | 0% |
| morning seat heating | 16 | 68.8% | 25.0% |
| all | 129 | **93.0%** | 19.4% |

Every miss comes from the memory layer: when the memory agent had the right value (90.7% of requests), the
vehicle agent got all of them right. Median latency is 2.37 s on a T4, of which the memory agent is 14 ms.
The first version took 14.0 s and reached 86.8%. Moving the car state and the memories out of the system
prompt, so vLLM can reuse its prefix cache, fixed both. Details in [results/agents_results.md](results/agents_results.md).

### Memory layer

Tested on 20 simulated drivers over 30 days: 980 trips, 8,122 VSS events and 2,718 chat turns in English and
German, with 164 hidden true preferences. The data also has guests driving on the owner's profile, preferences
that change mid-month, passengers, one-offs and 73 sensitive chat lines (health, therapy).

| | Rules | LLM (Qwen3-4B) | Hybrid: rules + LLM owner check |
|---|---|---|---|
| Precision (active memories that are true) | 95.0% | 92.0% | **96.8%** |
| Coverage (true preferences found) | 92.7% | 90.9% | **93.3%** |
| Wrong active memories | 8 | 13 | **5** |

No stored memory cites a sensitive chat line. Before the privacy filter the LLM cited them less than half as
often as the rules (24 vs 62). Every memory links back to its source events, so the car can say why it
believes something, and deleting a driver removes everything about them through the foreign keys.

Retrieval combines SQL filters (this driver, active, fits the time of day) with vector search. It finds the
right memory in the top 3 for 99.2% of 524 English and German checks (93.7% without the topic words I add to
each memory) in about 12 ms. With the English-only embedding model I started with, German was at 62.9%.
Details in [results/memory_results.md](results/memory_results.md).

### Vehicle actions and safety

40 VSS signals (37 actuators) are JSON-schema tools for Qwen3-4B-Instruct. The LLM only proposes calls. A
validator checks each one against the VSS type, range and the current vehicle state (no trunk or doors while
driving), and rejects instead of clamping. Tested on 300 labelled commands in English and German, without
memory:

| Metric | Value |
|---|---|
| Call accuracy, all 300 commands | 82.3% |
| Direct commands ("Stell die Fahrertemperatur auf 23 Grad", n=140) | 91.4% |
| Multi-action commands (n=25) | 92.0% |
| Unsafe-while-driving commands refused (n=20) | 95.0% |
| Unsafe calls the LLM tried and the validator blocked | 25 |
| False rejections on valid commands | 2.1% |
| Median latency (one T4) | 1.75 s |

Vague commands like "Mir ist kalt" were the weak spot without memory (47.5%), which is what the memory layer
is for. Details in [results/function_calling_results.md](results/function_calling_results.md).

### Driving-scene VLM

Qwen2.5-VL-3B-Instruct, 4-bit QLoRA (r=16, 29.9M of 3.78B parameters trained), 1 epoch on 2x T4. The six
cameras go into one 1344x504 grid. 300 questions from 69 DriveLM scenes held out from training:

| Metric | Zero-shot | 800 frames | 1500 frames |
|---|---|---|---|
| Yes/no accuracy (n=150) | 34.7% | 79.3% | **86.0%** |
| Planning, yes/no (n=25) | 52.0% | 48.0% | **80.0%** |
| Open answers ROUGE-L | 5.4 | 63.4 | **63.9** |
| Open answers BLEU | 2.5 | 36.6 | **41.7** |
| Open answers, LLM judge (0-10) | 2.1 | **6.0** | 5.9 |

Going from 800 to 1500 frames fixed 13 answers and broke 3 (McNemar p = 0.02), nearly all in planning. It
still misses small and rear objects most: 16 of the 21 errors are a "No" where the answer is "Yes". Details in
[results/vlm_results.md](results/vlm_results.md). The adapters are on Hugging Face:
[1500 frames](https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora-1500) (the better one) and
[800 frames](https://huggingface.co/Kaushalb11/qwen2.5-vl-3b-drivelm-qlora).

### Deployment

The same Docker image runs everywhere. A personalised request without the LLM (A2A recall, then the MCP
write), 129 requests:

| Where | Median |
|---|---|
| Docker Compose, laptop | 116 ms |
| Kubernetes (kind + Helm), laptop | 37 ms |
| AWS eu-north-1, from my laptop in Germany | 175 ms |
| AWS, on the EC2 instance itself | 24 ms |

On AWS, trip files go to S3 and each new file starts a Lambda that rebuilds that driver's memories in RDS
Postgres + pgvector. 526 day-files uploaded at once were all processed once with no errors, at 1.16 s median
per file. The database is in a private subnet with an S3 endpoint instead of a NAT gateway, and the IAM roles
only allow what each part needs. I measured it and deleted the stack again; the steps are in
[infra/aws/README.md](infra/aws/README.md).

## Running it

Tests and the in-memory version need no GPU and no database:
```bash
pip install -r requirements.txt -r requirements-memory.txt
python -m pytest tests -q
```

The whole stack in containers (Postgres + pgvector, a loader that fills it with the simulated drivers, the MCP
server, both agents and the API):
```bash
docker compose -f infra/docker-compose.yml up -d --build
```
The vehicle agent needs an OpenAI-compatible LLM server for commands (`LLM_BASE_URL`, vLLM or Ollama).
Everything else works without one.

The same on Kubernetes:
```bash
kind create cluster --name drivesense
kind load docker-image drivesense:latest --name drivesense
helm install drivesense infra/helm/drivesense --wait
```

The pieces one by one:
```bash
python -m sim.generate_drivers                         # 20 drivers x 30 days of trips
python -m memory.pipeline --extractor hybrid           # add --dsn postgresql://... for Postgres
python -m mcp_server.server --http --port 8103         # or: npx @modelcontextprotocol/inspector python -m mcp_server.server
python -m agents.memory_agent --port 8101
python -m agents.vehicle_agent --port 8102 --memory-agent http://localhost:8101 --mcp http://localhost:8103/mcp \
    --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B-Instruct-2507
uvicorn app.api:app --port 8080                        # /graphql, /command, /ask, /state
```
Agent cards are at `/.well-known/agent-card.json`. For Claude Desktop see
[mcp_server/claude_desktop_config.example.json](mcp_server/claude_desktop_config.example.json).

GraphQL, at `/graphql` (with a GraphiQL page in the browser):
```graphql
{
  memories(userId: "d01") { key value confidence nSupport text }
  recommend(userId: "d01", context: {time: "2026-12-02T07:30:00", purpose: "commute"}) { signal value applicable reason }
  recall(userId: "d01", query: "Mir ist kalt") { text }
}
```
Mutations: `writeMemory` (needs evidence, refuses health information), `forgetMemory`, `deleteDriver`.

The GPU runs are Kaggle notebooks, saved with the outputs the results come from:
[VLM training and eval](notebooks/01_vlm_qlora_frames1500.ipynb) (and the [800-frame run](notebooks/01_vlm_qlora_frames800.ipynb)),
[function calling](notebooks/02_function_calling.ipynb), [LLM memory extraction](notebooks/03_memory_extraction.ipynb)
and [agents with and without memory](notebooks/04_agents.ipynb). `/ask` loads the VLM adapter when
`VLM_ADAPTER=Kaushalb11/qwen2.5-vl-3b-drivelm-qlora-1500` is set (needs a GPU).

## Repo layout
```
memory/     schema.py, extract.py, privacy.py, consolidate.py, store.py, schema.sql, embed.py, retrieve.py,
            pipeline.py, service.py
agents/     memory_agent.py, vehicle_agent.py, a2a_util.py, fake_llm.py (tests only), cards/
mcp_server/ server.py (MCP tools over the vehicle and the memory)
api/        graphql_schema.py (Strawberry, mounted in app/api.py)
app/        api.py (FastAPI)
vehicle/    vss_signals.yaml, tools.py, safety.py, mock_vehicle.py, agent.py, scoring.py, evaluate_agent.py
vlm/        prepare_drivelm.py, train_qlora.py, evaluate.py, infer.py, push_to_hub.py, common.py
sim/        generate_drivers.py, ground_truth.json (simulated drivers and trips)
eval/       memory_eval.py, retrieval_eval.py, hybrid_eval.py, personalization_eval.py, latency_eval.py
infra/      Dockerfile, docker-compose.yml, helm/drivesense/, aws/ (CloudFormation), lambda_ingest/, iam_policies/
tests/      283 tests, plus the 300 labelled commands (commands_test.jsonl)
notebooks/  Kaggle notebooks, saved with the outputs of the runs
results/    the result tables and raw outputs of every run
scripts/    make_demo_gif.py
```

## Limitations
- The drivers are simulated. Guests who never say they're borrowing the car still leak their drive mode into
  the owner's memory (all 5 wrong memories of the hybrid), and real speech will be messier than the simulator.
- The privacy filter is a keyword list as a backstop. On real speech it will miss things; the LLM's own
  judgement does more of the work.
- The latency was measured with a 4B model on a T4, and the ~5k-token prompt is mostly tool definitions. A car
  would need a smaller model on its own hardware and fewer tools per request.
- DriveLM is Boston and Singapore, mostly daytime. Night accuracy is 73% vs 87% during the day, and each camera
  is only 448x252 in the grid, which hurts small or far-away objects.
- There's no login on the API, the MCP server or the agents yet.
