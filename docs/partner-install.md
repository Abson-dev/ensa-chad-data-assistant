# Running the assistant on premises

What a partner needs to run the ENSA data assistant entirely on its own computers, with a local model, so that no table leaves the premises.

> **No local model has been tested with this assistant yet.** The code can reach any server that speaks the OpenAI Chat Completions API with tools, and the tests check that path with a mock server. How good the answers are with a local model is unknown until the evaluation in `evals/` has been run with it. Until then, treat every answer as unchecked, and do not use it on real data for decisions.

## What runs where

| Part | Where | Holds |
|---|---|---|
| Harmonised household files | The partner's computer (`harmonization/` folder) | Household records: read only by `build_agent_data.py`, never by the model |
| Agent tables | `data/` on the same computer | Aggregates and metadata, cells under 30 households suppressed |
| Agreement record | `agreement.local.json` on the same computer | The data-sharing agreement, and the providers and hosts it allows |
| Agent, web app | The same computer, or a server on the partner's network | Code from this repository |
| State folder (accounts, chats, feedback, security log) | The computer that runs the web app | `ENSA_AGENT_STATE`, out of synced folders |
| Model server | The same computer (`localhost`) or a server on the partner's network | The local model; receives the questions, the instructions and the tool results |

With a local provider, the tool results (regional aggregates) go only to the model server. The chats are kept per account in the web app's state folder.

## Hardware

The model must call tools reliably and read long inputs: each request holds the instructions and the 15 tool definitions (about 5,000 tokens) plus the tool results of the question, which can reach several thousand tokens. Plan for a context window of at least 32,000 tokens.

Indicative needs, for a model served with 4-bit quantisation (estimates, not measured with this assistant):

| Model size class | GPU memory, about | Notes |
|---|---|---|
| About 30 billion parameters | 24 GB (one data-centre or high-end workstation GPU) | The smallest class worth evaluating for tool use in French and English |
| About 70 billion parameters | 48 GB (one large GPU or two of 24 GB) | More likely to follow the instructions and the caveats |

Smaller models run on less, and CPU-only serving works but is slow: one question takes several model calls. Whatever the size, the evaluation decides whether a model is good enough.

The agent and the web app themselves need little: Python 3.11, about 2 GB of memory, and a few hundred MB of disk for the tables.

## Software

- Python 3.11 with the `ensa-agent` environment (`conda env create -f environment.yml`) or `pip install -r requirements.txt`.
- A model server that offers `POST <base URL>/chat/completions` with tools, for example Ollama, the llama.cpp server or vLLM, and a model that supports tool calling.
- To build the tables: the harmonisation repository and its pipeline (README, "Use it on the real data").

## Network

- No connection to an outside model service is needed. The `anthropic` Python package stays installed because the tools use its definitions, but it makes no call with a local provider.
- The web app listens on this computer only by default, and everyone signs in with an account created by the administrator (`manage_users.py`, README). To serve it on the network, put HTTPS in front of it and set `HOST` and `ENSA_AGENT_SECURE_COOKIE=true` (SECURITY.md).
- If the model server is on another machine, keep it on the internal network and list its host name in the agreement record (below).

## Configuration

Set these variables before starting `python web/app.py` or `python ask.py`:

| Variable | Example | Meaning |
|---|---|---|
| `ENSA_AGENT_PROVIDER` | `openai_compatible` | Use a Chat Completions server instead of Anthropic |
| `ENSA_AGENT_BASE_URL` | `http://localhost:11434/v1` | Address of the server's API, ending before `/chat/completions` |
| `ENSA_AGENT_MODEL` | the model name the server knows | Required: there is no default for a local model |
| `ENSA_AGENT_API_KEY_VAR` | `ENSA_AGENT_API_KEY` | Name of the variable holding a key, if the server asks for one |
| `ENSA_AGENT_TIMEOUT` | `300` | Seconds allowed for one model call; a slow local model may need more than the default |

The limits of each question (tool rounds, total time) stay in `limits.json`: raise `seconds_per_question` there if the local model is slow.

In `agreement.local.json`, allow the local provider, and list the model server's host if it is not this computer:

```json
"allowed_model_providers": ["local"],
"allowed_model_hosts": ["model-server.internal"]
```

With real tables, the agent and the web app refuse to start when the configured provider or host is not allowed.

## Before using it

1. Build the tables and start the model server.
2. Run the tests: `python -m pytest`.
3. Run the evaluation with the local provider configured, first on the invented survey, then on the real tables (`evals/`). Compare the scores with the thresholds set before the run.
4. Record the model, its version, its quantisation and the hardware in the evaluation report.
