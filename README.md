---
title: Agentic AI Chess Coach
emoji: ♟️
colorFrom: gray
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

<!-- The block above is Hugging Face Spaces configuration. It tells the Space to
     build from the Dockerfile and to expect the app on port 7860. Leave it in
     place — without it the Space will not start. GitHub renders it as a table,
     which is harmless. -->

# ♟️ Agentic AI Chess Coach

A chess coach that **explains** its advice. Three systems working together:

| Layer | What it does | Technology |
|---|---|---|
| **Compute** | Scores chess positions with a neural network | **OpenCL** kernels on the GPU |
| **Knowledge** | Retrieves opening theory and annotated games | **RAG** (TF-IDF over a JSONL corpus) |
| **Reasoning** | Decides what to look up and writes the explanation | **Claude Opus 5** agent with 4 tools |

The agent is not told which tools to call. It reads the question, picks tools, reads
their output, and may call more before answering. The web page shows you every tool
call it made.

---

## Quick start

```bash
pip install -r requirements.txt
python tools/build_weights.py
streamlit run main.py
```

Then open <http://localhost:8501>.

Set your API key first if you want the coach to talk (the board and engine work without it):

```bash
setx ANTHROPIC_API_KEY "sk-ant-..."
```

---

## Verified on this machine

| Check | Result |
|---|---|
| OpenCL device | Intel Iris Xe Graphics, 80 compute units |
| OpenCL vs NumPy agreement | max difference **0.00003 centipawns** |
| Starting position score | exactly **0.0** (symmetric, as it must be) |
| Mate in one | found and scored `+100000` |
| Hanging queen | depth-2 search retreats; depth-1 hangs it |
| Batch throughput | 0.786 ms → **0.114 ms per position** at batch 256 |

---

## Directory structure

```
E:\AI ChessBot\
│
├── main.py                  Web app. Orchestration only - no logic, no constants.
├── parameters.py            EVERY setting in the project. The only file you edit to tune.
│
├── board_encoder.py         FEN  ->  776 numbers for the network
├── opencl_engine.py         The GPU evaluator (+ a NumPy fallback)
├── chess_game.py            Chess rules, game state, and the depth-2 move search
├── rag_store.py             TF-IDF retrieval over the knowledge corpus
├── agent.py                 The LLM agent and its four tools
│
├── kernels/
│   └── evaluate.cl          OpenCL C: dense_relu, dense_linear, squash_to_centipawns
│
├── knowledge/
│   └── openings.jsonl       The RAG corpus (openings, principles, historical games)
│
├── tools/
│   └── build_weights.py     Generates the starter network weights
│
├── weights/                 eval_weights.npz  (generated, git-ignored)
├── cache/                   Cached RAG index  (generated, git-ignored)
│
├── docs/
│   └── SYSTEM_PIPELINING_AND_ARCHITECTURE.md    <- the interview report
│
├── Dockerfile               Real OpenCL runtime (PoCL) + Python
├── requirements.txt
├── .dockerignore
├── .env.example
└── README.md
```

**The rule:** if you want to change a number, a path, or a prompt, open `parameters.py`.
You should never need to open another file to tune the system.

---

## Why Python + PyOpenCL rather than C++

This was a real decision, made after inspecting the SDK at `E:\OpenCL`:

1. **`E:\OpenCL\lib\x64` is empty.** Only the 32-bit `Win32\OpenCL.lib` is present. A
   64-bit C++ build would fail to link without first rebuilding an x64 import library.
   PyOpenCL never links against a `.lib` — it loads the ICD loader
   (`C:\Windows\System32\OpenCL.dll`) at runtime, so it works with the SDK exactly as
   installed.
2. **One language means no compiler in the container.** That is what makes the free
   hosted demo practical: no build step, no toolchain, ~10× smaller image.
3. **The kernels are still real OpenCL C.** They live in `kernels/evaluate.cl` and are
   compiled by the GPU driver at startup. Python is only the host program.

The same `.cl` file runs unchanged on Intel Iris Xe locally and on PoCL in the container.
That portability is the whole point of OpenCL.

If you do want the C++ path later, `parameters.py` already exports
`OPENCL_INCLUDE_DIR` and `OPENCL_LIB_DIR_X64` into the environment via
`export_opencl_environment_variables()`.

---

## Deploying the live demo — free options

### Option A: Hugging Face Spaces (recommended)

Free, no credit card, no cold-start sleep on the CPU tier, and the Docker SDK gives you
a real OpenCL runtime via PoCL.

1. **Create the Space.** Go to <https://huggingface.co/new-space>.
   - Owner: your username
   - Space name: `chess-coach`
   - License: your choice
   - **SDK: Docker → Blank**
   - Hardware: **CPU basic (free)**
   - Visibility: Public

2. **Add your API key as a secret.** In the new Space: **Settings → Variables and
   secrets → New secret**.
   - Name: `ANTHROPIC_API_KEY`
   - Value: your key

   Use a *secret*, not a variable. Secrets are not visible in the build logs.

3. **Push the code.**

   ```bash
   cd "E:\AI ChessBot"
   git init
   git add .
   git commit -m "Agentic AI Chess Coach"
   git remote add origin https://huggingface.co/spaces/<your-username>/chess-coach
   git push -u origin main
   ```

   If it asks for a password, use a token from
   <https://huggingface.co/settings/tokens> (needs **write** access).

4. **Watch it build.** The Space builds automatically. First build takes 4–6 minutes
   (PoCL and scikit-learn are the slow parts). Your demo is then live at
   `https://huggingface.co/spaces/<your-username>/chess-coach`.

5. **Confirm OpenCL really works** — open the Space's terminal and run:

   ```bash
   clinfo --list
   ```

   You should see `Portable Computing Language`. The sidebar in the app will also say
   `OpenCL | pthread-...` instead of `NumPy CPU fallback`.

> **Note on the port.** Spaces expects **7860**, which is what the Dockerfile exposes.
> Do not change it.

### Option B: Render

1. Push the code to a **GitHub** repo.
2. Go to <https://dashboard.render.com> → **New → Web Service** → connect the repo.
3. Settings:
   - Runtime: **Docker**
   - Instance type: **Free**
   - Health check path: `/_stcore/health`
4. **Environment → Add Environment Variable**: `ANTHROPIC_API_KEY` = your key.
5. Deploy.

The Dockerfile reads `$PORT`, which Render sets automatically, so no change is needed.

> **Free-tier caveat:** Render spins the service down after 15 minutes of inactivity.
> The next visitor waits ~50 seconds for a cold start. Hugging Face Spaces does not do
> this, which is why it is the better choice for a demo you are going to link to.

### Cost control

Every question costs one or more Claude API calls. To keep spend predictable:

- Lower `LLM_EFFORT` to `"low"` in `parameters.py`
- Lower `LLM_MAX_TOOL_ROUNDS` from 8 to 4
- Lower `LLM_MAX_TOKENS` from 4000 to 1500

The board, the OpenCL engine and the RAG search cost nothing — they run locally.

---

## Running the pieces on their own

Each module is runnable, which makes debugging easy:

```bash
python tools/build_weights.py    # rebuild weights, prints a self-check
python opencl_engine.py          # start the engine, print the device
python rag_store.py              # build the index, run a sample search
```

---

## Tuning cheat sheet

| I want to... | Change in `parameters.py` |
|---|---|
| Use the CPU instead of the GPU | `OPENCL_PREFERRED_DEVICE_TYPE = "CPU"` |
| Make the engine stronger but slower | `CHESS_SEARCH_DEPTH` (see note below) |
| Make the page faster | `CHESS_SEARCH_DEPTH = 1` |
| Show more candidate moves | `CHESS_TOP_MOVES_TO_REPORT` |
| Retrieve more theory per question | `RAG_TOP_K` |
| Change the coach's personality | `LLM_SYSTEM_PROMPT` |
| Reduce API cost | `LLM_EFFORT`, `LLM_MAX_TOOL_ROUNDS` |
| Make the network bigger | `NN_HIDDEN_1_SIZE`, `NN_HIDDEN_2_SIZE`, then rebuild weights |

> `CHESS_SEARCH_DEPTH` currently supports **1** and **2**. Depth 2 is the default because
> a depth-1 engine cannot see that the opponent will simply capture the piece you just
> moved. Values above 2 fall back to depth 2.

---

## Known limitations

Stated plainly, because an interviewer will ask:

- **The search is 2-ply.** It sees "I move, you reply" and no further. It will not find
  a three-move combination. Real engines search 20+ ply with alpha-beta pruning.
- **The network is untrained.** Its weights are *constructed* to reproduce a classic
  material + piece-square-table evaluation, not learned from games. It is a genuine,
  trainable network — see `tools/build_weights.py` for exactly how the weights encode
  that evaluation — but it does not yet know anything a 1970s program did not.
- **The RAG corpus is small** (14 documents). It demonstrates the pipeline; it is not a
  complete opening book.
- **TF-IDF is keyword matching**, not semantic search. It finds "Sicilian" reliably and
  paraphrases less reliably. Swapping in embeddings means changing only `rag_store.py`.

---

## Next steps if you keep building

1. **Train the network.** Take a Lichess PGN dump, label positions with Stockfish
   evaluations, and train with backprop. The OpenCL forward pass stays exactly as it is.
2. **Add alpha-beta pruning** to reach depth 4–6. The batch evaluation becomes even more
   valuable because you can score whole frontier levels at once.
3. **Swap TF-IDF for embeddings** in `rag_store.py` and expand the corpus to a real
   opening book.
4. **Add a `write_kernel` benchmark page** showing GPU vs CPU throughput — it makes the
   OpenCL contribution measurable rather than asserted.

---

## Architecture report

The full data-flow walkthrough, written for explaining this project in a technical
interview, is in **[docs/SYSTEM_PIPELINING_AND_ARCHITECTURE.md](docs/SYSTEM_PIPELINING_AND_ARCHITECTURE.md)**.
