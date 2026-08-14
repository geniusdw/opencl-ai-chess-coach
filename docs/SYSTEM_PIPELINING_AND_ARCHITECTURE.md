# System Pipelining & Architecture
### Agentic AI Chess Coach — a technical walkthrough

---

## 0. The thirty-second version

> "It's a chess coach built from three subsystems that a language model orchestrates.
> A neural network scores positions, and it runs on the GPU through OpenCL because the
> workload is naturally batched — to answer 'what should I play', you have to score
> every legal move *and* every reply the opponent has, which is a couple of thousand
> positions per question. A retrieval layer holds opening theory. And an LLM agent sits
> on top with four tools; it decides which to call, reads the numbers, and turns them
> into an explanation. The key design point is that the model never guesses about chess
> — it either measures or looks up, and the UI shows you which tools it used."

If you only remember one sentence for an interview, make it this one:

> **The LLM does not evaluate chess. It decides what to measure, then explains the
> measurements.**

That separation — *deterministic compute for facts, LLM for judgement and language* —
is the architectural idea the whole project exists to demonstrate.

---

## 1. The pipeline at a glance

```
                                  ┌──────────────────────────────┐
   USER                           │        parameters.py         │
    │                             │  single source of truth for  │
    │  types "Nf3"                │  every path, size, and knob  │
    │  or asks a question         └───────────────┬──────────────┘
    ▼                                             │ configures everything
┌────────────────────────────┐                    │
│  main.py  (Streamlit)      │◄───────────────────┘
│  orchestration only        │
│  no logic, no constants    │
└─────┬──────────────────┬───┘
      │                  │
      │ a move           │ a question
      ▼                  ▼
┌──────────────┐   ┌────────────────────────────────────────────┐
│ chess_game   │   │  agent.py — ChessCoachAgent                │
│ .ChessGame   │   │                                            │
│              │   │   loop:  send to Claude ──► tool_use? ──┐  │
│ validates    │   │            ▲                            │  │
│ the move,    │   │            └──── run tool, feed back ◄───┘  │
│ updates FEN  │   └──────┬──────────────┬─────────────┬─────────┘
└──────┬───────┘          │              │             │
       │                  │ tool 1,2,3   │ tool 4      │
       │ FEN              ▼              ▼             │
       │           ┌────────────┐  ┌────────────┐      │
       └──────────►│ MoveRanker │  │ rag_store  │      │
                   │ depth-2    │  │  TF-IDF    │      │
                   │ search     │  │  retrieval │      │
                   └─────┬──────┘  └─────┬──────┘      │
                         │ ~1,800 FENs   │ passages    │
                         ▼               │             │
                ┌────────────────┐       │             │
                │ board_encoder  │       │             │
                │ FEN -> 776 nums│       │             │
                └───────┬────────┘       │             │
                        │ (N, 776) matrix│             │
                        ▼                │             │
                ┌────────────────────┐   │             │
                │  opencl_engine     │   │             │
                │  ┌──────────────┐  │   │             │
                │  │ evaluate.cl  │  │   │             │
                │  │  GPU kernels │  │   │             │
                │  └──────────────┘  │   │             │
                └───────┬────────────┘   │             │
                        │ N scores       │             │
                        └────────────────┴─────────────┘
                                         │
                                         ▼
                              synthesised explanation
                                    back to USER
```

**Read the arrows as data, not control.** The only component that makes decisions about
*what happens next* is the agent loop. Everything below it is a pure function: give it a
FEN, get a number; give it a query, get passages.

---

## 2. The data flow, traced end to end

This is the section to walk an interviewer through. It follows one real question —
*"Is my last move any good?"* — from keystroke to answer.

### Stage 1 — User move → FEN

The user types `Nf3`. `main.py` does nothing but hand the string to
`ChessGame.try_to_play_move()`.

`chess_game.py` resolves it against the current position. It accepts both notations,
which matters more than it sounds: club players type SAN (`Nf3`), UI drag-and-drop
produces UCI (`g1f3`), and the LLM sometimes emits either.

```python
def understand_move_text(self, move_text):
    try:
        return self.board.parse_san(move_text)     # "Nf3", "O-O", "exd5"
    except ValueError:
        pass
    candidate = chess.Move.from_uci(move_text.lower())   # "g1f3"
    return candidate if candidate in self.board.legal_moves else None
```

An illegal move is **rejected here and never reaches any other subsystem**. This is a
deliberate boundary: the LLM is never in a position to hallucinate an illegal move into
the game state, because it does not write to the game state at all — its tools are
strictly read-only.

Output of this stage: a **FEN string**, the canonical 60-ish-character description of a
chess position. FEN is the interface between every layer below.

> **Why FEN is the right seam.** It is complete (a position plus castling rights, en
> passant, and clocks), it is a plain string so it crosses the LLM tool boundary
> losslessly, and it is stateless — any component can be handed a FEN and reason about
> it with no knowledge of how the game got there.

### Stage 2 — Agent receives the question

`ChessCoachAgent.ask()` appends the question to the conversation and sends a request to
the Messages API carrying:

- the system prompt (from `parameters.py`)
- the conversation history, trimmed to the last N turns
- **four tool definitions** as JSON Schema

Claude replies with `stop_reason == "tool_use"` and one or more `tool_use` blocks.
It chose the tools; nothing in our code told it to.

For *"Is my last move any good?"* the typical sequence it picks is:

1. `get_game_state` — to find out what the last move actually was
2. `rank_candidate_moves` — on the position *before* that move, to see what was best
3. `search_chess_theory` — if the position looks like a known opening

### Stage 3 — FEN → 776 numbers

`board_encoder.py` turns a FEN into the network's input vector:

| Range | Count | Contents |
|---|---|---|
| 0–767 | 768 | **Piece planes.** 12 piece types × 64 squares, one-hot |
| 768 | 1 | Side to move |
| 769–772 | 4 | Castling rights |
| 773 | 1 | En passant available |
| 774 | 1 | Halfmove clock ÷ 100 |
| 775 | 1 | Game phase (0.0 = opening, 1.0 = bare kings) |
| | **776** | **total** |

The one-hot piece-plane representation is the standard choice for chess networks
(AlphaZero and the NNUE family both use variants of it). The reason is that it lets the
first layer learn *one weight per piece-type-on-square*, which is exactly the granularity
chess knowledge lives at — a knight on e5 and a knight on a1 are different facts, and a
dense encoding would force the network to disentangle them.

Everything is encoded from **White's point of view**, always. This is a small decision
with a large payoff: a positive score always means "good for White", so there is no
sign-flipping scattered through the codebase waiting to be got wrong.

### Stage 4 — The OpenCL evaluation (the compute core)

**This is the stage to spend interview time on.**

#### The network

```
776  ──[dense + ReLU]──►  256  ──[dense + ReLU]──►  32  ──[dense]──►  1  ──[tanh]──►  centipawns
```

Three dense layers. Deliberately small: the point of the project is the *pipeline*, and
a small network makes the GPU/CPU comparison honest rather than hidden behind a
framework.

#### The kernels

`kernels/evaluate.cl` holds three kernels. Two of them are the same maths:

```c
__kernel void dense_relu(
    __global const float *inputs,   // [batch][in_size]
    __global const float *weights,  // [out_size][in_size]
    __global const float *biases,   // [out_size]
    __global float *outputs,        // [batch][out_size]
    const int in_size, const int out_size)
{
    int board_index  = get_global_id(0);   // which position
    int neuron_index = get_global_id(1);   // which output neuron

    if (neuron_index >= out_size) return;

    float total = biases[neuron_index];
    for (int i = 0; i < in_size; i++) {
        total += inputs[board_index * in_size + i]
               * weights[neuron_index * in_size + i];
    }
    outputs[board_index * out_size + neuron_index] = fmax(total, 0.0f);
}
```

**The parallel decomposition is the thing to be able to explain:**

- `get_global_id(0)` → which position in the batch
- `get_global_id(1)` → which output neuron

One work-item computes exactly one number of the output matrix. Scoring 30 positions
through the 256-neuron layer launches **7,680 independent dot products** with no
synchronisation between them. That is an embarrassingly parallel workload and precisely
what a GPU is for.

#### Why this workload actually needs a GPU

This is the question an interviewer *should* ask, and there is a real answer.

A single position evaluation is trivial — you would never reach for a GPU for it. But
answering *"what should I play?"* honestly requires a **depth-2 search**:

```
for each of my ~35 legal moves:
    for each of the opponent's ~35 replies:
        evaluate the resulting position
```

That is **~1,200 positions per question**, and measured on this machine a heavy
middlegame produces **1,816**. Crucially, all of them are *independent* — there is no
sequential dependency, so they can all be encoded first and shipped to the device as
one batch.

Measured on Intel Iris Xe (80 compute units):

| Batch size | Total time | Per position |
|---:|---:|---:|
| 1 | 0.786 ms | 0.786 ms |
| 32 | 5.1 ms | 0.160 ms |
| 256 | 29.3 ms | **0.114 ms** |

**~7× better throughput at batch 256.** The gain comes from amortising kernel launch
overhead and PCIe transfer across the batch, and from actually filling the device's
execution units. This is the number to quote — it turns "I used OpenCL" from a
buzzword into a measurement.

#### Why depth 2 and not depth 1

A depth-1 engine scores the position immediately after your move. It cannot see that the
opponent will simply take the piece you just moved. Here is the measured difference on a
position where White's queen on d5 is attacked by a pawn:

| Depth 1 recommends | Depth 2 recommends |
|---|---|
| `Qxf7+` (+1406) | `Qf5` (+1346) |
| — loses the queen to `Kxf7` | — saves the queen |

A coach that recommends hanging a queen is worse than no coach. Depth 2 is what makes
the "did I blunder?" feature honest — and it is also what makes the GPU batch worth
building, since it multiplies the position count by ~35×. **The correctness requirement
and the hardware justification are the same requirement.** That is a satisfying thing to
be able to say.

#### The host-side flow

```python
def run_network_on_device(self, input_matrix):
    input_buffer = pyopencl.Buffer(ctx, READ_ONLY | COPY_HOST_PTR,
                                   hostbuf=input_matrix.ravel())
    # layer 1: 776 -> 256, ReLU
    # layer 2: 256 -> 32,  ReLU
    # layer 3: 32  -> 1,   linear
    # squash:  tanh(raw / scale) * output_scale
    pyopencl.enqueue_copy(queue, answers, centipawn_buffer)
    self.queue.finish()
```

Three implementation details worth mentioning unprompted, because each is a real
optimisation:

1. **Weights are uploaded once at startup**, not per call. They are read-only device
   buffers that live for the process lifetime.
2. **Kernel objects are fetched once.** Writing `self.program.dense_relu` creates a
   *brand new* kernel object every time you touch the attribute — PyOpenCL emits a
   `RepeatedKernelRetrieval` warning about exactly this. We call
   `cl.Kernel(program, name)` once in `start()` and reuse the objects.
3. **Intermediate layers never leave the device.** Layer 1's output buffer is layer 2's
   input buffer. There is exactly one host→device transfer (the batch) and one
   device→host transfer (the scores) per call, regardless of network depth.

#### Correctness: how we know the kernels are right

A GPU kernel that computes the wrong thing quickly is worthless. `NumpyEngine` is a
line-for-line CPU reimplementation with an identical interface, used both as a fallback
and as a **test oracle**:

| Position | OpenCL | NumPy | Difference |
|---|---:|---:|---:|
| Start position | 0.00 | 0.00 | 0.000000 |
| White up a queen | 1355.45 | 1355.45 | 0.000000 |
| Black up a rook | −1023.39 | −1023.39 | 0.000000 |
| Italian Game | 49.98 | 49.98 | 0.000000 |
| Sicilian Najdorf | 271.96 | 271.96 | 0.000000 |
| K+P endgame | 247.71 | 247.71 | 0.000031 |

Worst disagreement: **0.00003 centipawns** — float32 rounding, nothing more.

Having a reference implementation with the same interface is a pattern worth naming in
an interview: it gives you a fallback path *and* a correctness oracle from one piece of
code.

### Stage 5 — RAG retrieval

`rag_store.py` runs in parallel conceptually (the agent may call it in the same turn as
the engine tools):

```
knowledge/openings.jsonl
   └─ 14 documents
        └─ TextChunker: 480 chars, 80 overlap
             └─ 44 chunks
                  └─ TfidfVectorizer (1–2 grams, English stop words)
                       └─ 44 × 2,294 sparse matrix
                            └─ cosine similarity vs the query
                                 └─ top 4 above threshold 0.02
```

Two design choices to defend:

**Why chunk with overlap?** A 480-character window can cut a sentence in half and
destroy the idea it contained. An 80-character overlap means any concept shorter than
80 characters survives intact in at least one chunk.

**Why TF-IDF rather than embeddings?** This is the choice most likely to be challenged,
and there is a real answer:

- **Cold start.** Embeddings mean downloading a model (90 MB+ for MiniLM). On a free
  hosting tier that is the difference between a demo that loads and one that times out.
- **The domain favours it.** Chess text is dense with exact tokens — *Najdorf*,
  *Nf3*, *zugzwang*. Lexical matching is genuinely strong here; this is not a domain
  full of paraphrase.
- **It is swappable.** Retrieval is behind a `search(query, k) -> passages` interface.
  Moving to embeddings touches `rag_store.py` and nothing else.

The honest counterpoint, which you should volunteer: TF-IDF misses semantic
paraphrase. Ask *"how do I stop losing pieces early"* and it will not reliably surface
the tactics document. That is the known cost of the choice.

Note the title and tags are prepended to each chunk's searchable text, so a query naming
an opening finds it even when the chunk body never repeats the name.

### Stage 6 — LLM synthesis

The tool results go back to Claude as `tool_result` blocks. Two rules the loop obeys,
both of which are API-correctness issues rather than style:

**1. Append the full response content, unmodified.**

```python
self.conversation.append({"role": "assistant", "content": response.content})
```

Not the text — the whole block list. The `tool_use` blocks must survive verbatim or the
follow-up request is malformed.

**2. All tool results go back in a *single* user message.**

```python
tool_result_blocks = []
for block in response.content:
    if block.type == "tool_use":
        tool_result_blocks.append({
            "type": "tool_result",
            "tool_use_id": block.id,        # must match
            "content": self.toolbox.run_tool(block.name, block.input),
        })
self.conversation.append({"role": "user", "content": tool_result_blocks})
```

Splitting parallel tool results across multiple messages silently trains the model to
stop making parallel tool calls. One message, every result.

The loop also checks `stop_reason == "refusal"` **before reading content**, because on a
refusal the content array can be empty and indexing `content[0]` would crash.

Claude then produces prose that cites the numbers it was given. It never invents an
evaluation, because it never has to.

---

## 3. Component reference

| File | Responsibility | Depends on | Knows about the LLM? |
|---|---|---|---|
| `parameters.py` | Every setting | nothing | — |
| `board_encoder.py` | FEN → 776 floats | numpy, chess | No |
| `kernels/evaluate.cl` | GPU maths | — | No |
| `opencl_engine.py` | Run the network | pyopencl, encoder | No |
| `chess_game.py` | Rules, state, depth-2 search | chess, engine | No |
| `rag_store.py` | Retrieval | sklearn | No |
| `agent.py` | Tool definitions + the loop | anthropic, all of the above | **Yes** |
| `main.py` | Web UI, orchestration | all of the above | Indirectly |

**Exactly one file knows the LLM exists.** Everything below `agent.py` is a plain
library you could import into a script, a test, or a different front end. This is the
property that makes the system testable — the entire compute and retrieval stack is
verifiable with zero API calls, which is exactly how it was validated.

### The four tools

| Tool | Input | Returns | Cost |
|---|---|---|---|
| `get_game_state` | — | FEN, turn, history, status | free |
| `evaluate_position` | FEN (optional) | one score + a plain-English reading | 1 position |
| `rank_candidate_moves` | FEN, how_many | best moves, sorted | ~1,800 positions, one batch |
| `search_chess_theory` | query, how_many | passages + sources | one sparse matmul |

Tool descriptions are written to be **prescriptive about when to call**, not just what
they do — *"Call this first whenever the user asks about 'this position'"*. Current
models are conservative about reaching for tools; stating the trigger condition in the
description measurably improves the call rate.

Every tool returns **JSON**, not prose. This is deliberate: it is unambiguous to parse,
it keeps units explicit (`score_centipawns` rather than a bare number), and it carries
provenance (`computed_by: "OpenCL"`, `search_depth: 2`) so the model can tell the user
where a number came from.

---

## 4. Design decisions and their justifications

### Why the LLM is an orchestrator, not an evaluator

An LLM asked to evaluate a chess position produces a plausible-sounding number that is
frequently wrong, with no way for the user to tell. By making evaluation a tool call:

- the number is **reproducible** — same position, same score, every time
- it is **auditable** — the UI shows every tool call the agent made
- it is **improvable independently** — training the network makes the coach better
  without touching a prompt
- the model's actual strength (explanation, planning, language) is what it is used for

### Why `parameters.py` is absolute

Not a style preference. Three concrete benefits:

1. **Tuning without reading code.** Change `CHESS_SEARCH_DEPTH` or `LLM_EFFORT` in one
   place; no hunting through six files.
2. **Environment portability.** The same code runs on Iris Xe locally and PoCL in Docker
   because the device preference is data, not a hard-coded branch.
3. **It makes the system legible.** Reading `parameters.py` top to bottom tells you what
   the project *is* — its shapes, its limits, its costs — before you read a line of
   logic.

### Why a NumPy fallback exists

Three jobs from one class:
- **Graceful degradation** — the demo runs on a machine with no OpenCL driver
- **Correctness oracle** — the differential test in §2 Stage 4
- **A performance baseline** — GPU speedup claims need a denominator

### Why the weights are constructed rather than random

A randomly initialised network outputs noise, which would make the demo meaningless on
day one. Instead the weights are *built* to reproduce a classic material +
piece-square-table evaluation exactly.

The interesting part is the trick needed to do this through ReLU, which throws away
negatives — and chess scores are frequently negative. The identity is:

```
relu(x) − relu(−x) = x     for every x
```

So the score is carried in **two** neurons, a positive part and a negative part:

| Layer | Neuron 0 | Neuron 1 |
|---|---|---|
| Hidden 1 | `relu(+score)` | `relu(−score)` |
| Hidden 2 | `relu(n0 − n1)` = `relu(+score)` | `relu(n1 − n0)` = `relu(−score)` |
| Output | `n0 − n1` = **score**, exactly | |

Every other neuron gets small random values with its onward weights zeroed, so it
contributes nothing now but is available as trainable capacity later.

**The verification that this works:** the starting position scores exactly `0.0`. It is
symmetric, so any error in the construction would show up as a non-zero number.

This is a good thing to be asked about, because the honest framing is strong: *this is a
real, ordinary, trainable neural network — we simply chose an informed initialisation
instead of a random one. Point a training loop at it and the OpenCL forward pass does
not change by a line.*

---

## 5. Interview questions you should expect

**Q: Why OpenCL and not CUDA?**
CUDA is NVIDIA-only. This machine has Intel Iris Xe integrated graphics, and the
deployment target is a free CPU-only container. OpenCL runs on all three — the same
`.cl` file executes on the Intel GPU locally and on PoCL in Docker with no changes.
Portability was the requirement; CUDA fails it.

**Q: Why Python instead of C++ for the OpenCL host code?**
Two reasons, one specific to this machine. First, `E:\OpenCL\lib\x64` is empty — only
the 32-bit import library ships in that SDK, so a 64-bit C++ build would not link
without rebuilding it. PyOpenCL never links a `.lib`; it loads the ICD loader
(`OpenCL.dll`) at runtime, so it works with the SDK exactly as installed. Second, a
single-language stack means the container needs no compiler and no build step. The
kernels are still real OpenCL C compiled by the driver — Python is only the host
program.

**Q: Is the GPU actually faster here?**
For one position, no — 0.786 ms including launch overhead. The win is throughput at
batch size: 0.114 ms per position at batch 256, about 7× better. That matters because
the real workload is a depth-2 search, which is ~1,800 independent positions per
question. The architecture is built around producing batches rather than single calls,
which is the point.

**Q: Where does this break at scale?**
Three places, in order. (1) The search is 2-ply — it cannot find a three-move
combination. (2) The kernel's inner loop reads weights from global memory with no
tiling or local-memory staging; a real implementation would use `__local` tiles and
vectorised loads. (3) TF-IDF retrieval is a dense cosine over every chunk — fine at 44
chunks, wrong at 4 million, where you would want an ANN index.

**Q: How do you know the GPU code is correct?**
Differential testing against a NumPy reference with an identical interface. Worst
disagreement across six varied positions is 0.00003 centipawns. Plus behavioural
assertions: symmetric position scores exactly 0.0, mate-in-one is found and scored
+100000, and an attacked queen gets retreated rather than hung.

**Q: What stops the LLM hallucinating an evaluation?**
It has no reason to produce one — the numbers arrive as tool results, and the system
prompt tells it to quote them. Structurally, its tools are read-only, so it cannot
corrupt the game state even if it wanted to. And the UI renders every tool call it made,
so a claim with no supporting call is visible to the user.

**Q: Why is depth 2 enough?**
It isn't, for strong play — and I'd say so. It is the minimum depth at which the
recommendation is *not actively harmful*, because it is the first depth that sees the
opponent's reply. For a coaching tool the bar is "does not recommend hanging a queen",
and depth 2 clears it. Going deeper needs alpha-beta pruning, at which point the batch
evaluation gets *more* valuable, not less, because you can score whole frontier levels
at once.

**Q: What would you do differently next time?**
Build the batch interface first. I initially wrote a single-position `evaluate_fen()`
and the depth-2 search was awkward to retrofit around it. Starting from
`evaluate_many()` and treating the single case as a batch of one would have been the
better shape from the start — it is what the hardware wants anyway.

---

## 6. Known limitations

Stated plainly. Volunteering these is stronger than being caught by them.

| Limitation | Why it's there | What fixes it |
|---|---|---|
| 2-ply search | Depth costs positions exponentially | Alpha-beta pruning to depth 4–6 |
| Untrained network | No labelled data in scope | Lichess PGN + Stockfish labels + backprop |
| 14-document corpus | Demonstrates the pipeline | A real opening book; ANN index |
| TF-IDF, not embeddings | Cold-start time on free hosting | Swap `rag_store.py` internals |
| No local-memory tiling | Readability over peak FLOPs | `__local` tiles, vectorised loads |
| No move-ordering heuristics | Not needed at depth 2 | Required before deeper search |

---

## 7. What to have open during the interview

| To show | Open this |
|---|---|
| The parallel decomposition | `kernels/evaluate.cl`, `dense_relu` |
| The batching argument | `chess_game.py`, `rank_looking_at_the_reply()` |
| The agent loop | `agent.py`, `ChessCoachAgent.ask()` |
| Configuration discipline | `parameters.py` |
| The ReLU sign trick | `tools/build_weights.py`, module docstring |
| It actually runs | the app, with the sidebar showing the real device |

If you can explain **the parallel decomposition**, **why depth 2 forces the batch**, and
**the tool loop**, you have covered the three things this project is actually about.
