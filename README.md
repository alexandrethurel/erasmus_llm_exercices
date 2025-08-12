\# 🤖 Robot Command Chain



A modular Python project that orchestrates a \*\*complete voice-command pipeline for a grid-based mobile robot\*\*, using a verified, multi-step architecture based on:



1\. 🎤 Speech-to-text (via Vosk)

2\. 🔍 Natural language command analysis

3\. 🧭 Path planning based on the environment

4\. 🧾 Conversion into robot-friendly instructions (e.g., `left`, `forward`)

5\. ✅ Verification at every step for robustness and traceability



---



\## 📁 Project Structure



```

scripts/

│

├── analyse/         ← Parses semantic/spatial intent from user command

│   ├── prompt.py

│   ├── parsing.py

│   ├── client.py

│   ├── verification.py

│   └── benchmark.py

│

├── decision/        ← Computes optimal path (e.g., A\* or Dijkstra)

│   ├── prompt.py

│   ├── parsing.py

│   ├── client.py

│   ├── verification.py

│   └── benchmark.py

│

├── convertion/      ← Translates path into robot-friendly instructions

│   ├── prompt.py

│   ├── parsing.py

│   ├── client.py

│   ├── verification.py

│   └── benchmark.py

│

├── speech\_to\_text.py        ← Speech recognition using Vosk

├── chain.py                 ← Main MCP pipeline logic

├── benchmark\_template.py    ← Reusable benchmark base

│

models/

└── vosk\_models/     ← Vosk acoustic/language models

```



---



\## ⚙️ Pipeline Overview



The system follows this multi-step verified pipeline:



```

🎤 Audio input (.wav)

&nbsp;  ↓

📄 Speech-to-text

&nbsp;  ↓

🧠 Prompt \& environment analysis

&nbsp;  ↓

🗺️ Path planning (grid, objects, robot)

&nbsp;  ↓

🤖 Movement instructions (left, up, ...)

```



Each step includes a \*\*dedicated verification function\*\* to validate output consistency.



---



\## 🚀 Getting Started



\### 1. Requirements



\- Python 3.10+

\- Install dependencies:

&nbsp; ```bash

&nbsp; pip install -r requirements.txt

&nbsp; ```

\- Place a supported Vosk model (e.g. `vosk-model-small-fr`) inside `models/vosk\_models/`.



\### 2. Run the pipeline



Using the CLI:



```bash

python main.py --audio\_path samples/command.wav

```



Or directly in Python:



```python

from scripts.chain import full\_chain



audio\_path = "samples/command.wav"

result = full\_chain.invoke(audio\_path)



print(result\["instructions"])  # \['left', 'forward', 'forward', ...]

```



---



\## ✅ Verification Layer



Each module includes a dedicated `verification.py` file to validate results:



| Step           | File                             | Checks                             |

|----------------|----------------------------------|------------------------------------|

| Speech-to-text | `speech\_to\_text.py`              | Transcription confidence/length    |

| Analysis       | `analyse/verification.py`        | Command parsing, map consistency   |

| Planning       | `decision/verification.py`       | Valid path, no wall collisions     |

| Conversion     | `convertion/verification.py`     | Instruction-path match             |



---



\## 🔍 Example: Complex Natural Command



Voice command:



> "Go behind the red box, then move next to the blue one, and finally go in front of the door."



Final output:



```json

\["left", "left", "forward", "right", "forward", "forward", "right", "forward"]

```



---



\## 🧪 Benchmarks



Each module includes its own benchmark script for testing:



```bash

python scripts/analyse/benchmark.py

python scripts/decision/benchmark.py

python scripts/convertion/benchmark.py

```



---



\## 🛠️ Advanced Usage



\### Add a new detectable object



\- Extend object recognition in `analyse/parsing.py`

\- Update map dictionary sent to the pipeline



\### Change pathfinding algorithm



\- Modify `decision/client.py` to use a different path strategy (e.g., BFS, Dijkstra)



---



\## 🔐 Environment Variables



Duplicate `.env.exemple` as `.env` and configure any necessary settings.



---



\## 🧠 LangChain Architecture (MCP)



This project uses a \*\*Multi-Chain Prompting (MCP)\*\* strategy with LangChain. It does \*\*not\*\* rely on a full agent, but on a \*\*deterministic and modular pipeline\*\* using `RunnableLambda` chains:

