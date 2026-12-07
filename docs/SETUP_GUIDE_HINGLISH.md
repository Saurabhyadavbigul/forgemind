# ForgeMind – Step-by-step Setup Guide (Hinglish)

Code poora ready hai. Tumhe bas apne laptop pe chalana hai, asli data daalna hai, numbers measure karne hain aur deploy karna hai.

---

## Step 0: Zaroori cheezein (15 min)

1. **Python 3.10 ya 3.11** install karo (python.org). Install karte waqt "Add to PATH" tick karna.
2. **VS Code** aur **Git** install karo.
3. **Groq API key** (free): console.groq.com pe sign up karo → API Keys → Create. Key copy kar lo.

## Step 1: Project chalao (30 min)

Zip extract karo, folder VS Code me kholo, terminal kholo:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Mac/Linux

pip install -r requirements.txt   # pehli baar 5-10 min lagega (PyTorch download hota hai)
copy .env.example .env            # Mac/Linux: cp .env.example .env
```

`.env` file kholo aur `GROQ_API_KEY=` ke aage apni key paste karo.

```bash
python scripts/build_index.py     # pehli baar bge models download honge (~500 MB)
streamlit run ui/app.py
```

Browser me `http://localhost:8501` khulega. Pucho: *"Conveyor motor is overheating, what should I check?"*

✅ Answer citations [1] [2] ke saath aaye to setup complete.

**🛠️ Troubleshoot tab (v2 agent):** problem likho → agent zarurat ho to ek sawaal puchta hai → manuals/logs search karta hai → DRAFT work order banata hai. Confirm ke liye apna naam, Reject ke liye reason dena zaruri hai; uske baad JSON/PDF download. Bina API calls ke UI dekhna ho to `FM_AGENT_FAKE_LLM=1` set karke `streamlit run ui/app.py` chalao (scripted demo planner).

**Problem aaye to:**
- `GROQ_API_KEY is not set` → `.env` me key check karo, file ka naam `.env` hi ho (`.env.txt` nahi).
- `Index was built with ... but the app is using ...` → `python scripts/build_index.py` dobara chalao.
- Internet slow hai → `.env` me `FM_LLM_PROVIDER=offline` karke bina key ke bhi chala sakte ho.

## Step 2: Tests aur evaluation (15 min)

```bash
pytest -q                         # 211 tests pass, 1 skip (Qdrant server test) hone chahiye
python eval/run_eval.py           # eval/reports/latest.md me report banegi
```

UI ke **🧪 Evaluation** tab me ablation table dikhegi.

## Step 3: Asli data daalo (Day 2-3)

1. `data/README.md` me di gayi PDFs download karke `data/raw/` me rakho.
2. `surface_defects_sop.md` aur `maintenance_logs.csv` ko bhi `data/raw/` me copy karo.
3. `.env` me `FM_DOCS_DIR=data/raw` karo.
4. `python scripts/build_index.py`
5. **Golden set banao:** PDFs padh ke 40-50 sawaal likho (format `data/README.md` me hai), `eval/golden_real.jsonl` me save karo.
6. `python eval/run_eval.py --golden eval/golden_real.jsonl`

👉 **Yahi tumhare resume ke asli numbers hain.** Dense vs hybrid vs hybrid_rerank ka fark yahan dikhega.

## Step 4: Apna defect model jodo (Day 4)

1. Kaggle notebook me `scripts/export_defect_model.py` ka `export(model, ...)` chalao.
2. `defect_model.onnx` ko `models/` folder me rakho.
3. `.env` me `FM_DEFECT_LABELS=` me apni classes training wale order me likho (segmentation model me background class ho to `background` sabse pehle).
4. App restart karo → sidebar me "Defect model: loaded" dikhega → image upload karke test karo.

Model nahi jod paaye to bhi chalega: UI me defect type manually choose karne ka option hai.

## Step 5: GitHub pe daalo (Day 5)

```bash
git init
git add .
git commit -m "ForgeMind: AI maintenance copilot"
git branch -M main
git remote add origin https://github.com/<your-username>/forgemind.git
git push -u origin main
```

`.env` (API key) automatically push nahi hogi, `.gitignore` me hai. GitHub pe **Actions** tab me CI (tests + eval gate) apne aap chalega, green tick aana chahiye.

## Step 6: Deploy (Day 6)

1. huggingface.co pe account → **New Space** → SDK: **Docker** → naam `forgemind`.
2. Space ki **Settings → Variables and secrets** me secret add karo: `GROQ_API_KEY`.
3. Space ka git URL lo aur push karo:
   ```bash
   git remote add space https://huggingface.co/spaces/<username>/forgemind
   git push space main
   ```
4. Build 10-15 min leta hai. Phir public link milega → README aur resume me daalo.

## Step 7: Polish (Day 7)

- README ki **Results** table me apne numbers bharo.
- 2 minute ka demo video banao: sawaal → answer + citations → image upload → dashboard → evaluation tab.
- Resume aur 1-page report me numbers update karo.

---

## Kaun si file kya karti hai

| File | Kaam |
|---|---|
| `forgemind/ingest/loaders.py` | PDF/Markdown/CSV padhta hai, font size se headings pehchanta hai |
| `forgemind/ingest/chunker.py` | Section ke andar chunks banata hai (overlap + header) |
| `forgemind/retrieval/indexes.py` | BM25 (sparse matrix) aur vector search |
| `forgemind/retrieval/retriever.py` | Hybrid search + RRF + rerank + diversity cap |
| `forgemind/agent/pipeline.py` | Poora flow yahi jodta hai |
| `forgemind/agent/cache.py` | Answer cache (exact match; similarity opt-in, safety checks ke saath) |
| `forgemind/agent/router.py` | Small vs large model decide karta hai |
| `forgemind/agent/guardrails.py` | Injection block, citation check |
| `forgemind/agent/defect_tool.py` | Tumhara defect model chalata hai |
| `forgemind/llm/client.py` | Groq/Gemini call, retry, streaming |
| `eval/run_eval.py` | Saare metrics + ablation |
| `ui/app.py` | Streamlit app |
