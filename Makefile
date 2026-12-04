.PHONY: install logs index api ui test eval gate docker
install:  ; pip install -r requirements.txt
logs:     ; python scripts/generate_logs.py
index:    ; python scripts/build_index.py
api:      ; uvicorn forgemind.api.main:app --reload --port 8000
ui:       ; streamlit run ui/app.py
test:     ; pytest -q
eval:     ; python eval/run_eval.py
gate:     ; python eval/run_eval.py --gate
docker:   ; docker compose up --build
