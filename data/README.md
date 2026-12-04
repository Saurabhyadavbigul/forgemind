# Data guide

## 1. Sample data (already included)

`data/sample_docs/` has five short maintenance guides written for this demo plus
`maintenance_logs.csv` (synthetic, regenerate with `python scripts/generate_logs.py`).
Enough to run and test everything.

## 2. Real public documents (download yourself)

Search these names and download the PDFs into `data/raw/`:

| Document | Publisher | Covers |
|---|---|---|
| Improving Motor and Drive System Performance: A Sourcebook for Industry | U.S. Department of Energy | motors, drives |
| Improving Pumping System Performance: A Sourcebook for Industry | U.S. Department of Energy | pumps, cavitation |
| Improving Compressed Air System Performance: A Sourcebook for Industry | U.S. Department of Energy | compressors |
| Control of Hazardous Energy (Lockout/Tagout), OSHA 3120 | OSHA | lockout tagout |
| Bearing maintenance handbook | a bearing manufacturer's website | bearings, lubrication |

Keep the folder to 8-10 PDFs at first. Then:

```bash
# in .env
FM_DOCS_DIR=data/raw
python scripts/build_index.py
```

Copy `data/sample_docs/surface_defects_sop.md` and `maintenance_logs.csv` into `data/raw/`
as well if you want the defect workflow to keep working.

## 3. Defect images

NEU surface defect dataset (NEU-DET) on Kaggle: 1,800 grayscale 200x200 images in six classes
(crazing, inclusion, patches, pitted surface, rolled-in scale, scratches). Use your trained model
from the Kaggle project; export it with `scripts/export_defect_model.py`.

## 4. Golden evaluation set for real documents

`eval/golden_set.jsonl` matches the sample docs. For real PDFs write 40-50 questions yourself:

```json
{"id": "r01", "question": "...", "relevant": [{"doc": "file.pdf", "section": "heading text"}], "answerable": true}
```

- Read the PDFs and write questions an engineer would actually ask, in plain words.
- `section` must be a piece of the heading the answer sits under (see `data/index/chunks.jsonl`).
- Add 5-6 out-of-scope questions with `"answerable": false`.
- Run: `python eval/run_eval.py --golden eval/golden_real.jsonl`
