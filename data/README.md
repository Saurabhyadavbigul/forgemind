# Data guide

## 1. Sample data (already included)

`data/sample_docs/` has five short maintenance guides written for this demo plus
`maintenance_logs.csv` (synthetic, regenerate with `python scripts/generate_logs.py`).
Enough to run and test everything.

## 2. Real public documents (the evaluated corpus)

```bash
python scripts/download_manuals.py     # downloads + verifies the 3 DOE PDFs, copies the demo SOP and logs
python scripts/build_index.py          # data/raw is the default docs folder once it has documents
```

| File | Document | Publisher | Source |
|---|---|---|---|
| doe_motors.pdf | Improving Motor and Drive System Performance: A Sourcebook for Industry | U.S. DOE | downloaded by the script |
| doe_pumps.pdf | Improving Pumping System Performance: A Sourcebook for Industry | U.S. DOE | downloaded by the script |
| doe_compressed_air.pdf | Improving Compressed Air System Performance: A Sourcebook for Industry | U.S. DOE | downloaded by the script |
| osha_3120_lockout.pdf | Control of Hazardous Energy (Lockout/Tagout), OSHA 3120 | OSHA | **by hand** (osha.gov blocks scripted downloads) |

The script checks every file: it must start with `%PDF`, and its size and SHA-256 must match the edition `eval/golden_real.jsonl` was labelled on. For OSHA 3120 it prints the official URL, the expected SHA-256, and how to add the file to a Hugging Face Space.

A file that cannot be read (corrupt, password-protected, or scanned without a text layer) is skipped with a warning and listed under `skipped_documents` in `data/index/meta.json` and `/health`. The index build fails only if no document loads. Scanned manuals need OCR first.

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
