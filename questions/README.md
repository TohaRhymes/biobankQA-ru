# RuLLM-Bio questions

`biobankqa_v0.jsonl` — 61 items written by experts of the D.O. Ott Research Institute of Obstetrics, Gynecology and Reproductology: 47 multiple-choice questions (`type: "mcq"`) and 14 open situational tasks (`type: "open"`). One JSON object per line.

| Field | Meaning |
|---|---|
| `id` | `mcq_NNN` or `open_NNN` |
| `question`, `options` | text in Russian; `options` is an A–D mapping for MCQ, `null` for open tasks |
| `gold_answer`, `gold_letters` | answer key for MCQ (letters in the original option order); empty for open tasks |
| `gold_source` | how the key was read from the expert's source document: `red_marked` (43), `bold_marked` (1), `multiple_correct` (3, several correct letters in `gold_letters`); `null` for open tasks |
| `options_shuffled`, `shuffle_map_to_*`, `gold_*_shuffled` | the option order shown to models in the study and its mapping back to the original order |

Open tasks have no answer key; they were scored by expert and LLM-judge rubrics described in the paper.

Rights: see `../RIGHTS-STATUS.md` and `../DATA-LICENSE.md`.
