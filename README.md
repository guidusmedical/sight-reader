# Sight reader

[![tests](https://github.com/guidusmedical/sight-reader/actions/workflows/tests.yml/badge.svg)](https://github.com/guidusmedical/sight-reader/actions/workflows/tests.yml)

**An AI pipeline that codes emergency room notes, knows when it is not sure, and flags records that look miscoded.**

![Three made-up notes with the words the reader relied on, its answers and the next step](docs/examples.svg)

Studies that use health records depend on someone turning free text into codes. I work on two of them, one with notes like these. This project asks how much of that reading a model can take on, how to tell when it should not, and whether it can catch the mistakes people make.

It learned from 300,000 public notes in NEISS, a national sample of US emergency rooms, drawn from 1.87 million injury visits. Each visit has a short note and the body part and diagnosis a trained coder assigned.

| On 60,000 notes from a year it never trained on | |
|---|---|
| Body part matches the human coder | **96.9%** |
| Diagnosis matches the human coder | **97.6%** |
| Notes it codes without a person | **93.7%**, and 2.1% of those differ from the coder |
| Planted coding errors found by rereading 2% of records | **99%** |

The name comes from the piano. Sight-reading is playing a page you have never seen, and the skill is knowing which bars to slow down for.

## Try it

The trained reader is included, so this works without the data or a graphics card.

```bash
git clone https://github.com/guidusmedical/sight-reader && cd sight-reader
pip install -e .
python -m sight_reader "72YOF TRIPPED ON RUG AND LANDED ON OUTSTRETCHED HAND, WRIST SWOLLEN. DX DISTAL RADIUS FRACTURE"
```

```
Body part  Lower Arm               74% sure         relied on: RADIUS, SWOLLEN, HAND
           could also be: Wrist
Diagnosis  Fracture                over 99% sure    relied on: FRACTURE
Next step  not sure enough, ask a person
```

Add the code on file to check it, or read a whole spreadsheet with a `note` column:

```bash
python -m sight_reader "60YOM TWISTED ANKLE. DX ANKLE FRACTURE" --diagnosis Laceration
python -m sight_reader --file notes.csv --out coded.csv
```

Please use made-up or public notes. The [model card](MODEL_CARD.md) says what it is and is not for.

## How it works

![Pipeline diagram](docs/pipeline.svg)

1. **Fast reader.** A small transformer (MiniLM, 22 million weights) fine-tuned on 300,000 coded notes from 2013 to 2015. It gives a body part and a diagnosis.
2. **Knowing when it is not sure.** Its confidence is calibrated on 2016 notes. The cutoff is then set so that at most 2% of accepted notes should differ from the human coder, using an exact statistical bound.
3. **Careful reader.** An open language model (Qwen3 4B) reads the unsure notes on the same computer, so no note leaves it. It sees similar notes people already coded, and a shortlist of likely codes. It is not told the first reader's answer. It must quote the words that support each code, and it can only pick codes on the list.
4. **A person decides the hard ones.** They get both answers and the quoted words. If the readers agree and the quotes are really in the note, it is marked for a quick check. Otherwise it gets a full read.
5. **Audit.** Records where the note strongly disagrees with the code on file go to the top of a reread list.

## Results

![Triage results](results/triage.png)

Everything below is from 60,000 notes from 2017, a year the fast reader was not trained or tuned on. "Right" means matching the human coder.

| | Body part | Diagnosis |
|---|---|---|
| Word counts and a linear model | 94.5% | 95.1% |
| Fast reader | **96.9%** | **97.6%** |

**It knows what it does not know.** The fast reader accepted 93.7% of notes, and 2.1% of those differed from the coder. On the notes it held back, it was right only 55% of the time.

**The language model helps a person, but cannot replace one.** I gave it 320 of the notes the fast reader held back.

| Hard notes, both codes right | |
|---|---|
| Fast reader | 49% (95% interval 43 to 54) |
| Language model | 52% (47 to 58) |
| At least one of the two | 70% (65 to 75) |
| Both, when they agree and the quotes check out | 65% (56 to 73) |

The first two are too close to call. But they miss different notes, so a person who sees both answers has the right one in front of them more often than with either alone. I have not yet tested whether that makes people faster or more accurate.

On 96 ordinary notes picked at random, the language model got 95 right and the fast reader 93.

**The shortlist matters, the examples did not.** On the same 96 hard notes, the language model got 60% right with the shortlist and 44% without it. Taking away the similar notes changed nothing (60% both ways).

**It finds coding mistakes.** I swapped 1% of codes for ones that often get mixed up with them. Rereading the top 2% of the list found 99% of the swaps. It also turned up what look like real ones. "FRAC ANKLE 60YOM FELL DOWN STAIRS AT HOME DX: FRAC ANKLE" is on file as a laceration.

Accuracy was similar for men and women and ranged from 94.1% to 95.6% across race groups. By age it was lowest for people 65 and over, at 93.9%, and highest for ages 5 to 17, at 96.2%. See [`results/subgroups.csv`](results/subgroups.csv).

## What did not go as planned

* **The 2% promise was missed by a hair.** The limit was set on 2016 notes. On 2017 notes the error was 2.05%. The guarantee only holds if new notes look like the old ones, and each year drifts a little. In real use the limit would need regular rechecking.
* **Agreement was not good enough.** At first, a hard note was coded without a person when both readers agreed. Partway through the run they were right on only about 7 in 10 of those notes, so I changed the design and a person now decides all of them. Trusting agreement would have raised the overall error from 2.1% to about 2.9%. Because I made that change after seeing results from the test year, a fresh year would be a fairer test of it.
* **Quotes were often not exact.** In 22% of the hard notes, at least one quote was not in the note word for word. Some were small rewordings, and some were the name of the code instead of words from the note. Those notes get a full read.

## Reproduce it

You need the data ([instructions](data/README.md)), the MiniLM encoder in ONNX form, and a folder with an open chat model. I used [this copy of all-MiniLM-L6-v2](https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz) and Qwen3-4B-Instruct-2507. My run used the smaller 4 bit version of its weights, so the full version may score a little differently.

```bash
pip install -e ".[test]"
pytest -q
python scripts/01_train.py --records data/injuries.csv --encoder models/minilm --out work
python scripts/02_triage.py --work work --out results
python scripts/03_second_opinion.py --work work --encoder models/minilm --model models/qwen3-4b-instruct --out results
python scripts/04_report.py --work work --out results
python scripts/06_package.py --work work --encoder models/minilm --results results
python scripts/07_examples.py --out docs/examples.svg
```

Training took 23 minutes on a 4 core computer with no graphics card. The language model took about 4 seconds a note.

`scripts/05_blind_review.py` makes a sheet for a person to code notes without seeing any answers, then scores the coder and the model against it.

| | |
|---|---|
| `encoder.py`, `calibrate.py` | the fast reader, honest confidence, and limits with a statistical bound |
| `retrieve.py`, `llm.py`, `local.py` | similar notes, the language model prompt, and answers held to a fixed form |
| `triage.py`, `audit.py` | who reads each note, and which records to reread |
| `ready.py` | the trained reader behind the command line tool |

## Limits

* "Right" means matching one human coder, and coders make mistakes too. Some of the 2% are the coder's errors, which is the point of the audit.
* The training and test notes come from the same group of hospitals. A new hospital would need its own check.
* The language model was trained by others on public text, which may include some of these notes.
* Notes naming the diagnosis make this easier than most chart review. Longer notes, or notes written by patients, would be harder.
* The language model results come from a sample of notes, not all of them. The intervals show how much that matters.
* Swapped codes are a stand-in for real mistakes, which may be subtler.
* This is a research project. It is not for patient care or billing.

## Related work

* A [November 2026 preprint](https://sciety.org/articles/activity/10.64898/2026.11.30.26369304) had a large language model code 2025 NEISS notes with help from the coding manual. It reported 64% for diagnosis and 59% for body part in its best setup. The notes, code lists and scoring differ, so the numbers are not directly comparable. Learning from past coded notes, and using the language model only where it is needed, is the main difference here.
* Burford and colleagues ([JAMA Network Open, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11322845)) found that ChatGPT-4 invented details and misread negations in similar notes. That is why every quote is checked here.

## Checks

The tests and the held out year are there so the results do not have to be taken on trust. 48 tests cover the statistics, the quote check, the triage rules, the data split and the trained reader itself.

MIT License for the code. The data are public. The included reader is fine-tuned from all-MiniLM-L6-v2, which is under the Apache 2.0 license.
