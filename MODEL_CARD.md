# Model card: the fast reader

**What it is.** A small transformer that reads a short injury note and gives one of 26 body parts and one of 30 diagnoses, with a confidence for each. It is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0) with two answer layers added, then fine-tuned. The weights in `sight_reader/model` are stored at half precision (46 MB).

**What it is for.** Research and teaching: coding short injury notes, choosing which ones a person should read, and finding records to recheck.

**What it is not for.** Patient care, billing, or any decision about one person. It has not been tested on full charts, other languages, or notes written outside the NEISS hospitals. Do not run identifiable patient notes through it unless your institution allows it.

**Training data.** 300,000 public NEISS notes from 2013 to 2015. Limits were set on 60,000 notes from 2016 and tested on 60,000 from 2017. Notes copied across years were dropped.

| Tested on 2017 notes | |
|---|---|
| Body part | 96.9% (95% interval 96.8 to 97.1) |
| Diagnosis | 97.6% (97.5 to 97.8) |
| Both | 95.2% |
| Coded without a person | 93.7%, of which 2.1% differ from the coder |
| Average gap between stated confidence and accuracy | 0.4 points for body part, 0.3 for diagnosis |

The stored copy gives the same answer as the tested one on more than 99.9% of these notes.

**Fairness.** The share with both codes right was 95.1% for women and 95.4% for men, 94.1% to 95.6% across race groups, and 93.9% to 96.2% across age groups, lowest at 65 and over. The groups are in [`results/subgroups.csv`](results/subgroups.csv).

**Known weak spots.**

* It copies the habits of the coders it learned from, including their mistakes.
* Injuries on a border, such as the distal radius, can fairly be coded as wrist or lower arm. Face or head, and wrist or lower arm, are among the pairs it is most often unsure about.
* The highlighted words show which ones move the confidence most. They are a clue, not a full explanation.
* The 2% error limit holds only while new notes look like the 2016 ones.
