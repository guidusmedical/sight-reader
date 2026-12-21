# Data

The notes come from the National Electronic Injury Surveillance System (NEISS), a public sample of US emergency room visits run by the Consumer Product Safety Commission. The records have no names, and brand names are blanked. This project uses the 2013 to 2017 copy in [hadley/neiss](https://github.com/hadley/neiss) (CC0), at commit `09ed9eb`.

The records are not stored here. To get them:

```bash
git clone --depth 1 https://github.com/hadley/neiss
Rscript scripts/00_get_data.R neiss/data/injuries.rda data/injuries.csv
```
