# Dataset Download Instructions

## Dataset 1 — Ling-Spam (Androutsopoulos et al., 2000)
Available via GitHub:
```
https://github.com/GomathiRagavi/email-spam-detection
File: lingspam.csv/lingspam.csv
```

## Dataset 2 — Enron Spam (Wiechmann, 2023)
```
https://github.com/MWiechmann/enron_spam_data
File: enron_spam_data.csv
```

## Dataset 3 — SMS Spam Collection (Almeida et al., 2011)
```
https://github.com/justmarkham/pycon-2016-tutorial
File: data/sms.tsv
```

Ling-Spam and SMS Spam are downloaded automatically by the experiment code.
Enron must be downloaded manually and placed where the scripts expect it
(for `real_gan/`, anywhere inside the Drive folder set in `PROJECT_DIR`).
Do NOT commit dataset CSV files to this repository.
