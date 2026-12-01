# Datasets

## Track B: wearable activity recognition (plan §4.2)

Downloaded 2026-11-11 from the UCI Machine Learning Repository into `data/raw/<name>/` (git-ignored),
extracted into `data/raw/<name>/x/`. All four are licensed **CC BY 4.0** (UCI dataset pages).
Parser: `src/decomp/data_har.py`; audit: `python scripts/00_har.py --check` →
`results/logs/har_check.txt`; caches `data/cache/<name>.npz`; splits `data/splits/<name>.json`.
Deviations: DEVIATIONS.md D10–D14.

| Dataset | Archive URL | SHA-256 (outer archive) |
|---|---|---|
| uci_har | https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip | `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031` |
| mhealth | https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip | `16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0` |
| harth | https://archive.ics.uci.edu/static/public/779/harth.zip | `2ab54d6b11467ddbe998dfb60355f9f1ae181b0af7a89e7c78bb7af2cf16b64a` |
| wisdm | https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip | `6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469` |

Nested archives: `UCI HAR Dataset.zip` `2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0`;
`wisdm-dataset.zip` `1cf32e8d3a0ecc101bd299fba22545273dcb7de1c9565e0b7844abdfbc6b1695`.

Summary after windowing and the 600-window cap:

| Dataset | Subjects (usable) | Windows | Pure windows | Channels | Classes (stored codes) | Folds (held-out sizes) |
|---|---|---|---|---|---|---|
| uci_har | 30 | 10,299 | 10,299 (supplied labels) | 6 | 1–6 | official: 21 fit / 9 held-out |
| mhealth | 10 | 6,000 | 5,970 | 15 | 0 (null, excluded from probe), 1–12 | 2,2,2,2,2 |
| harth | 22 | 13,200 | 12,012 | 6 | 1–8, 13, 14, 130, 140 | 5,5,4,4,4 |
| wisdm | 51 | 28,310 | 28,310 | 3 | 0–17 (= letters A–S without N, sorted) | 11,10,10,10,10 |

### UCI HAR (ID 240) — DOI 10.24432/C54S4K
Citation: Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., Parra, X. (2013). Human Activity
Recognition Using Smartphones. UCI ML Repository. Intro paper: Anguita et al., "A Public Domain
Dataset for Human Activity Recognition using Smartphones", ESANN 2013.
Layout (README-verified, matches §4.2): `UCI HAR Dataset/{train,test}/Inertial Signals/body_acc_{x,y,z}_*.txt`,
`body_gyro_{x,y,z}_*.txt` (one 128-value window per row, 50 Hz, 50% overlap; body acc in g, gyro in rad/s),
`subject_*.txt` (1–30), `y_*.txt` (1 WALKING, 2 WALKING_UPSTAIRS, 3 WALKING_DOWNSTAIRS, 4 SITTING,
5 STANDING, 6 LAYING). Channels: body_acc_xyz, body_gyro_xyz. Train subjects (fit): 1 3 5 6 7 8 11 14 15 16
17 19 21 22 23 25 26 27 28 29 30; test (held-out): 2 4 9 10 12 13 18 20 24. Cap has no effect (max 409/subject).

### MHEALTH (ID 319) — DOI 10.24432/C5TW22
Citation: Banos, O., Garcia, R., Holgado-Terriza, J.A., Damas, M., Pomares, H., Rojas, I., Saez, A.,
Villalonga, C. mHealthDroid: a novel framework for agile development of mobile health applications.
IWAAL 2014 (doi 10.1007/978-3-319-13105-4_14).
Layout (README-verified, matches §4.2; README numbering typo, D14): `MHEALTHDATASET/mHealth_subject<N>.log`,
24 tab-separated columns: 1–3 chest acc, 4–5 ECG, 6–8 left-ankle acc, 9–11 left-ankle gyro, 12–14
left-ankle magnetometer, 15–17 right-lower-arm acc, 18–20 right-lower-arm gyro, 21–23 right-lower-arm
magnetometer, 24 label (0 null, 1–12 activities). 50 Hz. Channels used (15): chest acc xyz, left-ankle
acc xyz + gyro xyz, right-arm acc xyz + gyro xyz.

### HARTH (ID 779) — DOI 10.24432/C5NC90
Citation: Logacjov, A., Bach, K., Kongsvold, A., Bårdstu, H.B., Mork, P.J. (2021). HARTH: A Human
Activity Recognition Dataset for Machine Learning. Sensors 21(23):7853.
Layout: no README in the archive; verified against the UCI page and CSV headers (D10).
`harth/S0xx.csv` (22 subjects: 6, 8, 9, 10, 12–29), columns `timestamp, back_x, back_y, back_z, thigh_x,
thigh_y, thigh_z, label` (acc in g, 50 Hz stated); extra `index` column in S015, S021; unnamed leading
column in S023. S006 timestamps step 10 ms (D11). Labels: 1 walking, 2 running, 3 shuffling,
4 stairs up, 5 stairs down, 6 standing, 7 sitting, 8 lying, 13 cycling (sit), 14 cycling (stand),
130 cycling (sit, inactive), 140 cycling (stand, inactive). Runs split at recording gaps (D12).
Channels used (6): back xyz, thigh xyz.

### WISDM Smartphone and Smartwatch Activity and Biometrics (ID 507) — DOI 10.24432/C5HK59
Citation: Weiss, G. (2019). WISDM Smartphone and Smartwatch Activity and Biometrics Dataset.
UCI ML Repository.
Layout (README-verified): `wisdm-dataset/raw/phone/accel/data_<subject>_accel_phone.txt`, subjects
1600–1650 (51), lines `subject,activity_code,timestamp,x,y,z;`; 18 activity letters A–S without N
(`activity_key.txt`: A walking, B jogging, C stairs, D sitting, E standing, F typing, G teeth, H soup,
I chips, J pasta, K drinking, L sandwich, M kicking, O catch, P dribbling, Q writing, R clapping,
S folding). Timestamps in ns (device counter, not Unix epoch). Sampling rate is 20, 25 or 50 Hz
depending on subject (D13). All 4,804,403 rows parse (0 dropped). Channels used (3): phone acc xyz.

### Folds (seed 20261111; inner validation `default_rng(0)`), from `data/splits/*.json`

- uci_har fold 0: held-out 2 4 9 10 12 13 18 20 24; inner-val 8 17 21 25; probe classes 1–6.
- mhealth held-out: f0 {6,8} f1 {5,7} f2 {4,10} f3 {2,3} f4 {1,9}; probe classes 1–12 in all folds.
- harth held-out: f0 {6,9,13,14,19} f1 {8,15,17,21,26} f2 {20,22,27,28} f3 {10,12,18,29} f4 {16,23,24,25}.
  Dropped probe classes (0 pure eval windows): f0 140; f2 14, 140; f3 140.
- wisdm held-out: f0 {1602 1605 1606 1613 1618 1619 1629 1630 1633 1638 1639}
  f1 {1601 1607 1620 1621 1622 1623 1632 1640 1641 1645} f2 {1600 1609 1610 1611 1614 1625 1634 1643 1644 1650}
  f3 {1612 1624 1627 1628 1631 1635 1636 1637 1646 1649} f4 {1603 1604 1608 1615 1616 1617 1626 1642 1647 1648};
  all 18 classes kept in every fold.
