# Dataset — Default of Credit Card Clients (Taiwan)

## Overview

This dataset contains information on default payments, demographic factors, credit data, payment history, and monthly bill statements of credit card clients in Taiwan from **April 2005 to September 2005** (30,000 records, 25 variables).

Raw data files (`*.csv`, `*.parquet`) are gitignored. Place the dataset file at:

```text
data/UCI_Credit_Card.csv
```

## Data Dictionary (25 Variables)

### Identifier & Target

| Variable | Description |
|---|---|
| `ID` | Unique ID of each client |
| `default.payment.next.month` | Target variable — default payment in the next month (`1` = yes, `0` = no) |

### Credit & Demographic Features

| Variable | Description |
|---|---|
| `LIMIT_BAL` | Amount of given credit in NT dollars (includes individual and family/supplementary credit) |
| `SEX` | Gender (`1` = male, `2` = female) |
| `EDUCATION` | Education level (`1` = graduate school, `2` = university, `3` = high school, `4` = others, `5` = unknown, `6` = unknown; `0` also appears in raw data as undocumented) |
| `MARRIAGE` | Marital status (`1` = married, `2` = single, `3` = others; `0` also appears in raw data as undocumented) |
| `AGE` | Age in years |

### Repayment Status History

Scale for `PAY_0` through `PAY_6`:
- `-2`: No payment due (no balance / inactive)
- `-1`: Paid in full
- `0`: At least the minimum payment made (revolving balance remains, legally current)
- `1`–`8`: Payment delay for 1 to 8 months
- `9`: Payment delay for 9 months and above

| Variable | Description |
|---|---|
| `PAY_0` | Repayment status in September 2005 |
| `PAY_2` | Repayment status in August 2005 |
| `PAY_3` | Repayment status in July 2005 |
| `PAY_4` | Repayment status in June 2005 |
| `PAY_5` | Repayment status in May 2005 |
| `PAY_6` | Repayment status in April 2005 |

### Monthly Bill Statements (NT Dollars)

| Variable | Description |
|---|---|
| `BILL_AMT1` | Amount of bill statement in September 2005 |
| `BILL_AMT2` | Amount of bill statement in August 2005 |
| `BILL_AMT3` | Amount of bill statement in July 2005 |
| `BILL_AMT4` | Amount of bill statement in June 2005 |
| `BILL_AMT5` | Amount of bill statement in May 2005 |
| `BILL_AMT6` | Amount of bill statement in April 2005 |

### Previous Payment Amounts (NT Dollars)

| Variable | Description |
|---|---|
| `PAY_AMT1` | Amount of previous payment in September 2005 |
| `PAY_AMT2` | Amount of previous payment in August 2005 |
| `PAY_AMT3` | Amount of previous payment in July 2005 |
| `PAY_AMT4` | Amount of previous payment in June 2005 |
| `PAY_AMT5` | Amount of previous payment in May 2005 |
| `PAY_AMT6` | Amount of previous payment in April 2005 |

## Acknowledgements

Any publications based on this dataset should acknowledge the following:

> Lichman, M. (2013). UCI Machine Learning Repository [http://archive.ics.uci.edu/ml]. Irvine, CA: University of California, School of Information and Computer Science.

Original source: [UCI Machine Learning Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).
