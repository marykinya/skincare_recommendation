# Data quality report

- Run date: 2027-01-01
- Products in catalogue: 4929
- Available products: 4719
- New products added: 130
- Pages visited: 5118
- Failed requests: 0

| Check | Result | Detail |
|---|---|---|
| All columns present | Pass | ok |
| No duplicate products | Pass | 0 rows share an ID and name |
| No missing product_id | Pass | 0 missing |
| No missing product_name | Pass | 0 missing |
| No missing product_url | Pass | 0 missing |
| No missing product_type | Pass | 0 missing |
| Product types are known | Pass | ok |
| Prices are between £0 and £5,000 | Pass | 0 out of range |
| Ratings are between 0 and 5 | Pass | 0 out of range |
| Available products have ingredients | Pass | 100.0% have ingredients (minimum 90%) |
| No products were lost | Pass | 4799 before, 4929 after |
| Most pages loaded | Pass | 0 of 5118 requests failed (0%) |
| Prices did not jump | Warning | 3 prices changed more than 3x (e.g. 15061691 £34.63 to £8.80, 10983981 £27.00 to £100.00, 11200054 £4.00 to £16.00) |
| Ingredient lists look complete | Warning | 42 lists with fewer than 3 items |
| Brands are filled in | Pass | 1.1% of available products (not counting gift sets) have no brand |
| Ingredients come from one source | Warning | 2.5% of available products still use 2021 Kaggle ingredients |
