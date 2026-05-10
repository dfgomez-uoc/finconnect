# Corpus Composition Report

_Generated_: `2026-05-06T18:48:03.321286Z`

**Corpus size**: 3,815 articles. **Articles with at least one linked entity**: 3,482 (91.3% of the corpus).

Sectors are derived from the ingestion payload basename (filename of `raw_payload_path`). Thresholds: low-density < 30 articles, cross-sector pairs ≥ 5 co-occurrences, multihop chains ≥ 3 shared articles.

## 1. Articles per sector

| sector            | articles | % of corpus |
| ----------------- | -------- | ----------- |
| semi_ai           | 1,289    | 33.8%       |
| oil_energy        | 293      | 7.7%        |
| banking_finance   | 444      | 11.6%       |
| pharma_healthcare | 35       | 0.9%        |
| automotive        | 67       | 1.8%        |
| defence           | 388      | 10.2%       |
| other             | 1,299    | 34.0%       |

### Sanity cross-check: articles per entity family

| node_family | linked articles |
| ----------- | --------------- |
| unknown     | 1,839           |
| technology  | 1,769           |
| company     | 1,605           |
| industry    | 1,429           |
| material    | 435             |
| geography   | 288             |
| person      | 57              |

## 2. Top entities per sector

### semi_ai: top 20 by mention count

| qid        | label                   | node_family | mentions |
| ---------- | ----------------------- | ----------- | -------- |
| Q57774188  | financial sector        | industry    | 329      |
| Q14799884  | Q14799884               | technology  | 317      |
| Q11660     | artificial intelligence | technology  | 304      |
| Q7854718   | Q7854718                | technology  | 244      |
| Q4234985   | space-based economy     | industry    | 226      |
| Q109001687 | Truth Social            | technology  | 177      |
| Q12303494  | biotechnology industry  | industry    | 174      |
| Q11661     | information technology  | technology  | 168      |
| Q2986369   | semiconductor industry  | industry    | 166      |
| Q213660    | LinkedIn                | technology  | 158      |
| Q806718    | economics of banking    | industry    | 157      |
| Q332268    | Ciao                    | technology  | 148      |
| Q115564437 | ChatGPT                 | technology  | 143      |
| Q6312959   | junglee.com             | technology  | 141      |
| Q7808625   | Slack Technologies      | technology  | 131      |
| Q3903488   | Q3903488                | technology  | 128      |
| Q4039596   | google.by               | technology  | 128      |
| Q184199    | automation              | industry    | 123      |
| Q280457    | A9.com                  | technology  | 122      |
| Q364       | Q364                    | technology  | 111      |

### oil_energy: top 20 by mention count

| qid       | label                        | node_family | mentions |
| --------- | ---------------------------- | ----------- | -------- |
| Q57774188 | financial sector             | industry    | 137      |
| Q22656    | petroleum                    | material    | 99       |
| Q1326885  | electrical industry          | industry    | 92       |
| Q99529212 | battery industry             | industry    | 90       |
| Q4234985  | space-based economy          | industry    | 84       |
| Q3406654  | steel industry               | industry    | 70       |
| Q14799884 | Q14799884                    | technology  | 61       |
| Q12303494 | biotechnology industry       | industry    | 48       |
| Q2986369  | semiconductor industry       | industry    | 46       |
| Q7854718  | Q7854718                     | technology  | 35       |
| Q806718   | economics of banking         | industry    | 27       |
| Q356212   | Fossil                       | company     | 25       |
| Q593733   | National Iranian Oil Company | company     | 24       |
| Q364      | Q364                         | technology  | 22       |
| Q9334     | Q9334                        | technology  | 19       |
| Q806640   | Bank Melli Iran              | company     | 18       |
| Q48817537 | Q48817537                    | technology  | 18       |
| Q79883    | Strait of Hormuz             | unknown     | 16       |
| Q3903488  | Q3903488                     | technology  | 15       |
| Q145      | United Kingdom               | unknown     | 14       |

### banking_finance: top 20 by mention count

| qid        | label                          | node_family | mentions |
| ---------- | ------------------------------ | ----------- | -------- |
| Q57774188  | financial sector               | industry    | 273      |
| Q806718    | economics of banking           | industry    | 191      |
| Q14799884  | Q14799884                      | technology  | 165      |
| Q7854718   | Q7854718                       | technology  | 124      |
| Q593733    | National Iranian Oil Company   | company     | 82       |
| Q4234985   | space-based economy            | industry    | 82       |
| Q22687     | bank                           | unknown     | 82       |
| Q364       | Q364                           | technology  | 72       |
| Q806640    | Bank Melli Iran                | company     | 59       |
| Q3903488   | Q3903488                       | technology  | 51       |
| Q109030760 | Trump Media & Technology Group | company     | 45       |
| Q22656     | petroleum                      | material    | 45       |
| Q9334      | Q9334                          | technology  | 44       |
| Q3406654   | steel industry                 | industry    | 40       |
| Q48817537  | Q48817537                      | technology  | 38       |
| Q12013     | Q12013                         | technology  | 37       |
| Q183231    | Bank of England                | company     | 36       |
| Q2986369   | semiconductor industry         | industry    | 21       |
| Q99529212  | battery industry               | industry    | 21       |
| Q223142    | Box Office Mojo                | technology  | 21       |

### pharma_healthcare: top 20 by mention count

| qid       | label                        | node_family | mentions |
| --------- | ---------------------------- | ----------- | -------- |
| Q12303494 | biotechnology industry       | industry    | 11       |
| Q57774188 | financial sector             | industry    | 8        |
| Q7854718  | Q7854718                     | technology  | 7        |
| Q14799884 | Q14799884                    | technology  | 7        |
| Q818846   | Novo Nordisk                 | company     | 4        |
| Q22656    | petroleum                    | material    | 4        |
| Q731938   | AstraZeneca                  | company     | 3        |
| Q3903488  | Q3903488                     | technology  | 3        |
| Q48817537 | Q48817537                    | technology  | 2        |
| Q6312959  | junglee.com                  | technology  | 2        |
| Q4937112  | Boeing Australia             | unknown     | 2        |
| Q7141722  | Pascal Soriot                | unknown     | 2        |
| Q364      | Q364                         | technology  | 2        |
| Q593733   | National Iranian Oil Company | company     | 2        |
| Q30268710 | AstraZeneca                  | unknown     | 2        |
| Q2986369  | semiconductor industry       | industry    | 2        |
| Q280457   | A9.com                       | technology  | 2        |
| Q9334     | Q9334                        | technology  | 2        |
| Q12013    | Q12013                       | technology  | 2        |
| Q806640   | Bank Melli Iran              | company     | 1        |

### automotive: top 20 by mention count

| qid       | label                              | node_family | mentions |
| --------- | ---------------------------------- | ----------- | -------- |
| Q57774188 | financial sector                   | industry    | 32       |
| Q99529212 | battery industry                   | industry    | 28       |
| Q1326885  | electrical industry                | industry    | 25       |
| Q3406654  | steel industry                     | industry    | 21       |
| Q2986369  | semiconductor industry             | industry    | 18       |
| Q7854718  | Q7854718                           | technology  | 11       |
| Q14799884 | Q14799884                          | technology  | 11       |
| Q4234985  | space-based economy                | industry    | 10       |
| Q148      | People's Republic of China         | geography   | 10       |
| Q866      | Q866                               | technology  | 9        |
| Q12013    | Q12013                             | technology  | 9        |
| Q12303494 | biotechnology industry             | industry    | 8        |
| Q3903488  | Q3903488                           | technology  | 7        |
| Q22656    | petroleum                          | material    | 7        |
| Q364      | Q364                               | technology  | 6        |
| Q48817537 | Q48817537                          | technology  | 5        |
| Q63637740 | Bank of England building in London | unknown     | 5        |
| Q2045936  | so.cl                              | technology  | 5        |
| Q806718   | economics of banking               | industry    | 4        |
| Q5583836  | Google Flights                     | technology  | 4        |

### defence: top 20 by mention count

| qid        | label                          | node_family | mentions |
| ---------- | ------------------------------ | ----------- | -------- |
| Q7737      | Russian                        | unknown     | 94       |
| Q109030760 | Trump Media & Technology Group | company     | 82       |
| Q332268    | Ciao                           | technology  | 65       |
| Q14799884  | Q14799884                      | technology  | 61       |
| Q593733    | National Iranian Oil Company   | company     | 55       |
| Q727011    | UniCredit Bank Russia          | unknown     | 53       |
| Q46        | Europe                         | unknown     | 46       |
| Q21015906  | Day 1                          | unknown     | 43       |
| Q806640    | Bank Melli Iran                | company     | 40       |
| Q7854718   | Q7854718                       | technology  | 34       |
| Q57774188  | financial sector               | industry    | 33       |
| Q79883     | Strait of Hormuz               | unknown     | 29       |
| Q339025    | MIM-104 Patriot                | material    | 29       |
| Q8798      | Ukrainian                      | unknown     | 26       |
| Q22656     | petroleum                      | material    | 24       |
| Q364       | Q364                           | technology  | 23       |
| Q4234985   | space-based economy            | industry    | 23       |
| Q125999766 | Putin                          | unknown     | 21       |
| Q2045936   | so.cl                          | technology  | 20       |
| Q866       | Q866                           | technology  | 15       |

### other: top 20 by mention count

| qid        | label                          | node_family | mentions |
| ---------- | ------------------------------ | ----------- | -------- |
| Q593733    | National Iranian Oil Company   | company     | 485      |
| Q806640    | Bank Melli Iran                | company     | 380      |
| Q22656     | petroleum                      | material    | 207      |
| Q109030760 | Trump Media & Technology Group | company     | 205      |
| Q14799884  | Q14799884                      | technology  | 205      |
| Q57774188  | financial sector               | industry    | 204      |
| Q30        | United States                  | geography   | 170      |
| Q79883     | Strait of Hormuz               | unknown     | 144      |
| Q7854718   | Q7854718                       | technology  | 129      |
| Q130556185 | White House                    | company     | 118      |
| Q4234985   | space-based economy            | industry    | 110      |
| Q21708200  | OpenAI                         | company     | 93       |
| Q7204      | Middle East                    | unknown     | 92       |
| Q56557504  | city of Iran                   | unknown     | 84       |
| Q29000259  | Apple Israel                   | unknown     | 82       |
| Q806718    | economics of banking           | industry    | 76       |
| Q7737      | Russian                        | unknown     | 74       |
| Q364       | Q364                           | technology  | 73       |
| Q1326885   | electrical industry            | industry    | 70       |
| Q866       | Q866                           | technology  | 68       |

## 3. Cross-sector co-occurring pairs

**Total pairs (≥5 shared articles)**: 607.

| entity A                       | sector A        | entity B                     | sector B        | shared articles |
| ------------------------------ | --------------- | ---------------------------- | --------------- | --------------- |
| financial sector               | semi_ai         | economics of banking         | banking_finance | 411             |
| electrical industry            | oil_energy      | financial sector             | semi_ai         | 211             |
| space-based economy            | semi_ai         | economics of banking         | banking_finance | 211             |
| financial sector               | semi_ai         | battery industry             | oil_energy      | 207             |
| Q14799884                      | semi_ai         | economics of banking         | banking_finance | 198             |
| Q7854718                       | semi_ai         | economics of banking         | banking_finance | 159             |
| semiconductor industry         | semi_ai         | battery industry             | oil_energy      | 156             |
| electrical industry            | oil_energy      | semiconductor industry       | semi_ai         | 153             |
| electrical industry            | oil_energy      | steel industry               | semi_ai         | 141             |
| steel industry                 | semi_ai         | battery industry             | oil_energy      | 138             |
| space-based economy            | semi_ai         | battery industry             | oil_energy      | 136             |
| petroleum                      | other           | financial sector             | semi_ai         | 131             |
| Q14799884                      | semi_ai         | Q866                         | other           | 122             |
| electrical industry            | oil_energy      | space-based economy          | semi_ai         | 120             |
| financial sector               | semi_ai         | National Iranian Oil Company | other           | 115             |
| Q14799884                      | semi_ai         | National Iranian Oil Company | other           | 108             |
| biotechnology industry         | semi_ai         | electrical industry          | oil_energy      | 104             |
| biotechnology industry         | semi_ai         | battery industry             | oil_energy      | 104             |
| UniCredit Bank Russia          | defence         | Russian                      | semi_ai         | 100             |
| Q364                           | semi_ai         | economics of banking         | banking_finance | 100             |
| Q7854718                       | semi_ai         | Q866                         | other           | 96              |
| semiconductor industry         | semi_ai         | economics of banking         | banking_finance | 90              |
| Trump Media & Technology Group | other           | Q7854718                     | semi_ai         | 89              |
| bank                           | banking_finance | financial sector             | semi_ai         | 88              |
| Trump Media & Technology Group | other           | Q14799884                    | semi_ai         | 84              |
| National Iranian Oil Company   | other           | Q7854718                     | semi_ai         | 76              |
| Day 1                          | defence         | Russian                      | semi_ai         | 76              |
| financial sector               | semi_ai         | Bank Melli Iran              | other           | 75              |
| petroleum                      | other           | space-based economy          | semi_ai         | 74              |
| Q14799884                      | semi_ai         | Bank Melli Iran              | other           | 74              |
| steel industry                 | semi_ai         | economics of banking         | banking_finance | 74              |
| Q866                           | other           | Q9334                        | semi_ai         | 69              |
| Q3903488                       | semi_ai         | economics of banking         | banking_finance | 69              |
| Q364                           | semi_ai         | Q866                         | other           | 68              |
| Q3903488                       | semi_ai         | Q866                         | other           | 67              |
| biotechnology industry         | semi_ai         | economics of banking         | banking_finance | 65              |
| Q14799884                      | semi_ai         | battery industry             | oil_energy      | 64              |
| space-based economy            | semi_ai         | National Iranian Oil Company | other           | 64              |
| economics of banking           | banking_finance | Q9334                        | semi_ai         | 63              |
| petroleum                      | other           | battery industry             | oil_energy      | 63              |
| electrical industry            | oil_energy      | Q14799884                    | semi_ai         | 62              |
| financial sector               | semi_ai         | Q866                         | other           | 62              |
| electrical industry            | oil_energy      | economics of banking         | banking_finance | 61              |
| Q48817537                      | semi_ai         | Q866                         | other           | 61              |
| National Iranian Oil Company   | other           | economics of banking         | banking_finance | 59              |
| Q14799884                      | semi_ai         | petroleum                    | other           | 54              |
| Q7854718                       | semi_ai         | Bank Melli Iran              | other           | 54              |
| economics of banking           | banking_finance | battery industry             | oil_energy      | 52              |
| Q48817537                      | semi_ai         | economics of banking         | banking_finance | 52              |
| Trump Media & Technology Group | other           | financial sector             | semi_ai         | 52              |

_Showing top 50 of 607 pairs (full list in the JSON output)._

## 4. Multihop chains (A to B to C, graph-anchored)

**Total chains (>= 3 shared articles, A to B and B to C linked in `edges.csv`)**: 188.

| A                            | B      | C                            | sector A | sector B | sector C | shared articles |
| ---------------------------- | ------ | ---------------------------- | -------- | -------- | -------- | --------------- |
| google.by                    | Google | Google Sky                   | semi_ai  | semi_ai  | semi_ai  | 26              |
| Google Traffic               | Google | Google Chrome Experiments    | semi_ai  | semi_ai  | semi_ai  | 23              |
| National Iranian Oil Company | Tehran | Bank Melli Iran              | other    | other    | other    | 22              |
| petroleum                    | PDVSA  | Government of Venezuela      | other    | other    | other    | 22              |
| Google Chrome Experiments    | Google | google.by                    | semi_ai  | semi_ai  | semi_ai  | 22              |
| Google Chrome Experiments    | Google | Google Sky                   | semi_ai  | semi_ai  | semi_ai  | 22              |
| Google Moon                  | Google | Google Sky                   | semi_ai  | semi_ai  | semi_ai  | 22              |
| Google Developers            | Google | Google Sky                   | semi_ai  | semi_ai  | semi_ai  | 22              |
| Google Traffic               | Google | google.by                    | semi_ai  | semi_ai  | semi_ai  | 21              |
| Google Traffic               | Google | Google Sky                   | semi_ai  | semi_ai  | semi_ai  | 21              |
| Google Chrome Experiments    | Google | Google Help Forums           | semi_ai  | semi_ai  | semi_ai  | 21              |
| Google Chrome Experiments    | Google | Google Developers            | semi_ai  | semi_ai  | semi_ai  | 20              |
| Google Moon                  | Google | google.by                    | semi_ai  | semi_ai  | semi_ai  | 20              |
| google.by                    | Google | Google Developers            | semi_ai  | semi_ai  | semi_ai  | 20              |
| Google Traffic               | Google | Google Help Forums           | semi_ai  | semi_ai  | semi_ai  | 19              |
| Google Traffic               | Google | Google Developers            | semi_ai  | semi_ai  | semi_ai  | 19              |
| Google Help Forums           | Google | Google Sky                   | semi_ai  | semi_ai  | semi_ai  | 19              |
| ChatGPT                      | OpenAI | artificial intelligence      | semi_ai  | other    | semi_ai  | 18              |
| Google Chrome Experiments    | Google | Google Moon                  | semi_ai  | semi_ai  | semi_ai  | 18              |
| Google Chrome Experiments    | Google | Google Workspace Marketplace | semi_ai  | semi_ai  | semi_ai  | 18              |
| google.by                    | Google | Google Help Forums           | semi_ai  | semi_ai  | semi_ai  | 18              |
| Google Traffic               | Google | Google Moon                  | semi_ai  | semi_ai  | semi_ai  | 17              |
| Google Traffic               | Google | Google Workspace Marketplace | semi_ai  | semi_ai  | semi_ai  | 17              |
| .google                      | Google | google.by                    | semi_ai  | semi_ai  | semi_ai  | 17              |
| .google                      | Google | Google Sky                   | semi_ai  | semi_ai  | semi_ai  | 17              |
| Google Moon                  | Google | Google Developers            | semi_ai  | semi_ai  | semi_ai  | 17              |
| Google Workspace Marketplace | Google | Google Developers            | semi_ai  | semi_ai  | semi_ai  | 17              |
| Google Workspace Marketplace | Google | Google Sky                   | semi_ai  | semi_ai  | semi_ai  | 17              |
| Google Chrome Experiments    | Google | .google                      | semi_ai  | semi_ai  | semi_ai  | 16              |
| google.by                    | Google | Google Workspace Marketplace | semi_ai  | semi_ai  | semi_ai  | 16              |

_Showing top 30 of 188 chains (full list in the JSON output)._

## 5. Temporal density (articles per month × sector)

| month   | automotive | banking_finance | defence | oil_energy | other | pharma_healthcare | semi_ai | total |
| ------- | ---------- | --------------- | ------- | ---------- | ----- | ----------------- | ------- | ----- |
| 2025-11 | 9          | 50              | 46      | 66         | 84    | 9                 | 232     | 496   |
| 2025-12 | 12         | 53              | 49      | 36         | 95    | 5                 | 215     | 465   |
| 2026-01 | 10         | 69              | 95      | 44         | 154   | 7                 | 249     | 628   |
| 2026-02 | 7          | 47              | 51      | 34         | 107   | 5                 | 218     | 469   |
| 2026-03 | 9          | 106             | 75      | 55         | 470   | 3                 | 202     | 920   |
| 2026-04 | 20         | 119             | 72      | 58         | 389   | 6                 | 173     | 837   |

## 6. Insufficient density and unmapped payloads

_All sectors meet the minimum density threshold._

**Payload basenames bucketed as `other`**. Extend `PAYLOAD_TO_SECTOR` in the script if any of these should map to a real sector:
- `ars_technica`
- `automotive_dive`
- `axios_business`
- `breaking_defense`
- `endpoints_news`
- `guardian_china_export_controls`
- `guardian_hbm_memory_supply`
- `guardian_macro_rates_market_risk`
- `guardian_oil_geopolitics`
- `guardian_portfolio_bigtech`
- `guardian_renewables_grid`
- `politico_us_picks`
- `stat_news`

## 7. Anchor article samples (for spot-checking)

- **semi_ai**: `sha256:000e4e3a7e548a32d93a9a8d1d445acbc712d174d3501b359ff100e732c19068`, `sha256:00311087b1a704e3d79edcb6359e1ca77efb7babe024dd5efa346bc98e3f424d`, `sha256:005857768e6cf8424491f5056d419f3dc0fd86fb363459b66a80f26ae60d0f56`, `sha256:005ff707800f02bb8035dee0daf3f493f7edff858b1289b395b025b5aff71e1d`, `sha256:00757ce922cd1497d19210ab5f4ae6c3d30839411754720b485e4497601f57c4`, `sha256:00bd27cb5600f40cc521ee0daf945bbd25105541688f7d0e7c0be6ebe09d4531`, `sha256:00c35c93c3007a1324c8e60b9338577339e67abb8020bab7c17b70ac00fc50a0`, `sha256:00cac78a757179c689d05964cb72ff1a1dd0c1218c860e33d427de0710e6a4f5`
- **oil_energy**: `sha256:00b9352e1055934d2c732afde915c4f04312a37718bfdba6ac151e32f9a72728`, `sha256:01c1e8d81241c27bd35dad2e2239ee4d12a580ddab228467aac309534c29e035`, `sha256:0294a4e40494490032b54ac80ab84b17c2089741554b41091d651fa1be904ab5`, `sha256:02ed9e767ab407d33b8f5485f3cbd09bd7bc857f2b4928c3e9e8c1538eeeaa18`, `sha256:03b5a22f58626c31653b6ad5a8703b79db03a561b04cf9595feb22901a445fde`, `sha256:07321db8e2101c25fbaa96c89d059bc4b02bec5809f148f9d9ea07f077657f8d`, `sha256:0899c873408399ab2f1ee485716538ca99f91c20fc9d6bf22642604270fe39a7`, `sha256:08bd0ce765eeeedaae66592d730ee095fbec24ef4f09e2022a0e2b524b1c22a3`
- **banking_finance**: `sha256:032dc29666c008f207f0146b3f5460d1976910ecb8822c80a648671e753a0770`, `sha256:0348968e71ffead99c74720418165b3c868571df314d1258f64cf98630a28e08`, `sha256:037f7c2332891d332e469c92c032e1734930a28f06df033929f4b40c3db9b2b0`, `sha256:03ab6ba8ae6e2039f2ca40d5381b34a37bcfebe2da8f6a8714c730eb021379e3`, `sha256:03f3a954ee8ae6a54c631a428cb4485b7f769af181f5283d3c9dfb2ac4e5c2de`, `sha256:04a8707e9eacc18a2606dd034bfc8a00b726e0492012a07488152ad283c52f69`, `sha256:05934e080c4cb3acd11fc04468aa46ee69cd0bcc0b6ec2e1db159a37ee11877e`, `sha256:066e150e9d94b17fc2cc3614b467d6ada667a68e49b379bf254a9159ee1350c5`
- **pharma_healthcare**: `sha256:09066e1965b466753eedadfe88fb4afe7bfe38dcf82cafefc61aeb6f0824f62a`, `sha256:15c71126425f3f93df0a8ba112084899e13ee1888327cc144f50c503f398e468`, `sha256:1c0849189590e9e800943c338b9eb8698c01e108c0743fcc36df2688a9c0c142`, `sha256:1eb70f98ae9e6ecf9e9d92680b659da5fd2e920c055c81109ff3120271eeb1b3`, `sha256:21881b8569635b3833c771707669a107e67fcc33ac23d7a522fa001157ea88ba`, `sha256:2b00c8438c3804249d21d400c897d66dc6588b9520c8ca65cba640a8b05d835f`, `sha256:33686071acf409975f990c31e06e2996a741ef8eff40d420e56ce5b391c7e377`, `sha256:34cd7004306abd1a6234559bb6dec520813469f6ad3b699108199e444837070a`
- **automotive**: `sha256:01f32e6071bb60bd2ad0272b390c8ad770d91713548597ae856c1dadfed64178`, `sha256:03251a9f0a425d490b5a102f0eb8a6af32a1c42091c2a51716e06d7650189fc6`, `sha256:0c318decb00d39825d6966cf660a5fa4d3043e3b9979b5855d26b6f5d526baf6`, `sha256:0e84273307a7e035db518ba4b0caacb6ee20b58d494235b828c5bc625818df0b`, `sha256:116e9269b1a854a673caa2c91367f6c991ba25f9a0d6f4fa410c79c727f5d42e`, `sha256:182d75579005799e7171f22e8b46a4bf1915c167ecf86ff6a75730d808b89954`, `sha256:1f7c1e43c14f58cd7c7940b532a1080dca300b8cc75f56f0ddca264d7660cda4`, `sha256:23260d1acbba3b15bf13ba0185a23947c2937ececb57c446c7f3dfad705cbf16`
- **defence**: `sha256:00ca2175078801f2a16bb74e83a03a521abc278b4bf34a1ebf87bea5bd83a980`, `sha256:01787992697a88cc473f1ded624be2ce95b753fd78aab3c89c015201f63719f4`, `sha256:01aa9e8595e34d3987a13315cfd83048215ab1bde77fc9458c296d0596eee045`, `sha256:01f738de386e0773108e39a2b87adf453b55b7ad847e7668610ad1dd0e8821e5`, `sha256:032d5b72667bd0fe39f610e45f7db831e4b58443025b77e931374605309d974e`, `sha256:03beac370bd7e354b0854ccb1e8dceeb9b140035b05b74d5ac16fff57a4b2714`, `sha256:044d3d823d3c19fd8916ae63cc7a22dd39f3d7c59c7ef3458f0c314732beb59b`, `sha256:0466465b29c959e56910ea1a4f77b558ed39c62a8be48b4b2d50ae923980402b`
- **other**: `sha256:0016046f6aa300dc553456acdb0a6790f182f0670eaa2169bfc731be238146d9`, `sha256:00c748ce547ba4c2ec0d02ca13b1b3271ba69e2a33dcae178290a9c03f2993d3`, `sha256:00dc3edc9a79add9974c8b9df446a7e2058afc8acca4b8d648187ce38b9582f3`, `sha256:01cbde8ed0de2c77de1c51749b778882d08a992625d84221801a7f2be695ad44`, `sha256:01e44fa1288f6564fd0eb38def2dfd1f463b2e65fc3192697ac2df52025a25b6`, `sha256:02344b4a927d2e2a8317dddf387084aaf02f1c5b9b425315646293a03fd586ec`, `sha256:024e5ba18cf463547b06338a4a499cdfdbd64fabc1afe7014b92e203ed1e0290`, `sha256:02781150a0a26bc9328ff1619b2b2decbb69dc4213e00292af041e439a6711ab`
