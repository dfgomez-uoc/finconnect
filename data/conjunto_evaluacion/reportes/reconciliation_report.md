# Reconciliation report

Date: 2026-04-30T17:28:03Z


- Corpus rows: 3815
- Judgments total: 2737
- Healthy (article_id in corpus): 315
- Orphan judgments: 2422
- Orphan unique article_ids: 924

## Original hypothesis vs measured reality

The original plan assumed orphans were the **same** articles with a fresh `article_id` because text normalization changed (re-normalization). The measured outcome (0 url-matches across orphans whose url could be looked up, plus only 0 title+source and 0 title-only matches out of 290 unique orphan article_ids) does not support that hypothesis. The dominant reality is that the multisector ingest was a **partial substitution** of the corpus: most orphan articles no longer exist in `noticias_normalizadas.csv`. Re-judging would not recover them, since there is nothing to judge. The right move is to drop them from the gold pool.

## Reassignment outcome (by unique orphan article_id)

| outcome | count | % of orphan ids |
|---|---:|---:|
| exact_url | 9 | 1.0% |
| title_source_unique | 0 | 0.0% |
| title_unique | 0 | 0.0% |
| title_source_conflict | 0 | 0.0% |
| title_conflict | 0 | 0.0% |
| no_metadata | 62 | 6.7% |
| truly_lost | 853 | 92.3% |

## Reassignment outcome (by orphan judgment row)

| outcome | count | % of orphan judgments |
|---|---:|---:|
| exact_url | 17 | 0.7% |
| title_source_unique | 0 | 0.0% |
| title_unique | 0 | 0.0% |
| title_source_conflict | 0 | 0.0% |
| title_conflict | 0 | 0.0% |
| no_metadata | 98 | 4.0% |
| truly_lost | 2307 | 95.3% |

## By relevance grade

| grade | healthy | reassigned | dropped |
|---:|---:|---:|---:|
| 0 | 119 | 5 | 893 |
| 1 | 87 | 6 | 681 |
| 2 | 68 | 4 | 455 |
| 3 | 41 | 2 | 376 |

## Coverage projection

- Pre-reconcile `approved_judgment_coverage`: **0.115**
- Post-reconcile (after dropping 2405 truly-lost judgments and reassigning 17): **1.000**
- Coverage hits 1.000 by **sanitisation**, not by mass recovery. The reconciliation reassigns very few judgments; the bulk of the lift comes from removing references to articles that no longer exist in the corpus.

## Per-query delta (rows where pre != post)

| consulta_id | judg_pre | judg_post | rel>=2 pre | rel>=2 post |
|---|---:|---:|---:|---:|
| indirect_advanced_packaging_capacity | 40 | 3 | 14 | 0 |
| indirect_ai_capex_hyperscaler_spending | 53 | 4 | 33 | 3 |
| indirect_ai_correction_bubble_risk | 56 | 4 | 13 | 1 |
| indirect_ai_memory_price_surge | 51 | 4 | 29 | 2 |
| indirect_auto_tariffs_supply_chain | 37 | 6 | 3 | 2 |
| indirect_china_chip_export_bank_risk | 39 | 1 | 9 | 0 |
| indirect_china_smuggling_ai_gpu | 55 | 3 | 25 | 1 |
| indirect_china_us_ai_chip_race | 51 | 3 | 32 | 1 |
| indirect_chip_smuggling_enforcement | 54 | 1 | 16 | 0 |
| indirect_consumer_device_memory_cost_shock | 60 | 11 | 19 | 1 |
| indirect_defence_spending_geopolitics_pivot | 37 | 8 | 8 | 1 |
| indirect_equipment_maker_china_exposure | 55 | 7 | 16 | 0 |
| indirect_euv_export_pressure | 57 | 7 | 8 | 1 |
| indirect_ev_battery_china_supply | 35 | 4 | 6 | 0 |
| indirect_export_controls_ai_chips | 63 | 8 | 28 | 2 |
| indirect_foundry_capacity_ai_demand | 46 | 3 | 30 | 1 |
| indirect_google_tpu_custom_silicon | 44 | 3 | 12 | 2 |
| indirect_gpu_supply_chain_delay | 49 | 3 | 21 | 2 |
| indirect_hyperscaler_custom_silicon | 53 | 4 | 18 | 2 |
| indirect_inference_compute_race | 50 | 3 | 6 | 0 |
| indirect_iran_war_chip_cost_shock | 49 | 9 | 12 | 1 |
| indirect_korea_memory_ai_dominance | 53 | 7 | 33 | 3 |
| indirect_megacap_capex_banking_exposure | 47 | 4 | 20 | 2 |
| indirect_memory_supply_ai_dependency | 57 | 4 | 40 | 2 |
| indirect_oil_majors_energy_transition_ev | 44 | 6 | 1 | 0 |
| indirect_oil_results_bank_credit_outlook | 45 | 2 | 6 | 0 |
| indirect_opec_oil_majors_supply | 38 | 3 | 17 | 2 |
| indirect_openai_cloud_infra_shift | 53 | 3 | 6 | 2 |
| indirect_pharma_ai_drug_discovery | 47 | 5 | 1 | 0 |
| indirect_pharma_drug_pricing_regulation | 36 | 3 | 9 | 2 |
| indirect_rate_policy_megacap_credit | 48 | 8 | 1 | 0 |
| indirect_taiwan_ai_chip_chokepoint | 45 | 1 | 34 | 0 |
| indirect_taiwan_chip_defence_dependency | 29 | 0 | 6 | 0 |
| indirect_terafab_us_fab_buildout | 41 | 1 | 14 | 0 |
| indirect_tesla_robotaxi_autonomy_silicon | 45 | 7 | 4 | 0 |
| indirect_trump_tariffs_chip_supply | 51 | 3 | 16 | 2 |
| indirect_tsmc_geopolitical_resilience | 47 | 4 | 11 | 0 |
| multihop_china_ev_subsidies_global_competition | 32 | 6 | 14 | 1 |
| multihop_iran_sanctions_oil_corridor | 28 | 8 | 21 | 8 |
| multihop_lockheed_iran_patriot_demand | 36 | 8 | 8 | 2 |
| nonsemi_anthropic_amazon_compute | 48 | 20 | 11 | 9 |
| nonsemi_anthropic_funding_bm25_control | 47 | 24 | 17 | 11 |
| nonsemi_apple_tariff_china_supply | 64 | 11 | 9 | 5 |
| nonsemi_fed_rate_bank_earnings | 55 | 11 | 16 | 6 |
| nonsemi_hyperscaler_capex_gpu | 53 | 9 | 27 | 5 |
| nonsemi_iran_oil_majors_supply | 55 | 14 | 26 | 11 |
| nonsemi_microsoft_q_earnings_bm25_control | 40 | 7 | 9 | 3 |
| nonsemi_openai_microsoft_partnership | 43 | 16 | 10 | 8 |
| simple_amazon_trainium_ai_chips | 53 | 2 | 6 | 0 |
| simple_amd_nvidia_rivalry | 40 | 3 | 29 | 2 |
| simple_asml_congress_china_restrictions | 38 | 7 | 10 | 1 |
| simple_asml_revenue_outlook | 37 | 3 | 16 | 0 |
| simple_basel_capital_requirements | 37 | 2 | 10 | 0 |
| simple_broadcom_custom_ai_chips | 49 | 2 | 14 | 0 |
| simple_glp1_obesity_drug_pipeline | 25 | 4 | 18 | 4 |
| simple_intel_foundry_turnaround | 40 | 3 | 15 | 0 |
| simple_micron_memory_supercycle | 36 | 3 | 28 | 1 |
| simple_nvidia_blackwell_supply | 46 | 4 | 22 | 0 |
| simple_samsung_ai_memory_earnings | 38 | 4 | 19 | 0 |
| simple_tsmc_q1_ai_record | 37 | 1 | 14 | 0 |

## Methodological note for §3.8

The reconciliation is housekeeping, not re-evaluation: it does not alter retrievers, the graph, or the relevance threshold. It only removes dead pointers from the gold pool. Any future pool extension driven by new retrievers (post Sesion 05) is a different problem (pool expansion + targeted judging), not orphan recovery.

