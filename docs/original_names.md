# Original names

The project was carried out in a repository with Vietnamese file, folder and column names. This repository uses English
names. The tables below map the original names, which are used in `docs/deviation_list.md` and in the configuration
files of the original runs, to the names used here.

## Code

| Original | This repository |
|---|---|
| `hr_data.py` | `src/hr_data.py` |
| `pairs.py` | `src/pairs.py` |
| `splits.py` | `src/splits_gate0.py` |
| `splits_k2.py` | `src/splits_k2.py` |
| `kb1_pair.py` | `src/zero_shot_pair.py` |
| `kb1_v2.py` | `src/zero_shot_ab.py` |
| `kb1_pair_summary.py, kb1_v2_summary.py (tests only)` | `src/zero_shot_summary.py` |
| `g0_23.py` | `src/gate0_ab.py` |
| `g0_pair.py` | `src/gate0_pair.py` |
| `g0_decision.py` | `src/gate0_decision.py` |
| `g0_bo_sung.py` | `src/gate0_supplement.py` |
| `g0_tie_neutral_eval.py` | `src/gate0_tie_neutral.py` |
| `mde_cong0.py` | `src/gate0_mde.py` |
| `sd_hieu_bat_cap.py` | `src/gate0_score_correlation.py` |
| `paper/taimma2027/scripts/g0_presel.py` | `src/gate0_vs_presel.py` |
| `paper/taimma2027/scripts/hinh1_duong_hoc.py (values only, no plotting)` | `src/learning_curves.py` |
| `k2_khai_niem.py` | `src/k2_concepts.py` |
| `k2_run.py` | `src/k2_run.py` |
| `k2_coral.py` | `src/k2_coral.py` |
| `k2_eval.py` | `src/k2_eval.py` |
| `k2_muc_san.py` | `src/k2_floor_check.py` |
| `k2_tach_hiep_phuong_sai.py` | `src/k2_coral_covariance.py` |
| `paper/taimma2027/scripts/k2_presel_holm_k50.py` | `src/k2_presel_holm_k50.py` |
| `paper/taimma2027/scripts/k2_tieu_chi_ban_chot.py` | `src/k2_registered_rule.py` |
| `tradaboost.py` | `src/tradaboost.py` |
| `trada_run.py` | `src/tradaboost_run.py` |
| `trada_eval.py` | `src/tradaboost_eval.py` |
| `c1_do_nhay.py` | `src/c1_sensitivity.py` |
| `c1_do_nhay_eval.py` | `src/c1_sensitivity_eval.py` |
| `tools/moi_truong.py` | `src/env_info.py` |
| `eda/eda_bon_mien.ipynb (tables 1 and 3 only)` | `src/data_summary.py` |
| `tools/so_sanh_tep_hr14999.py` | `src/compare_hr14999.py` |

## Pre-registration and documentation

| Original | This repository |
|---|---|
| `prereg/prereg_k2.yaml` | `prereg/prereg_k2.yaml` |
| `prereg/prereg_g0_bo_sung.yaml` | `prereg/prereg_gate0_supplement.yaml` |
| `prereg/prereg_c1_do_nhay.yaml` | `prereg/prereg_c1_sensitivity.yaml` |
| `prereg/prereg_trada.yaml` | `prereg/prereg_tradaboost.yaml` |
| `prereg/k2_khai_niem.json` | `prereg/k2_concepts.json` |
| `prereg/splits_A_R30_M5.json` | `prereg/splits_A_R30_M5.json (unchanged)` |
| `docs/tbhtl_v0_spec.md` | `docs/tbhtl_v0_spec.md` |
| `deviations.md` | `docs/deviation_list.md` |

## Result folders

| Original | This repository |
|---|---|
| `results/g0_23` | `results/gate0/AB` |
| `results/g0_AC` | `results/gate0/AC` |
| `results/g0_AD` | `results/gate0/AD` |
| `results/g0_AC_consistent` | `results/gate0_AC_without_tenure` |
| `results/g0_bo_sung` | `results/gate0_supplement` |
| `results/g0_tie_neutral` | `results/gate0_tie_neutral` |
| `results/tong_hop_cap` | `results/gate0_summary` |
| `results/k2` | `results/k2_first_run` |
| `results/k2_v2` | `results/k2` |
| `results/k2_coral` | `results/k2_coral` |
| `results/trada` | `results/tradaboost` |
| `results/c1_do_nhay` | `results/c1_sensitivity` |
| `results/kb1_v2, results/kb1_AB` | `results/zero_shot_AB` |
| `results/kb1_AC` | `results/zero_shot_AC` |
| `results/kb1_AD` | `results/zero_shot_AD` |
| `eda` | `results/data_summary` |
| `results/du_lieu` | `results/data_summary` |

## Recurring parts of file names and values

| Original | This repository |
|---|---|
| `g0_23 (pair AB), g0_<pair>` | `gate0_<pair>` |
| `kb1, kb1v2` | `zero_shot` |
| `kiem_dinh` | `tests` |
| `ket_luan` | `conclusion` |
| `bang_duong_cong / duong_cong` | `learning_curve(_table)` |
| `cung_ho` | `same_family` |
| `doi_chung_xao_tron` | `shuffled_source_control` |
| `xao_tron_dich` | `shuffled_target` |
| `kiem_tra_zs` | `zs_check` |
| `muc_san` | `floor_check` |
| `hoa (ties), n_hoa` | `ties, n_ties` |
| `presel_chon` | `presel_choice` |
| `moi (mode of g0_bo_sung.py)` | `new` |
| `chi_so_tu_du_doan_tho` | `metrics_from_raw_predictions` |
| `tom_tat` | `summary` |
| `phep_chinh / phep_phu` | `main_tests / secondary_tests` |
| `tach_hiep_phuong_sai` | `coral_covariance_split` |
| `tieu_chi_ban_chot` | `registered_rule` |
| `commit_chot (pre-registration key)` | `frozen_commit` |
| `Cong 0 (Gate 0)` | `Gate 0` |

Column names and category values of the result files were translated in the same way; every numeric cell was copied
unchanged as text. The configuration files (`config_*.json`) record the original runs: their hashes (`cfg` tags, code
and pre-registration SHA-256) refer to the original Vietnamese files and therefore differ from hashes computed on the
translated files of this repository. Rerunning a script here produces a different `cfg` tag for the same configuration.

## File-by-file map of the results

| Original | This repository |
|---|---|
| `results/g0_23/config_g0_23_44c64e04.json` | `results/gate0/AB/config_gate0_AB_44c64e04.json` |
| `results/g0_23/config_g0_23_6f2142bf.json` | `results/gate0/AB/config_gate0_AB_6f2142bf.json` |
| `results/g0_23/config_g0_23_8cbc7623.json` | `results/gate0/AB/config_gate0_AB_8cbc7623.json` |
| `results/g0_23/g0_bang_duong_cong.csv` | `results/gate0/AB/gate0_learning_curve_table.csv` |
| `results/g0_23/g0_cung_ho.csv` | `results/gate0/AB/gate0_same_family.csv` |
| `results/g0_23/g0_doi_chung_xao_tron.csv` | `results/gate0/AB/gate0_shuffled_source_control.csv` |
| `results/g0_23/g0_ket_luan.txt` | `results/gate0/AB/gate0_conclusion.txt` |
| `results/g0_23/g0_kiem_dinh_GO.csv` | `results/gate0/AB/gate0_tests.csv` |
| `results/g0_23/results_g0_23_44c64e04_TabPFN.csv` | `results/gate0/AB/results_gate0_AB_44c64e04_TabPFN.csv` |
| `results/g0_23/results_g0_23_44c64e04_extra.csv` | `results/gate0/AB/results_gate0_AB_44c64e04_extra.csv` |
| `results/g0_23/results_g0_23_6f2142bf_cpu.csv` | `results/gate0/AB/results_gate0_AB_6f2142bf_cpu.csv` |
| `results/g0_23/results_g0_AB_8cbc7623_rankrf.csv` | `results/gate0/AB/results_gate0_AB_8cbc7623_rankrf.csv` |
| `results/g0_23/splits_A_R30.json` | `results/gate0/AB/splits_A_R30.json` |
| `results/g0_23/splits_B_R30.json` | `results/gate0/AB/splits_B_R30.json` |
| `results/g0_AC/config_g0_23_49df37eb.json` | `results/gate0/AC/config_gate0_AC_49df37eb.json` |
| `results/g0_AC/g0_bang_duong_cong.csv` | `results/gate0/AC/gate0_learning_curve_table.csv` |
| `results/g0_AC/g0_cung_ho.csv` | `results/gate0/AC/gate0_same_family.csv` |
| `results/g0_AC/g0_doi_chung_xao_tron.csv` | `results/gate0/AC/gate0_shuffled_source_control.csv` |
| `results/g0_AC/g0_ket_luan.txt` | `results/gate0/AC/gate0_conclusion.txt` |
| `results/g0_AC/g0_kiem_dinh_GO.csv` | `results/gate0/AC/gate0_tests.csv` |
| `results/g0_AC/results_g0_AC_49df37eb_TabPFN.csv` | `results/gate0/AC/results_gate0_AC_49df37eb_TabPFN.csv` |
| `results/g0_AC/results_g0_AC_49df37eb_cpu.csv` | `results/gate0/AC/results_gate0_AC_49df37eb_cpu.csv` |
| `results/g0_AC/results_g0_AC_49df37eb_rankrf.csv` | `results/gate0/AC/results_gate0_AC_49df37eb_rankrf.csv` |
| `results/g0_AC/splits_A_R30.json` | `results/gate0/AC/splits_A_R30.json` |
| `results/g0_AC/splits_C_R30.json` | `results/gate0/AC/splits_C_R30.json` |
| `results/g0_AD/config_g0_23_083937b0.json` | `results/gate0/AD/config_gate0_AD_083937b0.json` |
| `results/g0_AD/g0_bang_duong_cong.csv` | `results/gate0/AD/gate0_learning_curve_table.csv` |
| `results/g0_AD/g0_cung_ho.csv` | `results/gate0/AD/gate0_same_family.csv` |
| `results/g0_AD/g0_doi_chung_xao_tron.csv` | `results/gate0/AD/gate0_shuffled_source_control.csv` |
| `results/g0_AD/g0_ket_luan.txt` | `results/gate0/AD/gate0_conclusion.txt` |
| `results/g0_AD/g0_kiem_dinh_GO.csv` | `results/gate0/AD/gate0_tests.csv` |
| `results/g0_AD/results_g0_AD_083937b0_TabPFN.csv` | `results/gate0/AD/results_gate0_AD_083937b0_TabPFN.csv` |
| `results/g0_AD/results_g0_AD_083937b0_cpu.csv` | `results/gate0/AD/results_gate0_AD_083937b0_cpu.csv` |
| `results/g0_AD/results_g0_AD_083937b0_rankrf.csv` | `results/gate0/AD/results_gate0_AD_083937b0_rankrf.csv` |
| `results/g0_AD/splits_A_R30.json` | `results/gate0/AD/splits_A_R30.json` |
| `results/g0_AD/splits_D_R30.json` | `results/gate0/AD/splits_D_R30.json` |
| `results/g0_AC_consistent/config_g0_23_2d7c34f0.json` | `results/gate0_AC_without_tenure/config_gate0_AC_2d7c34f0.json` |
| `results/g0_AC_consistent/g0_bang_duong_cong.csv` | `results/gate0_AC_without_tenure/gate0_learning_curve_table.csv` |
| `results/g0_AC_consistent/g0_cung_ho.csv` | `results/gate0_AC_without_tenure/gate0_same_family.csv` |
| `results/g0_AC_consistent/g0_doi_chung_xao_tron.csv` | `results/gate0_AC_without_tenure/gate0_shuffled_source_control.csv` |
| `results/g0_AC_consistent/g0_ket_luan.txt` | `results/gate0_AC_without_tenure/gate0_conclusion.txt` |
| `results/g0_AC_consistent/g0_kiem_dinh_GO.csv` | `results/gate0_AC_without_tenure/gate0_tests.csv` |
| `results/g0_AC_consistent/results_g0_AC_2d7c34f0_cpu.csv` | `results/gate0_AC_without_tenure/results_gate0_AC_2d7c34f0_cpu.csv` |
| `results/g0_AC_consistent/results_g0_AC_2d7c34f0_rankrf.csv` | `results/gate0_AC_without_tenure/results_gate0_AC_2d7c34f0_rankrf.csv` |
| `results/g0_AC_consistent/results_g0_AC_49df37eb_TabPFN.csv` | `results/gate0_AC_without_tenure/results_gate0_AC_49df37eb_TabPFN.csv` |
| `results/g0_tie_neutral/AB/config_g0_23_8cbc7623.json` | `results/gate0_tie_neutral/AB/config_gate0_AB_8cbc7623.json` |
| `results/g0_tie_neutral/AB/results_g0_AB_8cbc7623_RANKAVG_RANKAVG_RF_tie_neutral.csv` | `results/gate0_tie_neutral/AB/results_gate0_AB_8cbc7623_RANKAVG_RANKAVG_RF_tie_neutral.csv` |
| `results/g0_tie_neutral/AB/splits_A_R30.json` | `results/gate0_tie_neutral/AB/splits_A_R30.json` |
| `results/g0_tie_neutral/AB/splits_B_R30.json` | `results/gate0_tie_neutral/AB/splits_B_R30.json` |
| `results/g0_tie_neutral/AC/config_g0_23_49df37eb.json` | `results/gate0_tie_neutral/AC/config_gate0_AC_49df37eb.json` |
| `results/g0_tie_neutral/AC/results_g0_AC_49df37eb_RANKAVG_RANKAVG_RF_tie_neutral.csv` | `results/gate0_tie_neutral/AC/results_gate0_AC_49df37eb_RANKAVG_RANKAVG_RF_tie_neutral.csv` |
| `results/g0_tie_neutral/AC/splits_A_R30.json` | `results/gate0_tie_neutral/AC/splits_A_R30.json` |
| `results/g0_tie_neutral/AC/splits_C_R30.json` | `results/gate0_tie_neutral/AC/splits_C_R30.json` |
| `results/g0_tie_neutral/AD/config_g0_23_083937b0.json` | `results/gate0_tie_neutral/AD/config_gate0_AD_083937b0.json` |
| `results/g0_tie_neutral/AD/results_g0_AD_083937b0_RANKAVG_RANKAVG_RF_tie_neutral.csv` | `results/gate0_tie_neutral/AD/results_gate0_AD_083937b0_RANKAVG_RANKAVG_RF_tie_neutral.csv` |
| `results/g0_tie_neutral/AD/splits_A_R30.json` | `results/gate0_tie_neutral/AD/splits_A_R30.json` |
| `results/g0_tie_neutral/AD/splits_D_R30.json` | `results/gate0_tie_neutral/AD/splits_D_R30.json` |
| `results/g0_tie_neutral/g0_tie_neutral_so_sanh.csv` | `results/gate0_tie_neutral/gate0_tie_neutral_comparison.csv` |
| `results/g0_tie_neutral/g0_tie_neutral_ket_luan.csv` | `results/gate0_tie_neutral/gate0_tie_neutral_conclusion.csv` |
| `results/g0_bo_sung/chi_so_tu_du_doan_tho.csv` | `results/gate0_supplement/metrics_from_raw_predictions.csv` |
| `results/g0_bo_sung/config_chi_so.json` | `results/gate0_supplement/config_metrics.json` |
| `results/g0_bo_sung/config_g0_presel.json` | `results/gate0_supplement/config_gate0_presel.json` |
| `results/g0_bo_sung/config_moi_A.json` | `results/gate0_supplement/config_new_A.json` |
| `results/g0_bo_sung/config_moi_A_kiem_tra.json` | `results/gate0_supplement/config_new_A_check.json` |
| `results/g0_bo_sung/config_moi_B.json` | `results/gate0_supplement/config_new_B.json` |
| `results/g0_bo_sung/config_moi_B_kiem_tra.json` | `results/gate0_supplement/config_new_B_check.json` |
| `results/g0_bo_sung/config_moi_C.json` | `results/gate0_supplement/config_new_C.json` |
| `results/g0_bo_sung/config_moi_C_kiem_tra.json` | `results/gate0_supplement/config_new_C_check.json` |
| `results/g0_bo_sung/config_moi_D.json` | `results/gate0_supplement/config_new_D.json` |
| `results/g0_bo_sung/config_moi_D_kiem_tra.json` | `results/gate0_supplement/config_new_D_check.json` |
| `results/g0_bo_sung/config_muc_san_BA.json` | `results/gate0_supplement/config_floor_check_BA.json` |
| `results/g0_bo_sung/g0_presel_kiem_dinh.csv` | `results/gate0_supplement/gate0_presel_tests.csv` |
| `results/g0_bo_sung/g0_presel_tom_tat.csv` | `results/gate0_supplement/gate0_presel_summary.csv` |
| `results/g0_bo_sung/results_moi_A.csv` | `results/gate0_supplement/results_new_A.csv` |
| `results/g0_bo_sung/results_moi_A_kiem_tra.csv` | `results/gate0_supplement/results_new_A_check.csv` |
| `results/g0_bo_sung/results_moi_B.csv` | `results/gate0_supplement/results_new_B.csv` |
| `results/g0_bo_sung/results_moi_B_kiem_tra.csv` | `results/gate0_supplement/results_new_B_check.csv` |
| `results/g0_bo_sung/results_moi_C.csv` | `results/gate0_supplement/results_new_C.csv` |
| `results/g0_bo_sung/results_moi_C_kiem_tra.csv` | `results/gate0_supplement/results_new_C_check.csv` |
| `results/g0_bo_sung/results_moi_D.csv` | `results/gate0_supplement/results_new_D.csv` |
| `results/g0_bo_sung/results_moi_D_kiem_tra.csv` | `results/gate0_supplement/results_new_D_check.csv` |
| `results/g0_bo_sung/results_muc_san_BA.csv` | `results/gate0_supplement/results_floor_check_BA.csv` |
| `results/k2_v2/config_k2_1035e677_CORAL.json` | `results/k2/config_k2_1035e677_CORAL.json` |
| `results/k2_v2/config_k2_9114f8ed_xao_tron_dich.json` | `results/k2/config_k2_9114f8ed_shuffled_target.json` |
| `results/k2_v2/config_k2_cdf6d7ca_cpu_rep00-04.json` | `results/k2/config_k2_cdf6d7ca_cpu_rep00-04.json` |
| `results/k2_v2/config_k2_cdf6d7ca_cpu_rep05-09.json` | `results/k2/config_k2_cdf6d7ca_cpu_rep05-09.json` |
| `results/k2_v2/config_k2_cdf6d7ca_cpu_rep10-14.json` | `results/k2/config_k2_cdf6d7ca_cpu_rep10-14.json` |
| `results/k2_v2/config_k2_cdf6d7ca_cpu_rep15-19.json` | `results/k2/config_k2_cdf6d7ca_cpu_rep15-19.json` |
| `results/k2_v2/config_k2_cdf6d7ca_cpu_rep20-24.json` | `results/k2/config_k2_cdf6d7ca_cpu_rep20-24.json` |
| `results/k2_v2/config_k2_cdf6d7ca_cpu_rep25-29.json` | `results/k2/config_k2_cdf6d7ca_cpu_rep25-29.json` |
| `results/k2_v2/config_k2_fd8feebc_TabPFN_rep00-09.json` | `results/k2/config_k2_fd8feebc_TabPFN_rep00-09.json` |
| `results/k2_v2/config_k2_fd8feebc_TabPFN_rep10-19.json` | `results/k2/config_k2_fd8feebc_TabPFN_rep10-19.json` |
| `results/k2_v2/config_k2_fd8feebc_TabPFN_rep20-29.json` | `results/k2/config_k2_fd8feebc_TabPFN_rep20-29.json` |
| `results/k2_v2/k2_duong_cong.csv` | `results/k2/k2_learning_curve.csv` |
| `results/k2_v2/k2_h5.csv` | `results/k2/k2_h5.csv` |
| `results/k2_v2/k2_hoa.csv` | `results/k2/k2_ties.csv` |
| `results/k2_v2/k2_ket_luan.csv` | `results/k2/k2_conclusion.csv` |
| `results/k2_v2/k2_kiem_dinh.csv` | `results/k2/k2_tests.csv` |
| `results/k2_v2/k2_muc_san.csv` | `results/k2/k2_floor_check.csv` |
| `results/k2_v2/k2_presel_chon.csv` | `results/k2/k2_presel_choice.csv` |
| `results/k2_v2/k2_tbhtl_lambda.csv` | `results/k2/k2_tbhtl_lambda.csv` |
| `results/k2_v2/results_k2_1035e677_CORAL.csv` | `results/k2/results_k2_1035e677_CORAL.csv` |
| `results/k2_v2/results_k2_9114f8ed_xao_tron_dich.csv` | `results/k2/results_k2_9114f8ed_shuffled_target.csv` |
| `results/k2_v2/results_k2_cdf6d7ca_cpu_rep00-04.csv` | `results/k2/results_k2_cdf6d7ca_cpu_rep00-04.csv` |
| `results/k2_v2/results_k2_cdf6d7ca_cpu_rep05-09.csv` | `results/k2/results_k2_cdf6d7ca_cpu_rep05-09.csv` |
| `results/k2_v2/results_k2_cdf6d7ca_cpu_rep10-14.csv` | `results/k2/results_k2_cdf6d7ca_cpu_rep10-14.csv` |
| `results/k2_v2/results_k2_cdf6d7ca_cpu_rep15-19.csv` | `results/k2/results_k2_cdf6d7ca_cpu_rep15-19.csv` |
| `results/k2_v2/results_k2_cdf6d7ca_cpu_rep20-24.csv` | `results/k2/results_k2_cdf6d7ca_cpu_rep20-24.csv` |
| `results/k2_v2/results_k2_cdf6d7ca_cpu_rep25-29.csv` | `results/k2/results_k2_cdf6d7ca_cpu_rep25-29.csv` |
| `results/k2_v2/results_k2_fd8feebc_TabPFN_rep00-09.csv` | `results/k2/results_k2_fd8feebc_TabPFN_rep00-09.csv` |
| `results/k2_v2/results_k2_fd8feebc_TabPFN_rep10-19.csv` | `results/k2/results_k2_fd8feebc_TabPFN_rep10-19.csv` |
| `results/k2_v2/results_k2_fd8feebc_TabPFN_rep20-29.csv` | `results/k2/results_k2_fd8feebc_TabPFN_rep20-29.csv` |
| `results/k2/config_k2_283c1350_cpu_rep00-04.json` | `results/k2_first_run/config_k2_283c1350_cpu_rep00-04.json` |
| `results/k2/config_k2_283c1350_cpu_rep05-09.json` | `results/k2_first_run/config_k2_283c1350_cpu_rep05-09.json` |
| `results/k2/config_k2_283c1350_cpu_rep10-14.json` | `results/k2_first_run/config_k2_283c1350_cpu_rep10-14.json` |
| `results/k2/config_k2_283c1350_cpu_rep15-19.json` | `results/k2_first_run/config_k2_283c1350_cpu_rep15-19.json` |
| `results/k2/config_k2_283c1350_cpu_rep20-24.json` | `results/k2_first_run/config_k2_283c1350_cpu_rep20-24.json` |
| `results/k2/config_k2_283c1350_cpu_rep25-29.json` | `results/k2_first_run/config_k2_283c1350_cpu_rep25-29.json` |
| `results/k2/k2_duong_cong.csv` | `results/k2_first_run/k2_learning_curve.csv` |
| `results/k2/k2_ket_luan.csv` | `results/k2_first_run/k2_conclusion.csv` |
| `results/k2/k2_kiem_dinh.csv` | `results/k2_first_run/k2_tests.csv` |
| `results/k2/k2_presel_chon.csv` | `results/k2_first_run/k2_presel_choice.csv` |
| `results/k2/k2_tbhtl_lambda.csv` | `results/k2_first_run/k2_tbhtl_lambda.csv` |
| `results/k2/results_k2_283c1350_cpu_rep00-04.csv` | `results/k2_first_run/results_k2_283c1350_cpu_rep00-04.csv` |
| `results/k2/results_k2_283c1350_cpu_rep05-09.csv` | `results/k2_first_run/results_k2_283c1350_cpu_rep05-09.csv` |
| `results/k2/results_k2_283c1350_cpu_rep10-14.csv` | `results/k2_first_run/results_k2_283c1350_cpu_rep10-14.csv` |
| `results/k2/results_k2_283c1350_cpu_rep15-19.csv` | `results/k2_first_run/results_k2_283c1350_cpu_rep15-19.csv` |
| `results/k2/results_k2_283c1350_cpu_rep20-24.csv` | `results/k2_first_run/results_k2_283c1350_cpu_rep20-24.csv` |
| `results/k2/results_k2_283c1350_cpu_rep25-29.csv` | `results/k2_first_run/results_k2_283c1350_cpu_rep25-29.csv` |
| `results/k2_coral/config_k2_23fb483a_CORAL_xao_tron_dich.json` | `results/k2_coral/config_k2_23fb483a_CORAL_shuffled_target.json` |
| `results/k2_coral/config_k2_d4851e01_CORAL_kiem_tra_zs.json` | `results/k2_coral/config_k2_d4851e01_CORAL_zs_check.json` |
| `results/k2_coral/config_tach_hiep_phuong_sai.json` | `results/k2_coral/config_coral_covariance_split.json` |
| `results/k2_coral/kiem_tra_zs.csv` | `results/k2_coral/zs_check.csv` |
| `results/k2_coral/phuong_sai_khai_niem.csv` | `results/k2_coral/concept_variance.csv` |
| `results/k2_coral/results_k2_23fb483a_CORAL_xao_tron_dich.csv` | `results/k2_coral/results_k2_23fb483a_CORAL_shuffled_target.csv` |
| `results/k2_coral/tach_hiep_phuong_sai.csv` | `results/k2_coral/coral_covariance_split.csv` |
| `results/k2_coral/tach_hiep_phuong_sai_tom_tat.csv` | `results/k2_coral/coral_covariance_split_summary.csv` |
| `results/trada/config_trada_AB_6f287fc4_cpu.json` | `results/tradaboost/config_tradaboost_AB_6f287fc4_cpu.json` |
| `results/trada/config_trada_AB_abc1681e_kiem_tra_zs.json` | `results/tradaboost/config_tradaboost_AB_abc1681e_zs_check.json` |
| `results/trada/config_trada_AB_db8c3729_xao_tron_dich.json` | `results/tradaboost/config_tradaboost_AB_db8c3729_shuffled_target.json` |
| `results/trada/config_trada_AC_1174d7a2_xao_tron_dich.json` | `results/tradaboost/config_tradaboost_AC_1174d7a2_shuffled_target.json` |
| `results/trada/config_trada_AC_ac4aaa4c_cpu.json` | `results/tradaboost/config_tradaboost_AC_ac4aaa4c_cpu.json` |
| `results/trada/config_trada_AC_cf6be4c9_kiem_tra_zs.json` | `results/tradaboost/config_tradaboost_AC_cf6be4c9_zs_check.json` |
| `results/trada/config_trada_k2l0_2a15d7a3_cpu.json` | `results/tradaboost/config_tradaboost_k2l0_2a15d7a3_cpu.json` |
| `results/trada/config_trada_k2l0_dc584fec_kiem_tra_zs.json` | `results/tradaboost/config_tradaboost_k2l0_dc584fec_zs_check.json` |
| `results/trada/config_trada_k2l0_e327b101_xao_tron_dich.json` | `results/tradaboost/config_tradaboost_k2l0_e327b101_shuffled_target.json` |
| `results/trada/results_trada_AB_6f287fc4_cpu.csv` | `results/tradaboost/results_tradaboost_AB_6f287fc4_cpu.csv` |
| `results/trada/results_trada_AB_abc1681e_kiem_tra_zs.csv` | `results/tradaboost/results_tradaboost_AB_abc1681e_zs_check.csv` |
| `results/trada/results_trada_AB_db8c3729_xao_tron_dich.csv` | `results/tradaboost/results_tradaboost_AB_db8c3729_shuffled_target.csv` |
| `results/trada/results_trada_AC_1174d7a2_xao_tron_dich.csv` | `results/tradaboost/results_tradaboost_AC_1174d7a2_shuffled_target.csv` |
| `results/trada/results_trada_AC_ac4aaa4c_cpu.csv` | `results/tradaboost/results_tradaboost_AC_ac4aaa4c_cpu.csv` |
| `results/trada/results_trada_AC_cf6be4c9_kiem_tra_zs.csv` | `results/tradaboost/results_tradaboost_AC_cf6be4c9_zs_check.csv` |
| `results/trada/results_trada_k2l0_2a15d7a3_cpu.csv` | `results/tradaboost/results_tradaboost_k2l0_2a15d7a3_cpu.csv` |
| `results/trada/results_trada_k2l0_dc584fec_kiem_tra_zs.csv` | `results/tradaboost/results_tradaboost_k2l0_dc584fec_zs_check.csv` |
| `results/trada/results_trada_k2l0_e327b101_xao_tron_dich.csv` | `results/tradaboost/results_tradaboost_k2l0_e327b101_shuffled_target.csv` |
| `results/trada/trada_kiem_dinh.csv` | `results/tradaboost/tradaboost_tests.csv` |
| `results/c1_do_nhay/c1_phep_chinh.csv` | `results/c1_sensitivity/c1_main_tests.csv` |
| `results/c1_do_nhay/c1_phep_phu.csv` | `results/c1_sensitivity/c1_secondary_tests.csv` |
| `results/c1_do_nhay/config_c1_AB_6fc040dc_xao_tron_dich.json` | `results/c1_sensitivity/config_c1_AB_6fc040dc_shuffled_target.json` |
| `results/c1_do_nhay/config_c1_AB_8d38a7e1_cpu.json` | `results/c1_sensitivity/config_c1_AB_8d38a7e1_cpu.json` |
| `results/c1_do_nhay/config_c1_AB_e86061f9_kiem_tra_zs.json` | `results/c1_sensitivity/config_c1_AB_e86061f9_zs_check.json` |
| `results/c1_do_nhay/config_c1_AC_21360709_kiem_tra_zs.json` | `results/c1_sensitivity/config_c1_AC_21360709_zs_check.json` |
| `results/c1_do_nhay/config_c1_AC_653c5fab_cpu.json` | `results/c1_sensitivity/config_c1_AC_653c5fab_cpu.json` |
| `results/c1_do_nhay/config_c1_AC_6a1ee633_xao_tron_dich.json` | `results/c1_sensitivity/config_c1_AC_6a1ee633_shuffled_target.json` |
| `results/c1_do_nhay/results_c1_AB_6fc040dc_xao_tron_dich.csv` | `results/c1_sensitivity/results_c1_AB_6fc040dc_shuffled_target.csv` |
| `results/c1_do_nhay/results_c1_AB_8d38a7e1_cpu.csv` | `results/c1_sensitivity/results_c1_AB_8d38a7e1_cpu.csv` |
| `results/c1_do_nhay/results_c1_AB_e86061f9_kiem_tra_zs.csv` | `results/c1_sensitivity/results_c1_AB_e86061f9_zs_check.csv` |
| `results/c1_do_nhay/results_c1_AC_21360709_kiem_tra_zs.csv` | `results/c1_sensitivity/results_c1_AC_21360709_zs_check.csv` |
| `results/c1_do_nhay/results_c1_AC_653c5fab_cpu.csv` | `results/c1_sensitivity/results_c1_AC_653c5fab_cpu.csv` |
| `results/c1_do_nhay/results_c1_AC_6a1ee633_xao_tron_dich.csv` | `results/c1_sensitivity/results_c1_AC_6a1ee633_shuffled_target.csv` |
| `results/tong_hop_cap/mde_cong0.csv` | `results/gate0_summary/gate0_mde.csv` |
| `results/tong_hop_cap/mde_cong0_bang.csv` | `results/gate0_summary/gate0_mde_table.csv` |
| `results/tong_hop_cap/sd_hieu_bat_cap.csv` | `results/gate0_summary/gate0_score_correlation.csv` |
| `results/tong_hop_cap/config_sd_hieu_bat_cap.json` | `results/gate0_summary/config_gate0_score_correlation.json` |
| `results/kb1_v2/results_kb1v2_99d14779.csv` | `results/zero_shot_AB/results_zero_shot_AB_99d14779.csv` |
| `results/kb1_v2/config_kb1v2_99d14779.json` | `results/zero_shot_AB/config_zero_shot_AB_99d14779.json` |
| `results/kb1_AB/results_kb1_AB_cf3e982a_TabPFN.csv` | `results/zero_shot_AB/results_zero_shot_AB_cf3e982a_TabPFN.csv` |
| `results/kb1_AB/tong_hop_kiem_dinh.csv` | `results/zero_shot_AB/zero_shot_tests.csv` |
| `results/kb1_AC/config_kb1_AC_40a7ef2e.json` | `results/zero_shot_AC/config_zero_shot_AC_40a7ef2e.json` |
| `results/kb1_AC/results_kb1_AC_40a7ef2e_TabPFN.csv` | `results/zero_shot_AC/results_zero_shot_AC_40a7ef2e_TabPFN.csv` |
| `results/kb1_AC/results_kb1_AC_40a7ef2e_cpu.csv` | `results/zero_shot_AC/results_zero_shot_AC_40a7ef2e_cpu.csv` |
| `results/kb1_AC/tong_hop_kiem_dinh.csv` | `results/zero_shot_AC/zero_shot_tests.csv` |
| `results/kb1_AD/config_kb1_AD_4c085b4a.json` | `results/zero_shot_AD/config_zero_shot_AD_4c085b4a.json` |
| `results/kb1_AD/results_kb1_AD_4c085b4a_TabPFN.csv` | `results/zero_shot_AD/results_zero_shot_AD_4c085b4a_TabPFN.csv` |
| `results/kb1_AD/results_kb1_AD_4c085b4a_cpu.csv` | `results/zero_shot_AD/results_zero_shot_AD_4c085b4a_cpu.csv` |
| `results/kb1_AD/tong_hop_kiem_dinh.csv` | `results/zero_shot_AD/zero_shot_tests.csv` |
| `eda/bang1_tong_quan_mien.csv` | `results/data_summary/domain_overview.csv` |
| `eda/bang3_chieu_tac_dong.csv` | `results/data_summary/concept_direction.csv` |
| `prereg/splits_A_R30_M5.json` | `prereg/splits_A_R30_M5.json` |
| `results/du_lieu/so_sanh_hr14999_giripujar.json` | `results/data_summary/hr14999_vs_giripujar.json` |
| `results/du_lieu/so_sanh_hr14999_giripujar_theo_cot.csv` | `results/data_summary/hr14999_vs_giripujar_by_column.csv` |
