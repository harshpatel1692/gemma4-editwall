"""ERS runs (generation + graded candidates) included in the public release; shared by make_release.py and budget.py."""
ERS_RUNS = ["ers_e2b_v4", "ers_e4b_v4", "ers_e2b_v6", "ers_e4b_v6", "ers_e2b_v7",          # pools A, B, C (Table 2, Figure 1)
            "ers_e2b_agent", "ers_e4b_agent", "ers_e2b_gold", "ers_e4b_gold",               # agent site vs reference site
            "ers_e2b_graph", "ers_e4b_graph",                                               # graph-retrieved context
            "ers_e4b_ft_base_nothink", "ers_e4b_ft_base_think", "ers_e4b_ft_gold",          # fine-tuning arms and base runs
            "ers_e4b_ft_sd_nothink", "ers_e4b_ft_sd_think", "ers_e4b_ft_dpo",
            "ers_e4b_selfgen", "ers_e4b_selfgen2"]                                          # 344 training tasks, reference site
