# What fine-tuning changes about the edits (E4B, 100 test tasks, 8 first-round edits per task)

Edit size = changed lines (per changed block, the larger of lines removed and lines added).

| run | usable % | distinct edits / task | median edit size | 1-2-line edits % | failed edits with a new identifier % | correct edits with a new identifier % | correct % of sampled | median size of correct edits |
|---|---|---|---|---|---|---|---|---|
| base, no reasoning (`ers_e4b_ft_base_nothink`) | 92.4 | 5.55 | 3 | 40.1 | 62.4 | 16.7 | 20.2 | 2.0 |
| SFT on reference fixes (`ers_e4b_ft_gold`) | 80.9 | 5.64 | 4 | 35.9 | 68.4 | 19.8 | 13.2 | 2.0 |
| SFT on own edits, reasoning stripped (`ers_e4b_ft_sd_nothink`) | 87.8 | 5.52 | 2.0 | 50.7 | 45.7 | 13.9 | 18.0 | 2.0 |
| base, with reasoning (`ers_e4b_ft_base_think`) | 95.6 | 5 | 3 | 49.0 | 49.4 | 16.1 | 23.2 | 2.0 |
| SFT on own edits with reasoning (`ers_e4b_ft_sd_think`) | 96.4 | 5 | 3 | 48.4 | 50.9 | 16.3 | 23.8 | 2.0 |
| DPO on own graded edits (`ers_e4b_ft_dpo`) | 95.9 | 5.08 | 3 | 47.2 | 50.0 | 16.6 | 23.4 | 2 |

## Training targets

| training set | examples | median edit size | 1-2-line edits % |
|---|---|---|---|
| reference fixes (SFT targets) (`edit_sft_v2.jsonl`) | 428 | 5.0 | 31.8 |
| own correct edits (self-distillation targets) (`selfdistill_nothink_v2.jsonl`) | 481 | 2 | 50.9 |
