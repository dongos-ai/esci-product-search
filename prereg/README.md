# Pre-registration

Week 2 writes `prereg.yaml`. It must cover:
- both comparison families, with metric, direction and margin for each comparison;
- alpha per family, and the Holm-adjusted MDD from the dev power table;
- fallback branches (for example, "no teacher by the end of GPU block A: L7 is the label-trained twin");
- the rule for picking the served configuration;
- the novel-query rule (primary if query overlap exceeds 1%).

`sealing.open_test_qrels("family1")` refuses to run unless this file is committed and the working tree is clean.
