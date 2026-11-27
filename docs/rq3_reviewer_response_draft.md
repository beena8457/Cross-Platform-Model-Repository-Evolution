# Draft responses to RQ3 reviewer comments

Before submitting the temporal-gap response, reconcile the underlying UTC timestamp/cutoff audit and make Table 12 and the text match the resulting output. The 0.94- and 0.65-day figures below describe the current manuscript table; this draft does not certify them as the final audited estimates. Prefer reporting the same day-based values in both locations rather than converting rounded table values into overly precise hours. Insert final section/figure numbers after compilation.

## Inconsistent temporal gaps and the synchronization conclusion

Thank you for identifying the discrepancy. We have removed the inconsistent references to 3.6 hours and 57 minutes and revised the text to report the same day-based medians as Table 12. We have also removed the categorical conclusion that the platforms are "not synchronized." The revised discussion distinguishes temporal proximity from correspondence between changes: a short interval between commits does not by itself establish an integrated deployment workflow, while a longer interval does not necessarily indicate a failed transfer.

We now report content-linked examples, including corresponding Kokoro documentation edits and an XTTS-v2 sequence connecting implementation, configuration, and a checkpoint identifier. We contrast these with a BGE pair only 22 seconds apart for which no corresponding content edit was established. The revised summary describes these specific maintenance relationships without inferring an overall synchronization rate. Weekly Granger results are reported as exploratory predictive associations, and the failure of the combined diagnostic screen is explicitly acknowledged rather than interpreted as evidence that synchronization is absent.

## Association-rule thresholds

Thank you for requesting a clearer account of these choices. The revised study design explicitly states the baseline filters: support >= 0.08, confidence >= 0.80, and lift >= 1.50. We explain their meaning: a retained pattern occurs in at least 8% of eligible windows, its consequent occurs in at least 80% of antecedent-containing windows, and its conditional co-occurrence is at least 1.5 times the consequent's marginal frequency.

We added a three-panel sensitivity analysis, varying support from 0.01 to 0.20, confidence from 0.50 to 0.95, and lift from 1.00 to 3.00. Each panel holds the other two thresholds at their baseline values and reports the number of retained rules. This makes the dependence of the results on filtering choices visible. We cite the association-rule literature for the algorithm and metric definitions; we do not claim that the literature prescribes these exact numerical thresholds or that the sensitivity analysis identifies an optimal setting. The transaction data, complete numerical rules and sensitivity outputs are included in the replication package.

## Temporal proximity versus semantic correspondence

We agree that temporal proximity alone cannot establish synchronization or propagation. We revised the terminology to describe temporal gaps and artifact-category co-occurrence and removed wording implying that commits necessarily "migrate" or "propagate" between platforms.

We supplemented the aggregate analyses with commit-level content inspection, recording identifiers, changed paths, UTC author timestamps and connecting evidence. For Kokoro, an HF documentation update and a later GitHub update shared seven whitespace-normalized added lines of at least 45 characters. For XTTS-v2, the inspected sequence removed the same implementation/configuration option and subsequently recorded the exact HF checkpoint SHA-256 in GitHub. These links support correspondence in the particular cases, but do not establish causal direction from timestamp order or show that an implementation change generated the weights.

We added a contrasting BGE pair with a 22-second gap but no established corresponding content edit. The threats-to-validity discussion now explains the limitations of author timestamps, purposive case selection, shared repository scope, classification error and the diagnostic limitations of Granger tests. We therefore distinguish temporal association, predictive association and content correspondence, and make no general causal-propagation claim.
