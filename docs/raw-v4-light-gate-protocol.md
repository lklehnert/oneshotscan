# Follow-up control: leave already bright scans alone

The first illumination comparison showed avoidable changes on unshaded pages,
especially in graphics. Test a separate `neutral-smoothed-gated` arm on the
same inputs. This is a follow-up on consumed development results, not independent
confirmation. The two earlier neutral variants and the classical baseline are
recomputed without adjustment.

Use the mean sRGB on existing paper seeds. Apply exactly `neutral-smoothed`
if the paper median is at most 0.75 (uniformly dim capture), or if its p10 is
at most 0.80 and its p90–p10 is at least 0.10 (substantial variation into the
shadows). Otherwise return the exact unmodified scan. No seeds also means no
correction. All thresholds are fixed for this arm before its evaluation; no
reference, file identity, or WarpDoc category is available when making the
decision. A low-contrast cast or moderate shadow can be missed; colored paper
can look dim. This is not a classifier for those cases.

Report the unchanged four-arm metrics, intervention counts by synthetic
profile and real case, and whether fewer clean pages are changed at the cost
of missing useful corrections. Keep this optional regardless of outcome.
