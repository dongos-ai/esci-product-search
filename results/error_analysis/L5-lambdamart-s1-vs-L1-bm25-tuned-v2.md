# Development error analysis

Analyst: four assistant reviewers; independent human annotation: False.

counts within a deliberately stratified dev audit sample; not population error rates

| Cause | Loss cases | Win cases |
|---|---:|---:|
| brand | 12 | 5 |
| empty_html_field | 3 | 4 |
| label_noise_suspected | 38 | 15 |
| negation | 9 | 4 |
| number_unit_quantity | 12 | 6 |
| other | 82 | 24 |
| size_color | 13 | 1 |
| uncertain | 89 | 23 |

## Examples

- Query `$2 pop tube not a pack` (loss, delta -0.1714): The query excludes a pack, yet BunMo 8pk is graded Exact and falls from rank 1 to 5. The new top item is a mixed fidget pack graded Substitute. Pack exclusion and the visible grades conflict, so the metric loss is not a clean measure of constraint satisfaction.
- Query `+crunchy peanuts not butter` (loss, delta -0.0863): The new top item is creamy peanut butter graded Irrelevant, while several crunchy peanut butters are graded Exact despite 'not butter'. This exposes both a negation failure and a possible query/grade inconsistency; the grade issue is a hypothesis, not an independent correction.
- Query `0.5 cc syringe without needle` (loss, delta -0.0229): Both systems put the 3ml syringe graded Irrelevant first. The new model demotes an Exact 1ml syringe from rank 2 to 14 while promoting an Exact 5ml syringe. None of the displayed capacities is 0.5cc; the intended capacity versus measured-dose distinction needs more context.
- Query `1 day shipping fidgets not from china` (loss, delta -0.0280): The query asks for one-day shipping and excludes China. Those delivery/origin facts are not present in the shown catalog fields, so the reordering among Exact fidget products cannot be attributed confidently to satisfying the requested constraints.
- Query `1/2 npt die` (loss, delta -0.0047): The 1/2 NPT die with 1-1/2-inch outside diameter falls from rank 3 to 5. Distinguishing thread size from outside diameter and reading fractions matters here; matching several isolated numbers does not establish the requested 1/2 NPT specification.
- Query `10 x 5 x 13 inch polka dot party bags without handles` (loss, delta -0.3121): The model demotes Exact-graded 10x5x13 bags explicitly 'with handles' and promotes a size-matching marble-pattern Substitute. The query says polka dot and without handles, so the large metric loss coexists with visible conflicts in the relevance grades and multiple attributes.
- Query `10x 13 picture without the frame` (loss, delta -0.0549): The query excludes the frame, but both displayed rankings contain frames. 'Without mat' in product titles is a different exclusion. The new first item is an 11x13 frame graded Irrelevant, adding a dimension mismatch to the scope error.
- Query `16 inch ring light without stand` (loss, delta -0.0389): The requested ring light is 16 inches without a stand. A 12-inch kit with tripod is graded Exact and is demoted, while a 16-inch product graded Substitute moves first. Visible size/stand constraints conflict with the Exact grade, making this a suspected annotation issue as well as a constraint-sensitive case.
- Query `2x72 belt grinder` (loss, delta -0.0023): A backing plate graded Complement remains first in both systems, while the complete 2x72 grinder graded Exact drops from rank 2 to 6. The important semantic distinction is a complete machine versus its matching accessories, not merely matching the 2x72 string.
- Query `3/8 fid` (loss, delta -0.0160): The exact 3/8-inch fid remains first, but another explicit 3/8 FID drops from rank 2 to 11 while a more generic fid set rises. The loss lies in ordering size-compatible tools below the unchanged top result; the displayed evidence does not support a brand-preference claim.
- Query `36x72 shower glass panel` (loss, delta -0.1925): A 48x36x72 enclosure graded Substitute is promoted above two 36x72 Exact products, and a 33x78 panel also rises. The model appears to match shared numbers without reliably binding width and height to the requested panel dimensions.
- Query `5x8 rug` (loss, delta -0.0042): The displayed harmed and promoted products are all graded Exact and explicitly 5x8 rugs. Their tradeoff does not reveal a clear size, brand or exclusion failure; the small full-list metric loss cannot be diagnosed confidently from these examples alone.
