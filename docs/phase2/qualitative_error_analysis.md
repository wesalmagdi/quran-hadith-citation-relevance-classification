# Qualitative error analysis

Outcome-stratified exploratory sample: three examples per citation type per category where available, seed 7; 30 entries, 27 unique citations. Categories overlap. Full development counts: E9 FP 52, FN 42, only E9 correct among E7/E8/E9 22, both competitors correct and E9 wrong 17, all three wrong 23. The table records each unique citation once; IDs enable local inspection without publishing original dataset text.

| Question | Response | Annotation | Type | Gold | E7 | E8 | E9 | Observation |
|---|---|---|---|---:|---:|---:|---:|---|
| Q03062 | R002060 | 2 | Ayah | 0 | 1 | 0 | 1 | Forgiveness is topical but does not explain the bathroom supplication. |
| Q07718 | R004060 | 2 | Ayah | 0 | 0 | 0 | 1 | Verse on created pairs does not resolve memorization versus understanding. |
| Q02267 | R002807 | 2 | Ayah | 0 | 1 | 0 | 1 | General remembrance on numbered days does not settle the requested comparison. |
| Q00780 | R003583 | 2 | matn | 0 | 1 | 0 | 1 | General fasting merit does not address the pilgrim-specific condition. |
| Q02821 | R002931 | 1 | matn | 0 | 0 | 0 | 1 | Shared Arabic root refers to marriage proposal rather than Friday sermon. |
| Q02006 | R001683 | 2 | matn | 0 | 0 | 1 | 1 | General merit of ablution does not address omitted washing. |
| Q00342 | R001757 | 3 | Ayah | 1 | 0 | 0 | 0 | Reconciliation provides indirect support for marital disagreement. |
| Q00848 | R001852 | 2 | Ayah | 1 | 1 | 1 | 0 | Ability condition or proxy pilgrimage evidence directly addresses inability. |
| Q02417 | R001082 | 1 | Ayah | 1 | 0 | 0 | 0 | Prayer-time wording requires interpretation. |
| Q00777 | R003085 | 2 | matn | 1 | 1 | 0 | 0 | Reward during illness/travel is indirectly applied to caregiving. |
| Q01098 | R004055 | 8 | matn | 1 | 1 | 1 | 0 | Initiating greetings directly supports the question. |
| Q00848 | R001852 | 3 | matn | 1 | 1 | 1 | 0 | Ability condition or proxy pilgrimage evidence directly addresses inability. |
| Q06794 | R003331 | 1 | Ayah | 1 | 0 | 0 | 1 | Pilgrimage evidence recognized despite noisy question wording. |
| Q07809 | R003802 | 1 | Ayah | 1 | 0 | 0 | 1 | Mortality and permanence are conceptually related. |
| Q04770 | R003898 | 1 | Ayah | 1 | 0 | 0 | 1 | Consulting knowledgeable people indirectly supports limits of understanding. |
| Q06895 | R003078 | 2 | matn | 0 | 1 | 1 | 0 | Five pillars are unrelated to five Hadith compilers. |
| Q03548 | R000337 | 2 | matn | 0 | 1 | 1 | 0 | Hadith on mistakes and coercion does not define the divine name. |
| Q01760 | R002237 | 2 | matn | 1 | 0 | 0 | 1 | General travel restriction is relevant to the question. |
| Q04150 | R002487 | 1 | Ayah | 1 | 1 | 1 | 0 | Demand for proof indirectly relates to criticism. |
| Q07993 | R004544 | 1 | Ayah | 0 | 0 | 0 | 1 | Guidance verse does not establish the decoration/monotheism relationship. |
| Q04918 | R001797 | 1 | matn | 1 | 1 | 1 | 0 | Traditional parentage rule is relevant to modern genetic evidence. |
| Q06828 | R002644 | 1 | Ayah | 1 | 0 | 0 | 0 | Narrative evidence requires distinguishing speakers and actions. |
| Q07401 | R003272 | 3 | Ayah | 0 | 1 | 1 | 1 | General misguidance does not establish the specific spiritual-readiness claim. |
| Q03007 | R002094 | 3 | Ayah | 1 | 0 | 0 | 0 | Night worship indirectly supports the Taraweeh question. |
| Q08188 | R002209 | 1 | matn | 1 | 0 | 0 | 0 | General Paradise description is treated as relevant by the dataset. |
| Q04669 | R001032 | 4 | matn | 0 | 1 | 1 | 1 | Responsibility Hadith does not directly establish purpose of creation. |
| Q02012 | R001403 | 3 | matn | 0 | 1 | 1 | 1 | Intoxicants Hadith is unrelated to selling blood; generated context makes an unsupported connection. |

## Findings
False positives illustrate topical similarity without specific evidential support, lexical ambiguity and misleading generated context. False negatives include indirect relevance and missed direct evidence. E9 sometimes rejects misleading overlap (five compilers versus five pillars) and recognizes conceptual relevance (consulting experts), but these strengths are not universal. The selling-blood example shows that generated context can assert unsupported connections; all three models predicted relevance. The decoration example shows a similar possible context distraction for E9. These are observable characteristics, not causal diagnoses of model internals. No context ablation was conducted. No labels or parameters were changed. The sample is small and outcome-stratified, not representative; no theme prevalence or independent annotation agreement is claimed. This is not a religious ruling or authenticity assessment.
