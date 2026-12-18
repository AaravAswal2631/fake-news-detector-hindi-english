# Explanation methods compared

Deleting the k=3 words each method calls most supportive of the model's answer, vs deleting 3 random words. `drop` = fall in the model's log-odds towards its own answer (bigger = the explanation found words the model really relies on). `flips` = share of texts whose answer changes. `clear driver` = texts where at least one single word moves the log-odds by 0.3 or more; for the rest the model relies on many redundant cues and no word stands out.

| method | texts (skipped) | clear driver | drop explained / random | flips explained / random | seconds per explanation | top-5 stability across seeds |
|---|---|---|---|---|---|---|
| occlusion | 161 (39) | 38.5% | 2.85 / 0.45 | 30.4% / 4.1% | 0.016 | 1.0 |
| lime | 200 (0) | 31.0% | 2.99 / 0.39 | 31.5% / 3.8% | 0.074 | 0.549 |

Only the texts with a clear single-word driver:

| method | drop explained / random | flips explained / random |
|---|---|---|
| occlusion | 6.70 / 1.05 | 75.8% / 10.3% |
| lime | 7.35 / 1.14 | 80.6% / 11.9% |

## Examples (weights: positive = towards fake)

- [en, true label real, occlusion] Prohibitory orders in Mumbai extended till September 30
  -> till (-2.46), in (+2.02), Mumbai (+2.02), extended (+1.66), September (+1.48), Prohibitory (-1.38)
- [en, true label real, lime] Prohibitory orders in Mumbai extended till September 30
  -> Prohibitory (-0.15), till (-0.12), orders (-0.07), September (+0.04), 30 (+0.03), extended (-0.03)
- [en, true label fake, occlusion] Indian meat exporting company Al Kabeer Exports Pvt. Ltd. is a Hindu-owned company, and no Muslim has a share in it
  -> Exports (-0.02), is (-0.02), a (-0.02), and (-0.02), no (-0.02), share (-0.02)
- [en, true label fake, lime] Indian meat exporting company Al Kabeer Exports Pvt. Ltd. is a Hindu-owned company, and no Muslim has a share in it
  -> Muslim (+0.03), Hindu (+0.02), is (+0.02), a (+0.02), owned (-0.02), and (+0.02)
- [hi, true label real, occlusion] माँ भारती की सेवा में निरंतर रत आदरणीय गृह मंत्री श्री जी के कोविड संक्रमण के उपरांत स्वस्थ होने पर शुभकामनाएं। आपकी जिजीविषा एवं जीवटता के 
  -> शुभकामनाएं (-0.09), कोविड (-0.05), निरंतर (-0.02), श्री (-0.02), जी (-0.02), संक्रमण (-0.02)
- [hi, true label real, lime] माँ भारती की सेवा में निरंतर रत आदरणीय गृह मंत्री श्री जी के कोविड संक्रमण के उपरांत स्वस्थ होने पर शुभकामनाएं। आपकी जिजीविषा एवं जीवटता के 
  -> शुभकामनाएं (-0.14), जिजीविषा (-0.05), निरंतर (-0.05), पर (-0.04), जी (-0.04), आदरणीय (-0.04)
- [hi, true label fake, occlusion] नग्न होकर घूमते तबलीगी जमात के सदस्य का है ये वीडियो
  -> नग्न (+0.02), घूमते (+0.02), जमात (+0.02), है (+0.02), ये (+0.02), वीडियो (+0.02)
- [hi, true label fake, lime] नग्न होकर घूमते तबलीगी जमात के सदस्य का है ये वीडियो
  -> वीडियो (+0.00), नग्न (+0.00), जमात (+0.00), घूमते (+0.00), के (+0.00), सदस्य (+0.00)
