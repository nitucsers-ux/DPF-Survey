| model | variant | features | intra_auc | intra_eer | intra_acc | fit_seconds | cross_synthetic_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| feature | logreg | spectrum+dct | 0.8506 | 0.23 | 0.77 | 13.083 | 0.7635 |
| feature | rf | cooccurrence+color | 0.7928 | 0.25 | 0.7525 | 2.527 | 0.7359 |
| feature | gboost | spectrum+dct+cooccurrence+color | 0.8659 | 0.2151 | 0.8 | 18.628 | 0.7749 |
| feature | svm | spectrum+dct+cooccurrence+color | 0.8853 | 0.1825 | 0.815 | 14.953 | 0.7906 |