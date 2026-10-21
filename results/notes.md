The ``raw_tests'' folder had the original implementation results. However, some other variations were explored... This means that:
* **raw_tests** has the original results values for trepan, bat, prelim (kde), alpa (outdated version), dt, and decode variations (optimised, unlimited, and normal), **from which alpa should be removed!!!**
* **pruned_decode** has additional tests were **decode_optimised** was pruned to specific depths
* **prelim_tests** accounts for several prelim variations (kde, gmm, smote, unif) that should be present in the final comparison + new alpa version

In the end, there should be the following methods:
* dt
* trepan
* bat
* prelim_kde
* prelim_unif
* prelim_gmm
* prelim_smote
* alpa
* decode
* decode_optimised
* decode_unlimited
* pruned_decode_5 (depth of 5)
* pruned_decode_7 (depth of 7)