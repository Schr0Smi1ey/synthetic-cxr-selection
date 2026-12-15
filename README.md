# Synthetic CXR selection pipeline

Code for an undergraduate thesis that asks whether *selecting* synthetic chest X-rays
(by centrality, coverage or difficulty in RAD-DINO feature space) helps a DenseNet-121
multilabel classifier more than random synthetic images or real-data rebalancing.

The repository is being added stage by stage. The full run guide will be added in a later commit.

- `configs/` holds the executed settings of the 7,875-image-per-arm study.
- Real MIMIC-CXR and CheXpert images are not included; they must be obtained under their own licenses.
