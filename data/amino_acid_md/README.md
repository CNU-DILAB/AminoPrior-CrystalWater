# Amino acid MD hydration data

AminoPrior was pretrained on hydration data from MD simulations of 21 capped amino acid systems:
the 20 standard amino acids, with histidine in two tautomeric forms (HSD and HSE). Each system
was capped with ACE and NME groups and simulated in TIP3P water with GROMACS and the CHARMM36
force field.

- 5,001 frames per system, 105,021 frames in total
- one residue–water record per frame: the heavy-atom coordinates of the residue and the oxygen
  positions of the surrounding water molecules
- split into 94,521 training, 5,250 validation and 5,250 test records

The record files are not yet included in this repository. The pretrained weights obtained from
them are in `tools/amino_prior/amino_model_md.pt`.
