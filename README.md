# DGSA

The code is mainly based on [HyperCRS](https://github.com/zysensmile/HyberCRS).

The `./data` and `./tmp` directories contain the dataset files after graph augmentation.

## Environment Settings

Versions observed in the tested local environment:

python: 3.10.19

pytorch: 2.4.1+cu121

dgl: 2.4.0+cu124 (imported version)

cuda toolkit/runtime: 12.1

The CUDA suffixes identify library builds within the same Conda environment; DGL's package metadata reports `2.1.0`, which differs from its imported version above.

## Training
`python RL_model.py --data_name <data_name>`

## Evaluation
`python evaluate_coverage.py --data_name <data_name> --load_rl_epoch <checkpoint_epoch>`
