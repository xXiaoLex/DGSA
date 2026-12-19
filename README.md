# DGSA

The code is mainly based on [HyperCRS](https://github.com/zysensmile/HyberCRS).

The `./data` and `./tmp` directories contain the dataset files after graph augmentation.

## Environment Settings
python: 3.10.19

pytorch: 2.4.1+cu121

dgl: 2.4.0+cu124

## Training
`python RL_model.py --data_name <data_name>`

## Evaluation

The trained weights for DGSA are available on [Google Drive](https://drive.google.com/drive/folders/1zqeGAho0iSB5uVauS6QJECQj5sihSXj7?usp=sharing).

`python evaluate_coverage.py --data_name <data_name> --load_rl_epoch <checkpoint_epoch>`
