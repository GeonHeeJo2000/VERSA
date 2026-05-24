import os
import json
import argparse
import warnings

import pickle
import pandas as pd
from sklearn.model_selection import train_test_split

import xgboost
import catboost
import tabpfn

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
warnings.filterwarnings("ignore", message="pkg_resources is deprecated")

from env import PROJECT_DIR
from model.pytorch_tabular.models import (
    TabNetModelConfig,
    TabTransformerConfig,
    FTTransformerConfig,
)
from model.sequence import UnifiedSequenceModel
import datatools.vaep.component as vaep_component
import datatools.vaep.dataset as vaep_dataset

import datatools.correction.component as correction_component
import datatools.correction.dataset as correction_dataset

component_dict = {
    "vaep_xgboost": vaep_component.XGBoostComponent,
    "vaep_catboost": vaep_component.CatBoostComponent,
    "vaep_tabpfn": vaep_component.TabPFNComponent,
    "vaep_tabnet": vaep_component.DeepTabularComponent,
    "vaep_tab_transformer": vaep_component.DeepTabularComponent,
    "vaep_ft_transformer": vaep_component.DeepTabularComponent,
    
    "vaep_lstm": vaep_component.SequenceComponent,
    "vaep_gru": vaep_component.SequenceComponent,
    "vaep_transformer": vaep_component.SequenceComponent,
    
    "correct_lstm": correction_component.SequenceComponent,
    "correct_gru": correction_component.SequenceComponent,
    "correct_transformer": correction_component.SequenceComponent,
}

model_dict = {
    "xgboost": xgboost.XGBClassifier,
    "catboost": catboost.CatBoostClassifier,
    "tabpfn": tabpfn.TabPFNClassifier,
    "tabnet": TabNetModelConfig,
    "tab_transformer": TabTransformerConfig,
    "ft_transformer": FTTransformerConfig,
    "lstm": UnifiedSequenceModel,
    "gru": UnifiedSequenceModel,
    "transformer": UnifiedSequenceModel,
}

dataset_dict = {
    "tabular_spadl_vaep": vaep_dataset.TabularDataset,
    "tabular_atomic_vaep": vaep_dataset.TabularDataset,
    "tabular_versa_vaep": vaep_dataset.TabularDataset,

    "sequence_spadl_vaep": vaep_dataset.SequenceDataset,
    "sequence_atomic_vaep": vaep_dataset.SequenceDataset,
    "sequence_versa_vaep": vaep_dataset.SequenceDataset,
    "sequence_versa_correct": correction_dataset.EventCorrectionDataset,
}

def split_datasets(data_path_lst, representation, debug):
    # competition_id to data provider mapping
    provider_dict = {
        (587, 1379): ("Bepro", "k_league1_2021"),
        (587, 1951): ("Bepro", "k_league1_2022"),
        (587, 2807): ("Bepro", "k_league1_2023"),
        (587, 3669): ("Bepro", "k_league1_2024"),
        (587, 4539): ("Bepro", "k_league1_2025"), # for test

        (588, 1380): ("Bepro", "k_league2_2021"),
        (588, 1952): ("Bepro", "k_league2_2022"),
        (588, 2808): ("Bepro", "k_league2_2023"),
        (588, 3668): ("Bepro", "k_league2_2024"),
        (588, 4540): ("Bepro", "k_league2_2025"), # for test

        (43, 3): ("StatsBomb", "world_cup_2018"),   # for test
        (11, 1): ("StatsBomb", "Laliga_2017_2018"), # for test
        (108, 282): ("StatsBomb", "j_league_2024"),

        (364, 181150): ("Wyscout", "Premier_league_2017_2018"),
        (795, 181144): ("Wyscout", "Laliga_2017_2018"), # for test
        (426, 181137): ("Wyscout", "Bundesliga_2017_2018"),
        (524, 181248): ("Wyscout", "SerieA_2017_2018"),
        (412, 181189): ("Wyscout", "Ligue1_2017_2018"),
        (28, 10078): ("Wyscout", "world_cup_2018"), # for test
    }

    train_ids = [
        # Bepro K League 1
        (587, 1379), # Bepro k_league1_2021
        (587, 1951), # Bepro k_league1_2022
        (587, 2807), # Bepro k_league1_2023
        (587, 3669), # Bepro k_league1_2024

        # Bepro K League 2
        (588, 1380), # Bepro k_league2_2021
        (588, 1952), # Bepro k_league2_2022
        (588, 2808), # Bepro k_league2_2023
        (588, 3668), # Bepro k_league2_2024

        # StatsBomb
        (108, 282),    # j_league_2024

        # Wyscout
        (364, 181150), # Premier_league_2017_2018
        (426, 181137), # Bundesliga_2017_2018
        (524, 181248), # SerieA_2017_2018
        (412, 181189), # Ligue1_2017_2018
    ]

    test_ids = [
        (587, 4539),   # Bepro k_league1_2025
        (588, 4540),   # Bepro k_league2_2025

        (43, 3),       # StatsBomb world_cup_2018
        (11, 1),       # StatsBomb Laliga_2017_2018

        (795, 181144), # Wyscout Laliga_2017_2018
        (28, 10078),   # Wyscout world_cup_2018
    ]

    df_train_games, df_valid_games, df_test_games = [], [], []
    for data_path in data_path_lst:
        data_h5 = os.path.join(data_path, representation, "data.h5")
        with pd.HDFStore(data_h5, mode='r') as store:
            games = store["games"]

            train_games = games[
                games[["competition_id", "season_id"]]
                .apply(tuple, axis=1)
                .isin(train_ids)
            ].reset_index(drop=True)
            test_games = games[
                games[["competition_id", "season_id"]]
                .apply(tuple, axis=1)
                .isin(test_ids)
            ].reset_index(drop=True)

            train_games = train_games.sort_values(["competition_id", "season_id", "game_id"]).reset_index(drop=True)
            test_games = test_games.sort_values(["competition_id", "season_id", "game_id"]).reset_index(drop=True)

            # print(f"\n==== Loaded games from {data_path} ====")
            # print(train_games)
            # print(test_games)

            # split specific seasons for test set
            train_games, valid_games = train_test_split(train_games, test_size=0.2, random_state=42)

            train_games["data_path"] = data_h5
            valid_games["data_path"] = data_h5
            test_games["data_path"] = data_h5

            df_train_games.append(train_games)
            df_valid_games.append(valid_games)
            df_test_games.append(test_games)

    df_train_games = pd.concat(df_train_games, axis=0).reset_index(drop=True)
    df_valid_games = pd.concat(df_valid_games, axis=0).reset_index(drop=True)
    df_test_games = pd.concat(df_test_games, axis=0).reset_index(drop=True)

    df_train_games = df_train_games.sort_values(["competition_id", "season_id", "game_id"]).reset_index(drop=True)
    df_valid_games = df_valid_games.sort_values(["competition_id", "season_id", "game_id"]).reset_index(drop=True)
    df_test_games = df_test_games.sort_values(["competition_id", "season_id", "game_id"]).reset_index(drop=True)

    # for quick smoke tests on the full pipeline
    if debug:
        n_head = 2
        df_train_games = df_train_games.head(n_head).reset_index(drop=True)
        df_valid_games = df_valid_games.head(n_head).reset_index(drop=True)
        df_test_games = df_test_games.head(n_head).reset_index(drop=True)
        print(f"\nTest Dataset for Debug: Train = {df_train_games.shape[0]}, Valid = {df_valid_games.shape[0]}, Test = {df_test_games.shape[0]}")
    else:
        print(f"\nFull Dataset: Train = {df_train_games.shape[0]}, Valid = {df_valid_games.shape[0]}, Test = {df_test_games.shape[0]}")

    return df_train_games, df_valid_games, df_test_games

def prepare_datasets(games, dataset_cls, args, split):
    """
    Prepare dataset and save in structured folders:
    model/window/version_X/{train, valid, test}/dataset.pkl
    Also save info.txt with game IDs and yfns for reproducibility.

    Args:
        split (str): "train", "valid", or "test"
        split_game_ids (list): list of game IDs for this split
        args: command line arguments with model/window/yfns etc.
        base_data_path (str): root path where model/window folders exist
        version (int): version number for this split/task
        transform: optional transform function
    """

    dataset_path = os.path.join(args.dataset_dir_path, f"{split}_dataset.pkl")
    info_path = os.path.join(args.dataset_dir_path, f"{split}_info.txt")

    # Create dataset if not exists
    if not os.path.exists(dataset_path):
        dataset_kwargs = dict(
            games=games,
            model=args.model,
            task=args.task,
            representation=args.representation,
            format=args.format,
            nb_prev_actions=args.nb_prev_actions,
            label=args.label
        )
        dataset = dataset_cls(**dataset_kwargs)
        print(f"Processd {split} dataset")

        # Save dataset
        with open(dataset_path, "wb") as f:
            pickle.dump(dataset, f)
        print(f"Saved {split} dataset to {dataset_path}")

        # Save info.txt
        with open(info_path, "w") as f:
            f.write(f"Game IDs: {games.game_id.to_list()}\n")
            f.write(f"model: {args.model}\n")
            f.write(f"task: {args.task}\n")
            f.write(f"nb_prev_actions: {args.nb_prev_actions}\n")
    else:
        print(f"Load {split} dataset from {dataset_path}")
        with open(dataset_path, "rb") as f:
            dataset = pickle.load(f)

    if args.task == "vaep":
        print(f"{split} Dataset: {dataset.get_input_dim()}")
    elif hasattr(dataset, "X_num") and hasattr(dataset, "Y_cat"):
        print(
            f"Size={len(dataset)}, "
            f"X_num.shape={dataset.X_num.shape}, X_cat.shape={dataset.X_cat.shape}, "
            f"Y_num.shape={dataset.Y_num.shape}, Y_cat.shape={dataset.Y_cat.shape}"
        )
    elif hasattr(dataset, "X_num"):
        print(f"Size={len(dataset)}, X_num.shape={dataset.X_num.shape}, X_cat.shape={dataset.X_cat.shape}")

    return dataset

def test(test_dataset, component):
    metrics, Y_hat = component.test(test_dataset)
    #Y_hat = component.predict(test_dataset)
    print(Y_hat)
    
    df_preds = pd.concat([test_dataset.actions.reset_index(drop=True), test_dataset.targets.reset_index(drop=True), Y_hat.reset_index(drop=True)], axis=1)
    
    print("\n==== Test results ====")
    print(df_preds)
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    return metrics, df_preds

def train(train_dataset, valid_dataset, args, params):
    component_cls = component_dict[f"{args.task}_{args.model}"]
    component = component_cls(
        model=model_dict[args.model],
        params=params,
    )

    component.train(train_dataset, valid_dataset)
    return component

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Model parameter parser.")

    parser.add_argument('--trial', type=int, required=True, help="Trial number for the experiment.")
    parser.add_argument('--data_path', type=str, nargs='+', required=True, help='Paths to the datasets')
    parser.add_argument('--representation', type=str, required=True, help='Data representation method (e.g., spadl, atomicspadl, versa)')
    parser.add_argument('--format', type=str, required=True, help='format type (e.g., std, full)')
    parser.add_argument('--task', type=str, required=True, help='Task type: vaep or correct')
    parser.add_argument('--model', type=str, required=True, help='Model type (e.g., xgboost, catboost, dcn, tabnet)')
    parser.add_argument('--nb_prev_actions', type=int, required=True, help='Number of previous actions to consider')
    parser.add_argument('--label', type=str, default=None, help='Next Prediction horizon label (e.g., 15_seconds, 1_action, etc.).')
    parser.add_argument('--params_file', type=str, required=True, help='Path to the JSON file containing parameters')
    parser.add_argument('--debug', action='store_true', help='Run in debug mode with a small subset of data for quick testing.')
    parser.add_argument('--test_only', action='store_true', help='Only run the test phase using a pre-trained model and skip training.')

    args = parser.parse_args()
    model_path = os.path.join(PROJECT_DIR, "stores", args.representation, args.model)
    os.makedirs(model_path, exist_ok=True)

    save_path = os.path.join(model_path, f"{args.trial:03d}")
    os.makedirs(save_path, exist_ok=True)

    # argument
    window_tag = f"prev{args.nb_prev_actions}"
    if args.model in ["xgboost", "catboost", "tabpfn", "edcn", "fm", "tabnet", "tab_transformer", "ft_transformer"]:
        dataset_suffix = f"tabular_{args.format}_{args.task}_{args.label}_{window_tag}"
        dataset_suffix = dataset_suffix + "_debug" if args.debug else dataset_suffix
        # dataset_suffix = dataset_suffix + "_wo_swap"
        
        dataset_dir_path = os.path.join(PROJECT_DIR, "data", "training_sets", args.representation, dataset_suffix)
        if args.task == "correct":
            raise ValueError("Event correction requires a sequence model such as transformer/lstm/gru")
        dataset_cls = dataset_dict[f"tabular_{args.representation}_{args.task}"] # Load DataLoader
    elif args.model in ["lstm", "gru", "transformer"]:
        dataset_suffix = f"sequence_{args.format}_{args.task}_{args.label}_{window_tag}" if args.task == "vaep" else f"sequence_{args.format}_{args.task}_{window_tag}"
        dataset_suffix = dataset_suffix + "_debug" if args.debug else dataset_suffix

        dataset_dir_path = os.path.join(PROJECT_DIR, "data", "training_sets", args.representation, dataset_suffix)
        dataset_cls = dataset_dict[f"sequence_{args.representation}_{args.task}"] # Load DataLoader
    else:
        raise ValueError(f"Unsupported model type: {args.model}")
    args.dataset_dir_path = dataset_dir_path
    os.makedirs(dataset_dir_path, exist_ok=True)

    params_dict = {}
    with open(os.path.join(PROJECT_DIR, args.params_file), 'r') as f:
        all_params = json.load(f)
    params = all_params.get(args.model, {})  # get model's parameter

    if args.debug and args.model in ["tabnet", "tab_transformer", "ft_transformer", "lstm", "gru", "transformer"]:
        params["TrainerConfig"].update({"max_epochs": 2, "min_epochs": 1})
    elif args.debug and args.model in ["catboost"]:
        params["ModelConfig"].update({"iterations": 20, "depth": 1})
    else:
        pass

    params["experiment_name"] = os.path.join(PROJECT_DIR, "stores", args.representation, args.model, f"{args.trial:03d}")

    # Save all parameters to JSON file
    with open(os.path.join(save_path, "params.json"), "w") as f:
        json.dump(params, f)

    # Save arguments to JSON file
    with open(os.path.join(save_path, "args.json"), "w") as f:
        json.dump(vars(args), f)

    # split Game IDs
    df_train_games, df_valid_games, df_test_games = split_datasets(args.data_path, args.representation, args.debug)

    # prepare datasets and save to disk for reproducibility
    train_dataset = prepare_datasets(df_train_games, dataset_cls, args, split="train")
    valid_dataset = prepare_datasets(df_valid_games, dataset_cls, args, split="valid")
    test_dataset = prepare_datasets(df_test_games, dataset_cls, args, split="test")

    if not args.test_only:
        component = train(train_dataset, valid_dataset, args, params)
        with open(os.path.join(save_path, "component.pkl"), "wb") as f:
            pickle.dump(component, f)
    else:
        # Load pre-trained component
        if os.path.exists(os.path.join(save_path, "component.pkl")):
            with open(os.path.join(save_path, "component.pkl"), "rb") as f:
                component = pickle.load(f)
            print(f"Loaded pre-trained model from {component.best_ckpt}")
        else:
            component_cls = component_dict[f"{args.task}_{args.model}"]
            component = component_cls(
                model=model_dict[args.model],
                params=params,
            )
        
    # DDP spawns multiple processes; only rank 0 should run test & save results
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        metrics, df_preds = test(test_dataset, component)

        with open(os.path.join(save_path, "metrics.json"), "w") as f:
            json.dump(metrics, f)
        df_preds.to_csv(os.path.join(save_path, "df_preds.csv"), index=False)
        
