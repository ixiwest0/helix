import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "helix"))
from cox_nnet import CIndex, trainCoxMlp


DEFAULT_ZIP = Path("/Users/imseoyeong/Downloads/5fold_unicox_p001-20260710T213738Z-2-001.zip")
DEFAULT_DATA_DIR = Path("5fold_unicox_p001")
DEFAULT_OUTPUT_DIR = Path("cox_nnet_5fold_results")
TIME_COL = "OS_MONTHS"
STATUS_COL = "OS_STATUS"
INDEX_COL = "Unnamed: 0"


def parse_args():
    parser = argparse.ArgumentParser(description="Run Python 3 cox-nnet on 5-fold unicox data.")
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--max-iter", type=int, default=4000)
    parser.add_argument("--patience", type=int, default=1000)
    parser.add_argument("--eval-step", type=int, default=23)
    parser.add_argument("--l2-start", type=float, default=-3.0)
    parser.add_argument("--l2-stop", type=float, default=1.67)
    parser.add_argument("--l2-step", type=float, default=0.33)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=123)
    return parser.parse_args()


def ensure_data(zip_path, data_dir):
    if data_dir.exists():
        return
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing zip file: {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir.parent)


def load_fold(data_dir, fold):
    fold_dir = data_dir / f"fold_{fold}"
    train_file = next(fold_dir.glob("train_unicox_*.csv"))
    val_file = next(fold_dir.glob("val_unicox_*.csv"))
    test_file = next(fold_dir.glob("test_unicox_*.csv"))
    selected_file = next(fold_dir.glob("selected_genes_*.csv"))
    train = pd.read_csv(train_file)
    val = pd.read_csv(val_file)
    test = pd.read_csv(test_file)
    selected = pd.read_csv(selected_file)["selected_gene"].astype(str).tolist()
    genes = [gene for gene in selected if gene in train.columns]
    if not genes:
        raise ValueError(f"Fold {fold} has no selected genes present in train file.")
    return train, val, test, genes


def make_xy(train, val, test, genes):
    x_train_raw = train[genes].apply(pd.to_numeric, errors="coerce")
    means = x_train_raw.mean(axis=0)
    stds = x_train_raw.std(axis=0).replace(0, 1).fillna(1)

    def transform(df):
        x = df[genes].apply(pd.to_numeric, errors="coerce")
        x = x.fillna(means)
        x = (x - means) / stds
        ytime = pd.to_numeric(df[TIME_COL], errors="coerce")
        ystatus = pd.to_numeric(df[STATUS_COL], errors="coerce")
        keep = ~(x.isna().any(axis=1) | ytime.isna() | ystatus.isna())
        return (
            x.loc[keep].to_numpy(dtype=np.float32),
            ytime.loc[keep].to_numpy(dtype=np.float32),
            ystatus.loc[keep].to_numpy(dtype=np.float32),
            df.loc[keep, INDEX_COL].to_numpy() if INDEX_COL in df.columns else np.arange(keep.sum()),
        )

    return transform(train), transform(val), transform(test)


def base_search_params(args, validation_data=None):
    params = dict(
        method="nesterov",
        learning_rate=args.learning_rate,
        momentum=0.9,
        max_iter=args.max_iter,
        stop_threshold=0.995,
        patience=args.patience,
        patience_incr=2,
        rand_seed=args.seed,
        eval_step=args.eval_step,
        lr_decay=0.9,
        lr_growth=1.0,
    )
    if validation_data is not None:
        params["validation_data"] = validation_data
    return params


def plot_loss_curve(history, output_path, title):
    iterations = history["iteration"]
    plt.figure(figsize=(8, 5))
    plt.plot(iterations, history["train_loss"], label="train loss", linewidth=2)
    if not np.all(np.isnan(history["val_loss"])):
        plt.plot(iterations, history["val_loss"], label="val loss", linewidth=2)
    plt.xlabel("iteration")
    plt.ylabel("negative partial log-likelihood + L2")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_cindex_curve(history, output_path, title):
    iterations = history["iteration"]
    plt.figure(figsize=(8, 5))
    plt.plot(iterations, history["val_cindex"], label="val c-index", color="#2c7fb8", linewidth=2)
    plt.xlabel("iteration")
    plt.ylabel("c-index")
    plt.ylim(0, 1)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_history(history, output_path):
    pd.DataFrame(history).to_csv(output_path, index=False)


def l2_grid(args):
    return np.arange(args.l2_start, args.l2_stop, args.l2_step)


def run_fold(args, fold, output_dir):
    fold_output = output_dir / f"fold_{fold}"
    fold_output.mkdir(parents=True, exist_ok=True)

    train, val, test, genes = load_fold(args.data_dir, fold)
    (x_train, ytime_train, ystatus_train, train_ids), (x_val, ytime_val, ystatus_val, val_ids), (x_test, ytime_test, ystatus_test, test_ids) = make_xy(train, val, test, genes)

    fold_rows = []
    best = None
    for l2_log in l2_grid(args):
        model_params = dict(node_map=None, input_split=None, L2_reg=float(np.exp(l2_log)))
        search_params = base_search_params(args, validation_data=(x_val, ytime_val, ystatus_val))
        model, cost = trainCoxMlp(x_train, ytime_train, ystatus_train, model_params, search_params, verbose=False)
        history = model.training_history
        best_val_cindex = float(np.nanmax(history["val_cindex"]))
        final_val_cindex = float(history["val_cindex"][-1])
        final_val_loss = float(history["val_loss"][-1])
        final_train_loss = float(history["train_loss"][-1])
        row = dict(
            fold=fold,
            l2_log=float(l2_log),
            l2_reg=float(np.exp(l2_log)),
            final_train_loss=final_train_loss,
            final_val_loss=final_val_loss,
            final_val_cindex=final_val_cindex,
            best_val_cindex=best_val_cindex,
            selected_gene_count=len(genes),
            train_n=len(ytime_train),
            val_n=len(ytime_val),
            test_n=len(ytime_test),
        )
        fold_rows.append(row)
        save_history(history, fold_output / f"history_l2_{l2_log:.2f}.csv")
        if best is None or (best_val_cindex, -final_val_loss) > (best["best_val_cindex"], -best["final_val_loss"]):
            best = dict(row)
            best["model"] = model
            best["history"] = history

    plot_loss_curve(best["history"], fold_output / f"fold_{fold}_loss_curve.png", f"Fold {fold} loss curve, log(L2)={best['l2_log']:.2f}")
    plot_cindex_curve(best["history"], fold_output / f"fold_{fold}_val_cindex_curve.png", f"Fold {fold} validation c-index")

    best_model = best["model"]
    test_theta = best_model.predictNewData(x_test)
    test_cindex = float(CIndex(best_model, x_test, ytime_test, ystatus_test))
    predictions = pd.DataFrame(
        {
            INDEX_COL: test_ids,
            "OS_MONTHS": ytime_test,
            "OS_STATUS": ystatus_test,
            "risk_score": test_theta,
        }
    )
    predictions.to_csv(fold_output / f"fold_{fold}_test_predictions.csv", index=False)

    fold_summary = pd.DataFrame(fold_rows)
    fold_summary.to_csv(fold_output / f"fold_{fold}_l2_profile.csv", index=False)
    best_summary = {k: v for k, v in best.items() if k not in {"model", "history"}}
    best_summary["test_cindex"] = test_cindex
    best_summary["learning_rate"] = args.learning_rate
    best_summary["max_iter"] = args.max_iter
    best_summary["patience"] = args.patience
    best_summary["eval_step"] = args.eval_step
    with open(fold_output / f"fold_{fold}_best_summary.json", "w") as f:
        json.dump(best_summary, f, indent=2)

    return best_summary


def main():
    args = parse_args()
    ensure_data(args.zip_path, args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for fold in args.folds:
        print(f"Running fold {fold}")
        summaries.append(run_fold(args, fold, args.output_dir))
    pd.DataFrame(summaries).to_csv(args.output_dir / "cox_nnet_5fold_summary.csv", index=False)


if __name__ == "__main__":
    main()
