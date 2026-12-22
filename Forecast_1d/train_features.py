"""Train multivariate-history, two-target point forecasters.

This is deliberately separate from legacy train.py to preserve prior flux-only
models, results, checkpoint semantics and SAR-residual experiments.

Example:
 python -m Forecast_1d.train_features --model gru --feature-set all --target-mode anomaly --device cuda --amp
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .feature_experiment import (FEATURE_SETS, MODEL_NAMES, TARGET_MODES,
                                  FeatureExperiment, PointTransform, base_folder,
                                  experiment_variant, prepare_experiment_bundle,
                                  CALENDAR_FEATURE_NAMES, save_json, set_seed, torch_device,
                                  add_window_arguments, resolve_window_lengths, audit_windows,
                                  contiguous_window_views, add_seasonal_feature_arguments,
                                  validate_seasonal_args, seasonal_training_origins,
                                  seasonal_metadata, seasonal_bundle_config,
                                  future_input_provider, model_future_config)
from .experiment import select_points


def build_parser():
    """Construct the command-line argument parser."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODEL_NAMES, default="gru")
    p.add_argument("--points", nargs="+", default=None)
    p.add_argument("--feature-set", choices=FEATURE_SETS, default="all",
                   help="flux=2, era5=8, all=20 historical channels")
    p.add_argument("--target-mode", choices=TARGET_MODES, default="anomaly")
    p.add_argument("--features-dir", type=Path, default=None)
    p.add_argument("--dataset-dir", type=Path, default=None,
                   help="Original atlantic15 dataset, for unchanged split dates")
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--run-id", default=None, help="Defaults to seed<N>; change for alternate hyperparameters")
    p.add_argument("--samples-per-day", type=int, choices=(1, 24), default=1)
    p.add_argument("--period", default="1979-2026")
    p.add_argument("--train-stride", type=int, default=1)
    p.add_argument("--eval-stride", type=int, default=1)
    add_window_arguments(p)
    add_seasonal_feature_arguments(p)
    p.add_argument("--preflight", action="store_true", help="Audit prepared data, windows and SAR; no training")
    p.add_argument("--loss-weighting", choices=("normalized", "physical"), default="normalized",
                   help="Normalized MSE (legacy) or proportional to pooled physical MSE")
    p.add_argument("--val-days", type=int, default=730)
    p.add_argument("--test-days", type=int, default=365)
    p.add_argument("--climatology-radius", type=int, default=15)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--min-delta", type=float, default=1e-5)
    p.add_argument("--scheduler", choices=("none", "plateau"), default="plateau")
    p.add_argument("--lr-patience", type=int, default=3)
    p.add_argument("--lr-factor", type=float, default=0.5)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--hidden-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--amp", action="store_true", help="Enable CUDA BF16 autocast (A100)")
    p.add_argument("--calendar-features", action="store_true",
                   help="Append six cyclic calendar channels to history and decode known future calendar covariates")
    p.add_argument("--experiment-dir", type=Path, default=None,
                   help="Store all variants/models under one self-contained experiment bundle")
    p.add_argument("--overwrite", action="store_true")
    return p


def _batched_score(model, x, y, device, size, amp, future_calendar=None, loss_weights=None):
    """Compute batched validation MSE, optionally conditioning on known future calendar."""
    import torch
    model.eval()
    errors = 0.0
    n = 0
    with torch.inference_mode():
        for start in range(0, len(x), size):
            xb = torch.as_tensor(x[start:start+size]).to(device)
            cb = (torch.as_tensor(future_calendar[start:start+size]).to(device)
                  if future_calendar is not None else None)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=amp and device.type == "cuda"):
                pred = (model(xb, cb) if cb is not None else model(xb)).float()
            yb = torch.as_tensor(y[start:start+size]).to(device)
            if pred.shape != yb.shape:
                raise ValueError(f"Validation output shape {pred.shape}, expected {yb.shape}")
            err = (pred - yb).square()
            if loss_weights is not None:
                err = err * loss_weights
            errors += err.sum().item()
            n += err.numel()
    score = float(errors / n)
    if not np.isfinite(score):
        raise FloatingPointError("Nonfinite validation MSE")
    return score


def train_one(exp, args, point_id, root):
    """Train one for the train features workflow."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from .models.neural import build_model, default_config, tcn_receptive_field

    point_idx = exp.point_ids.index(point_id)
    tr = PointTransform(exp, point_idx, args.feature_set, args.target_mode,
                        args.climatology_radius,
                        use_calendar_features=args.calendar_features)
    split = exp.split
    train_origins = seasonal_training_origins(exp, args.future_seasonal, args.seasonal_warmup_years)
    val_origins = split.origins("val")
    calendar_train = calendar_val = None
    if exp.samples_per_day == 24:
        x_train, y_train, calendar_train = contiguous_window_views(
            tr, train_origins, args.in_len, args.out_len, split.train_stride)
        x_val, y_val, calendar_val = contiguous_window_views(
            tr, val_origins, args.in_len, args.out_len, split.eval_stride)
    else:
        x_train, y_train = tr.windows(train_origins, args.in_len, args.out_len)
        x_val, y_val = tr.windows(val_origins, args.in_len, args.out_len)
        if tr.use_calendar_features:
            calendar_train = tr.future_calendar(train_origins, args.out_len)
            calendar_val = tr.future_calendar(val_origins, args.out_len)
        if (not np.isfinite(x_train).all() or not np.isfinite(y_train).all() or
                not np.isfinite(x_val).all() or not np.isfinite(y_val).all()):
            raise ValueError(f"Nonfinite train/validation windows in {point_id}")
    future_provider = future_input_provider(tr, args)
    if future_provider is not None:
        # Keep the strided history/target views, materialize only future features.
        calendar_train = future_provider.inputs(train_origins, args.out_len)
        calendar_val = future_provider.inputs(val_origins, args.out_len)
        print(f"[future features] {point_id}: {args.future_seasonal}, "
              f"train={calendar_train.shape}, val={calendar_val.shape}", flush=True)
        del future_provider
    set_seed(args.seed + point_idx)
    device = torch_device(args.device)
    config = default_config(args.model, hidden_size=args.hidden_size, dropout=args.dropout,
                            input_length=args.in_len if exp.samples_per_day == 24 else None)
    config = model_future_config(config, args)
    loss_weights = None
    if args.loss_weighting == "physical":
        weights = tr.y_scale ** 2
        loss_weights = torch.as_tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    if args.model == "tcn":
        print(f"[TCN] receptive_field={tcn_receptive_field(config['kernel_size'], config['dilations'])}, input={args.in_len}", flush=True)
    model = build_model(
        args.model, args.in_len, args.out_len, config,
        input_channels=x_train.shape[2],
        calendar_channels=len(CALENDAR_FEATURE_NAMES) if args.calendar_features else 0,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=args.lr_patience,
        factor=args.lr_factor, min_lr=args.min_lr)
        if args.scheduler == "plateau" else None)
    train_tensors = [torch.as_tensor(x_train), torch.as_tensor(y_train)]
    if calendar_train is not None:
        train_tensors.append(torch.as_tensor(calendar_train))
    loader = DataLoader(TensorDataset(*train_tensors),
                        batch_size=args.batch_size, shuffle=True, num_workers=0)
    dest = root / args.model / point_id
    dest.mkdir(parents=True, exist_ok=True)
    existing = [name for name in ("best.pt", "last.pt", "train_metadata.json") if (dest/name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"{dest} has existing {existing}; specify another --run-id or --overwrite")
    # A previous metadata file must never make interrupted retraining look complete.
    if args.overwrite:
        (dest / "train_metadata.json").unlink(missing_ok=True)
    best_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    saved = {
        "format_version": 2, "model": args.model, "point_id": point_id,
        "feature_set": args.feature_set, "target_mode": args.target_mode,
        "calendar_features": bool(args.calendar_features),
        "calendar_feature_names": list(CALENDAR_FEATURE_NAMES) if args.calendar_features else [],
        "input_feature_names": list(tr.input_feature_names),
        "features_dir": str(exp.features.path), "flux_dataset_dir": str(exp.flux.path),
        "features_sha256": exp.hash,
        "feature_names": list(tr.feature_names),
        "n_input_channels": int(x_train.shape[2]), "input_length": args.in_len,
        "horizon": args.out_len, "train_end": split.train_end,
        "samples_per_day": exp.samples_per_day, "train_stride": split.train_stride,
        "eval_stride": split.eval_stride,
        "val_start": split.val_start, "val_end": split.val_end,
        "test_start": split.test_start, "test_end": split.test_end,
        "train_last_date": str(exp.features.dates[split.train_end-1]),
        "val_first_date": str(exp.features.dates[split.val_start]),
        "test_first_date": str(exp.features.dates[split.test_start]),
        "val_days": args.val_days, "test_days": args.test_days,
        "model_config": config, "transform": tr.metadata(),
        "optimizer": {"name": "AdamW", "learning_rate": args.learning_rate,
                       "weight_decay": args.weight_decay,
                       "batch_size": args.batch_size, "scheduler": args.scheduler,
                       "patience": args.patience, "min_delta": args.min_delta,
                       "grad_clip": args.grad_clip, "seed": args.seed + point_idx,
                       "amp_bf16": bool(args.amp)},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_metric": "validation_normalized_mse" if loss_weights is None else "validation_physical_mse_scaled",
        "loss_weighting": args.loss_weighting,
        "channel_loss_weights": [1.0, 1.0] if loss_weights is None else loss_weights.cpu().tolist(),
        "tcn_receptive_field": tcn_receptive_field(config["kernel_size"], config["dilations"]) if args.model == "tcn" else None,
        "point_order": list(exp.point_ids),
    }
    saved.update(seasonal_metadata(exp, args.future_seasonal, args.seasonal_warmup_years, args.calendar_features, args.climatology_radius))
    for epoch in range(1, args.epochs+1):
        model.train()
        epoch_error, epoch_count = 0., 0
        for batch in loader:
            if calendar_train is not None:
                xb, yb, cb = batch
                cb = cb.to(device)
            else:
                xb, yb = batch
                cb = None
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=args.amp and device.type == "cuda"):
                pred = model(xb, cb) if cb is not None else model(xb)
                if pred.shape != yb.shape:
                    raise ValueError(f"Training output shape {pred.shape}, expected {yb.shape}")
                squared = (pred.float() - yb).square()
                loss = (squared if loss_weights is None else squared * loss_weights).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: point={point_id}, epoch={epoch}")
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            epoch_error += float(loss.detach().item()) * len(xb)
            epoch_count += len(xb)
        train_mse = epoch_error / epoch_count
        val_mse = _batched_score(
            model, x_val, y_val, device, args.batch_size, args.amp,
            future_calendar=calendar_val, loss_weights=loss_weights,
        )
        improved = (val_mse < best_loss)
        meaningful = val_mse < (best_loss - args.min_delta)
        if improved:
            best_loss, best_epoch = val_mse, epoch
            temp = dest / "best.pt.tmp"
            torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                        "validation_mse": val_mse}, temp)
            temp.replace(dest / "best.pt")
        if meaningful:
            bad_epochs = 0
        else:
            bad_epochs += 1
        if scheduler:
            scheduler.step(val_mse)
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_mse": train_mse,
                        "val_mse": val_mse, "lr": lr})
        print(f"[train] {point_id} {args.model} [{args.feature_set}/{args.target_mode}] "
              f"epoch {epoch:03d} train={train_mse:.6f} val={val_mse:.6f} "
              f"best={best_loss:.6f} lr={lr:.2e}", flush=True)
        if bad_epochs >= args.patience:
            print(f"[early-stop] {point_id} epoch={epoch} best_epoch={best_epoch}", flush=True)
            break
    torch.save({"state_dict": model.state_dict(), "epoch": epoch}, dest / "last.pt")
    saved["best_epoch"] = best_epoch
    saved["best_validation_mse"] = best_loss
    saved["epochs_completed"] = epoch
    save_json(dest / "train_metadata.json", saved)
    with (dest / "history.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=("epoch", "train_mse", "val_mse", "lr"))
        writer.writeheader()
        writer.writerows(history)
    print(f"[saved] {dest}/best.pt, last.pt, history.csv, train_metadata.json", flush=True)


def run(args):
    """Run the train features workflow using its configured options."""
    validate_seasonal_args(args)
    args.in_len, args.out_len = resolve_window_lengths(args.samples_per_day, args.in_len, args.out_len)
    if min(args.in_len, args.out_len, args.epochs, args.batch_size, args.patience) <= 0:
        raise ValueError("Window sizes, epochs, batch size and patience must be positive")
    if not 0 < args.lr_factor < 1:
        raise ValueError("--lr-factor must lie in (0,1)")
    exp = FeatureExperiment(features_directory=args.features_dir,
                            flux_directory=args.dataset_dir,
                            in_len=args.in_len, out_len=args.out_len,
                            val_days=args.val_days, test_days=args.test_days,
                            samples_per_day=getattr(args, "samples_per_day", 1),
                            period_label=getattr(args, "period", "1979-2026"),
                            train_stride=getattr(args, "train_stride", 1),
                            eval_stride=getattr(args, "eval_stride", 1))
    if args.preflight:
        import json
        from .models.baselines import fit_seasonal, forecast_seasonal
        train_origins = seasonal_training_origins(exp, args.future_seasonal, args.seasonal_warmup_years)
        report = audit_windows(exp, train_origins=train_origins)
        report["n_train_origins_before_warmup"] = int(len(exp.split.origins("train")))
        all_origins = {"train": train_origins, "val": exp.split.origins("val"), "test": exp.split.origins("test")}
        report.update(seasonal_metadata(exp, args.future_seasonal, args.seasonal_warmup_years,
                                        args.calendar_features, args.climatology_radius))
        ids = select_points(exp.point_ids, args.points)
        for point in ids:
            tr = PointTransform(exp, exp.point_ids.index(point), args.feature_set,
                                args.target_mode, args.climatology_radius, args.calendar_features)
            provider = future_input_provider(tr, args)
            for name in ("train", "val", "test"):
                origins = all_origins[name][[0, -1]]
                x, y = tr.windows(origins, args.in_len, args.out_len)
                np.testing.assert_allclose(tr.unscale(y, origins),
                    tr.y_raw[origins[:, None] + np.arange(1, args.out_len+1)], rtol=1e-5, atol=1e-4)
                if provider is not None:
                    features = provider.inputs(origins, args.out_len)
                    if features.shape != (2, args.out_len, 8):
                        raise ValueError("Invalid seasonal feature shape")
                    np.testing.assert_array_equal(features[:, :, :6], tr.future_calendar(origins, args.out_len))
                    if name != "train" and args.future_seasonal != "control":
                        # Check exact baseline parity on the evaluation splits.
                        climat, coeff = fit_seasonal(tr.y_raw, exp.features.dates,
                                                     exp.split.train_end, args.climatology_radius)
                        expected = forecast_seasonal(tr.y_raw, exp.features.dates, origins, args.out_len,
                                                     climat, coeff if args.future_seasonal == "sar" else None).transpose(0, 2, 1)
                        np.testing.assert_allclose(provider.physical(origins, args.out_len), expected, atol=1e-8, rtol=1e-8)
                    report.setdefault("seasonal_feature_audit", {})[name] = provider.audit(all_origins[name], args.out_len)
        climate, phi = fit_seasonal(exp.features.targets, exp.features.dates,
                                   exp.split.train_end, args.climatology_radius)
        sar = forecast_seasonal(exp.features.targets, exp.features.dates,
                                exp.split.origins("val")[:1], args.out_len, climate, phi)
        if not np.isfinite(sar).all():
            raise ValueError("Nonfinite SAR prediction")
        report.update(feature_set=args.feature_set, target_mode=args.target_mode,
                      calendar_features=args.calendar_features,
                      sar_climatology_shape=list(climate.shape), sar_phi=phi.tolist())
        try:
            import torch
        except ImportError:
            report["neural_smoke_test"] = "skipped: PyTorch unavailable"
        else:
            from .models.neural import build_model, default_config, tcn_receptive_field
            torch.set_num_threads(min(4, torch.get_num_threads()))
            set_seed(args.seed)
            point = ids[0]
            tr = PointTransform(exp, exp.point_ids.index(point), args.feature_set,
                                args.target_mode, args.climatology_radius, args.calendar_features)
            for name in ("train", "val", "test"):
                contiguous_window_views(tr, all_origins[name], args.in_len, args.out_len,
                                        exp.split.train_stride if name == "train" else exp.split.eval_stride)
            origins = train_origins[:2]
            x, y = tr.windows(origins, args.in_len, args.out_len)
            xb, yb = torch.from_numpy(x), torch.from_numpy(y)
            provider = future_input_provider(tr, args)
            future = provider.inputs(origins, args.out_len) if provider is not None else tr.future_calendar(origins, args.out_len)
            cb = torch.from_numpy(future) if future is not None else None
            checks = {}
            for name in MODEL_NAMES:
                if name == "gru":  # not in the seven-model launcher
                    continue
                config = default_config(name, input_length=args.in_len if exp.samples_per_day == 24 else None,
                                        hidden_size=args.hidden_size, dropout=args.dropout)
                config = model_future_config(config, args)
                model = build_model(name, args.in_len, args.out_len, config,
                                    input_channels=x.shape[-1],
                                    calendar_channels=len(CALENDAR_FEATURE_NAMES) if cb is not None else 0)
                pred = model(xb, cb) if cb is not None else model(xb)
                if pred.shape != yb.shape or not torch.isfinite(pred).all():
                    raise ValueError(f"{name}: invalid neural forward-pass output")
                (pred-yb).square().mean().backward()
                if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise ValueError(f"{name}: nonfinite gradient")
                checks[name] = {"output_shape": list(pred.shape), "backward": "ok"}
                if provider is not None:
                    # Test the actual decoder's dependency on the two added channels.
                    model.eval()
                    with torch.no_grad():
                        modified = cb.clone()
                        modified[:, :, 6:] += 1
                        change = (model(xb, modified)-model(xb, cb)).abs().max().item()
                    if not np.isfinite(change) or change <= 0:
                        raise ValueError(f"{name}: seasonal feature path has no effect")
                    checks[name].update(future_input_shape=list(cb.shape),
                                        seasonal_feature_perturbation_max_change=change)
                if name == "tcn":
                    checks[name]["receptive_field"] = tcn_receptive_field(config["kernel_size"], config["dilations"])
            report["neural_smoke_test"] = checks
        if args.experiment_dir is not None:
            audit_name = "data_audit.json" if args.future_seasonal == "none" else f"data_audit_{args.future_seasonal}.json"
            save_json(args.experiment_dir / audit_name, report)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return report
    run_id = args.run_id or f"seed{args.seed}"
    points = select_points(exp.point_ids, args.points)
    if args.experiment_dir is not None:
        bundle_config = {
            "format_version": 1,
            "features_sha256": exp.hash,
            "features_dir": str(exp.features.path),
            "flux_dataset_dir": str(exp.flux.path),
            "feature_set": args.feature_set,
            "samples_per_day": exp.samples_per_day,
            "period": getattr(args, "period", "1979-2026"),
            "dates_start": str(exp.features.dates[0]),
            "dates_end": str(exp.features.dates[-1]),
            "n_dates": int(exp.n_dates),
            "point_ids": list(exp.point_ids),
            "input_length": args.in_len,
            "horizon": args.out_len,
            "val_days": args.val_days,
            "test_days": args.test_days,
            "train_stride": exp.split.train_stride,
            "eval_stride": exp.split.eval_stride,
            "climatology_radius": args.climatology_radius,
            "seed": args.seed,
            "split": {
                "train_end": exp.split.train_end,
                "val_start": exp.split.val_start,
                "val_end": exp.split.val_end,
                "test_start": exp.split.test_start,
                "test_end": exp.split.test_end,
            },
        }
        bundle_config.update(seasonal_bundle_config(exp, args))
        bundle = prepare_experiment_bundle(args.experiment_dir, bundle_config)
        root = bundle / "models" / experiment_variant(args.target_mode, args.calendar_features, args.future_seasonal)
    else:
        root = base_folder(results_override=args.results_dir, target_mode=args.target_mode,
                           feature_set=args.feature_set, run_id=run_id, out_len=args.out_len,
                           samples_per_day=exp.samples_per_day, period_label=getattr(args, "period", "1979-2026"))
    print(f"[setup] features={exp.features.path} shape={exp.features.features.shape}"
          f" dates={exp.features.dates[0]}..{exp.features.dates[-1]}", flush=True)
    print(f"[setup] set={args.feature_set}, names={exp.selected_names(args.feature_set)}, "
          f"train_end={exp.split.train_end}, val={exp.split.val_start}:{exp.split.val_end}, "
          f"test={exp.split.test_start}:{exp.split.test_end}", flush=True)
    print(f"[setup] models={args.model}, points={points}, output={root}", flush=True)
    for point_id in points:
        train_one(exp, args, point_id, root)
    return root


def main(argv=None):
    """Run the train features workflow using its configured options."""
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
