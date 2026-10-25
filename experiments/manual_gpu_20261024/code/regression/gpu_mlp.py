"""CUDA MLP for the separate manual study; no imports/downloads at module load.

Input encoders and target transforms belong to the caller and are fitted on
training rows only. This helper never receives outer/confirmation labels.
"""
from __future__ import annotations
import math
import time
import numpy as np


def _before(deadline, reserve=0.):
    if time.monotonic() + reserve >= deadline:
        raise TimeoutError("CUDA MLP time budget exhausted")


class FittedCudaMLP:
    def __init__(self, model, torch, device, deadline, batch_size=4096):
        self.model, self.torch, self.device = model, torch, device
        self.deadline, self.batch_size = deadline, int(batch_size)

    def predict(self, X):
        torch = self.torch
        values = np.asarray(X, dtype=np.float32)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError("CUDA MLP requires finite encoded predictors")
        if len(values) == 0:
            return np.empty(0, dtype=float)
        output = []
        self.model.eval()
        with torch.no_grad():
            for left in range(0, len(values), self.batch_size):
                _before(self.deadline)
                batch = torch.as_tensor(values[left:left + self.batch_size], device=self.device)
                output.append(self.model(batch).reshape(-1).detach().cpu().numpy())
        _before(self.deadline)
        return np.concatenate(output).astype(float, copy=False)


def fit_gpu_mlp(X_train, y_train, X_valid, y_valid_raw, *, cfg, target_inverse,
                valid_offset, max_epochs, refit, deadline, threads):
    """Train and return a CUDA model, chosen epochs, and device evidence.

    Non-refit selection uses raw-scale validation RMSE. Refit accepts no
    validation labels and either completes exactly max_epochs or raises.
    """
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA MLP requested but this runtime has no usable CUDA; no CPU fallback")
    if refit and y_valid_raw is not None:
        raise ValueError("Fixed CUDA refit cannot receive validation labels")
    if int(max_epochs) < 1:
        raise ValueError("Positive CUDA MLP epoch count required")
    torch.set_num_threads(max(1, int(threads)))
    seed = int(cfg["random_state"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0")
    a = np.asarray(X_train, np.float32)
    y = np.asarray(y_train, np.float32).reshape(-1)
    if a.ndim != 2 or len(a) != len(y) or not len(a) or not np.isfinite(a).all() or not np.isfinite(y).all():
        raise ValueError("Finite aligned CUDA MLP fit arrays required")
    if not refit and (y_valid_raw is None or len(X_valid) != len(y_valid_raw)):
        raise ValueError("CUDA MLP validation labels must align with stop rows")
    sizes = [a.shape[1], *map(int, cfg["hidden_layer_sizes"]), 1]
    if min(sizes) < 1:
        raise ValueError("Positive network widths required")
    layers = []
    for i, (left, right) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(torch.nn.Linear(left, right))
        if i != len(sizes) - 2:
            layers.append(torch.nn.ReLU())
    model = torch.nn.Sequential(*layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate_init"]),
                                 weight_decay=float(cfg["alpha"]))
    criterion = torch.nn.MSELoss()
    tx, ty = torch.as_tensor(a, device=device), torch.as_tensor(y, device=device)
    fitted = FittedCudaMLP(model, torch, device, deadline)
    generator = torch.Generator(device=device).manual_seed(seed)
    batch_size = max(1, min(len(a), int(cfg["batch_size"])))
    best_score, best_state, best_epoch, stale, completed_epochs = math.inf, None, 0, 0, 0
    stopped_for_time = False
    for epoch in range(int(max_epochs)):
        if time.monotonic() >= deadline - 4. and not refit and best_state is not None:
            stopped_for_time = True
            break
        _before(deadline, 2.)
        model.train()
        indices = torch.randperm(len(a), device=device, generator=generator)
        incomplete = False
        for left in range(0, len(a), batch_size):
            if time.monotonic() >= deadline - 3.:
                if refit or best_state is None:
                    raise TimeoutError("CUDA MLP cannot finish the requested epoch budget")
                incomplete, stopped_for_time = True, True
                break
            rows = indices[left:left + batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(tx[rows]).reshape(-1)
            loss = criterion(prediction, ty[rows])
            if not bool(torch.isfinite(loss).item()):
                raise ValueError("CUDA MLP training loss became nonfinite")
            loss.backward()
            optimizer.step()
        if incomplete:
            break
        torch.cuda.synchronize(device)
        completed_epochs = epoch + 1
        if refit:
            best_epoch = completed_epochs
            continue
        raw = np.asarray(target_inverse(fitted.predict(X_valid)), float) + np.asarray(valid_offset, float)
        if not np.isfinite(raw).all():
            raise ValueError("CUDA MLP raw validation prediction became nonfinite")
        score = float(np.sqrt(np.mean((raw - np.asarray(y_valid_raw, float)) ** 2)))
        if best_state is None or score < best_score - max(1e-9, abs(best_score) * 1e-6):
            best_score, best_epoch, stale = score, completed_epochs, 0
            # Tensors are copied to CPU so subsequent optimization cannot
            # mutate the saved champion through shared storage.
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= 25:
            break
    if refit:
        if completed_epochs != int(max_epochs):
            raise TimeoutError("CUDA MLP fixed refit ended before selected epoch count")
    else:
        if best_state is None:
            raise RuntimeError("CUDA MLP did not complete a selectable epoch")
        model.load_state_dict(best_state)
    devices = sorted({str(p.device) for p in model.parameters()})
    if devices != ["cuda:0"]:
        raise RuntimeError("CUDA MLP parameters are not on the requested GPU")
    model.eval()
    _before(deadline)
    evidence = dict(native_device="cuda:0", parameter_devices=devices,
                    torch_version=str(torch.__version__), cuda_version=str(torch.version.cuda),
                    gpu_name=torch.cuda.get_device_name(device),
                    implementation="torch_mlp_relu_adam", parameter_count=sum(p.numel() for p in model.parameters()),
                    batch_size=batch_size, optimizer="Adam", weight_decay=float(cfg["alpha"]),
                    early_stopping_metric="raw_rmse" if not refit else None,
                    completed_epochs=completed_epochs, selected_epochs=best_epoch,
                    checkpoint_scope="fit_and_stop_only" if not refit else "fixed_refit_no_stop_labels",
                    checkpoint_cpu_clone=not refit, stopped_for_time=stopped_for_time,
                    automatic_cpu_fallback=False)
    return fitted, int(best_epoch), evidence
