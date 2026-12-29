"""
Physics-Informed Neural Networks (PINN) for FiberNet.

Embeds physical laws into neural network training:
- Equilibrium conditions (force balance)
- Constitutive laws (stress-strain relations)
- Boundary conditions
- Strain/displacement compatibility

Components
----------
- PhysicsLoss: Computes physics-based loss terms
- PINNModel: Wraps any FiberNet model with physics constraints
- train_pinn: Training loop with physics + data loss

Examples
--------
>>> from fibernet.ml.pinn import PhysicsLoss, PINNModel, train_pinn
>>> from fibernet.ml.models import FiberMLP
>>> base_model = FiberMLP(n_features=20, n_outputs=3)  # [ux, uy, sigma]
>>> pinn = PINNModel(base_model, physics_loss=PhysicsLoss(lambda_eq=1.0))
>>> history = train_pinn(pinn, X_train, y_train, collocation_points=X_coll)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    HAS_TORCH = False
else:
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True


def _require_torch():
    if not HAS_TORCH:
        raise ImportError("PyTorch required: pip install torch")


if HAS_TORCH:

    class PhysicsLoss(nn.Module):
        """Physics-based loss terms for fiber network mechanics.

        Implements:
        - Equilibrium: ∇·σ + f = 0 (force balance)
        - Constitutive: σ = E·ε (Hooke's law)
        - Boundary conditions (Dirichlet/Neumann)
        - Infinitesimal strain/displacement compatibility (2-D, pointwise fields)

        Parameters
        ----------
        lambda_eq : float
            Weight for equilibrium loss.
        lambda_const : float
            Weight for constitutive law loss.
        lambda_bc : float
            Weight for boundary condition loss.
        lambda_energy : float
            Legacy setting retained for compatibility; unused. Mean stored
            energy is a diagnostic, not a valid stand-alone loading loss.
        youngs_modulus : float
            Material Young's modulus (E).
        """

        def __init__(
            self,
            lambda_eq: float = 1.0,
            lambda_const: float = 0.5,
            lambda_bc: float = 1.0,
            lambda_energy: float = 0.1,
            youngs_modulus: float = 1e9,
        ):
            super().__init__()
            if not all(np.isfinite(v) and v >= 0 for v in (lambda_eq,lambda_const,lambda_bc,lambda_energy)):
                raise ValueError("physics loss weights must be finite and nonnegative")
            if not np.isfinite(youngs_modulus) or youngs_modulus <= 0:
                raise ValueError("Young's modulus must be finite and positive")
            self.lambda_eq = lambda_eq
            self.lambda_const = lambda_const
            self.lambda_bc = lambda_bc
            self.lambda_energy = lambda_energy
            self.E = youngs_modulus

        @staticmethod
        def _field(value, width, name, rows=None):
            if (not isinstance(value, torch.Tensor) or value.ndim != 2
                    or value.shape[1] != width or value.shape[0] == 0
                    or (rows is not None and value.shape[0] != rows)
                    or not torch.is_floating_point(value) or not torch.isfinite(value).all()):
                raise ValueError(f"{name} must be a nonempty finite (N, {width}) tensor")

        @staticmethod
        def _pointwise_gradient(values, coords):
            if not coords.requires_grad or not values.requires_grad:
                raise ValueError("physics fields must depend on differentiable coordinates")
            try:
                return torch.autograd.grad(values.sum(), coords, create_graph=True,
                                           retain_graph=True)[0]
            except RuntimeError as exc:
                raise ValueError("physics field is disconnected from coordinates") from exc

        def equilibrium_loss(self, pred_stress: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
            """Zero body-force equilibrium for 2-D pointwise stress fields."""
            self._field(coords, 2, "coords")
            self._field(pred_stress, 3, "stress", len(coords))
            gx, gy, gxy = [self._pointwise_gradient(pred_stress[:, i], coords)
                           for i in range(3)]
            return ((gx[:,0]+gxy[:,1])**2).mean()+((gxy[:,0]+gy[:,1])**2).mean()

        def constitutive_loss(
            self,
            pred_stress: torch.Tensor,
            pred_strain: torch.Tensor,
        ) -> torch.Tensor:
            """2-D isotropic Hooke special case nu=0 with tensor shear epsilon_xy."""
            self._field(pred_stress, 3, "stress")
            self._field(pred_strain, 3, "strain", len(pred_stress))
            return F.mse_loss(pred_stress, self.E * pred_strain)

        def boundary_loss(self, pred_displacement, target_displacement, boundary_mask):
            """Prescribed full-component displacement on selected rows."""
            self._field(pred_displacement, 2, "displacement")
            self._field(target_displacement, 2, "target_bc", len(pred_displacement))
            if (not isinstance(boundary_mask, torch.Tensor)
                    or boundary_mask.dtype != torch.bool
                    or boundary_mask.shape != (len(pred_displacement),)):
                raise ValueError("boundary_mask must be a boolean (N,) tensor")
            if not boundary_mask.any():
                return pred_displacement.sum()*0.
            return F.mse_loss(pred_displacement[boundary_mask], target_displacement[boundary_mask])

        def energy_loss(self, pred_stress, pred_strain):
            """Mean strain energy density; diagnostic only, not a minimization objective."""
            self._field(pred_stress, 3, "stress")
            self._field(pred_strain, 3, "strain", len(pred_stress))
            return (0.5*(pred_stress[:,:2]*pred_strain[:,:2]).sum(dim=-1)
                    + pred_stress[:,2]*pred_strain[:,2]).mean()

        def forward(
            self,
            predictions: Dict[str, torch.Tensor],
            coords: Optional[torch.Tensor] = None,
            boundary_mask: Optional[torch.Tensor] = None,
            target_bc: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            """Compute total physics loss.

            Parameters
            ----------
            predictions : dict
                Model outputs. Expected keys depend on model configuration:
                - "displacement": (N, 2) displacement field
                - "stress": (N, 3) stress field [σ_xx, σ_yy, σ_xy]
                - "strain": (N, 3) strain field [ε_xx, ε_yy, ε_xy]
            coords : (N, 2), optional
                Differentiable coordinates used by pointwise field predictions
                (not a separate detached copy). Required for equilibrium and
                compatibility when active. No nonlocal/batch-coupled fields.
                Loss weights must account for residual units.
            boundary_mask : (N,), optional
                Boolean mask for boundary nodes.
            target_bc : (N, 2), optional
                Target boundary displacements.

            Returns
            -------
            dict
                Loss components and total.
            """
            losses = {}
            fields = {"displacement": 2, "stress": 3, "strain": 3}
            n = None
            total = None
            for name, width in fields.items():
                if name in predictions:
                    value = predictions[name]
                    self._field(value, width, name, n)
                    n = len(value)
                    if total is None: total = value.new_zeros(())
            if total is None:
                raise ValueError("physics loss needs a supported 2-D field")
            if (boundary_mask is None) != (target_bc is None):
                raise ValueError("boundary_mask and target_bc must be supplied together")

            if "stress" in predictions and "strain" in predictions:
                losses["constitutive"] = self.constitutive_loss(predictions["stress"], predictions["strain"])
                total = total + self.lambda_const * losses["constitutive"]
                losses["energy"] = self.energy_loss(predictions["stress"], predictions["strain"]).detach()

            if "displacement" in predictions and "strain" in predictions:
                if coords is None:
                    if self.lambda_const:
                        raise ValueError("strain/displacement compatibility requires spatial coordinates")
                elif self.lambda_const:
                    self._field(coords, 2, "coords", n)
                    dx, dy = [self._pointwise_gradient(predictions["displacement"][:, i], coords)
                              for i in range(2)]
                    derived = torch.stack((dx[:,0],dy[:,1],.5*(dx[:,1]+dy[:,0])),dim=1)
                    losses["compatibility"] = F.mse_loss(predictions["strain"], derived)
                    total = total + self.lambda_const * losses["compatibility"]

            if "stress" in predictions and self.lambda_eq:
                if coords is None:
                    raise ValueError("stress equilibrium requires spatial coordinates")
                self._field(coords, 2, "coords", n)
                losses["equilibrium"] = self.equilibrium_loss(predictions["stress"], coords)
                total = total + self.lambda_eq * losses["equilibrium"]

            if boundary_mask is not None:
                if "displacement" not in predictions:
                    raise ValueError("boundary loss requires predicted displacement")
                losses["boundary"] = self.boundary_loss(predictions["displacement"],target_bc,boundary_mask)
                total = total + self.lambda_bc * losses["boundary"]

            losses["total_physics"] = total
            return losses


    class PINNModel(nn.Module):
        """Physics-Informed Neural Network wrapper.

        Wraps a base model and adds physics-constrained output heads.

        Parameters
        ----------
        base_model : nn.Module
            Base neural network (e.g., FiberMLP, FiberResNet).
        physics_loss : PhysicsLoss
            Physics loss configuration.
        output_mode : str
            "field": Predict displacement + stress + strain fields
            "scalar": Predict scalar properties with physics regularization
        n_spatial_dims : int
            Number of spatial dimensions (2 or 3).

        Examples
        --------
        >>> base = FiberMLP(n_features=22, n_outputs=64)  # 20 features + 2 coords → 64 hidden
        >>> pinn = PINNModel(base, PhysicsLoss(lambda_eq=1.0))
        >>> # Input: [features, x, y]
        >>> out = pinn(torch.randn(32, 22))
        >>> # out = {"displacement": (32, 2), "stress": (32, 3), "strain": (32, 3)}
        """

        def __init__(
            self,
            base_model: nn.Module,
            physics_loss: Optional[PhysicsLoss] = None,
            output_mode: str = "field",
            n_spatial_dims: int = 2,
        ):
            _require_torch()
            super().__init__()

            self.base_model = base_model
            self.physics_loss = physics_loss or PhysicsLoss()
            self.output_mode = output_mode
            self.n_spatial_dims = n_spatial_dims

            # Determine base model output dimension
            base_out = self._infer_output_dim(base_model)

            if output_mode == "field":
                # Displacement (2 or 3) + Stress (3 or 6) + Strain (3 or 6)
                n_disp = n_spatial_dims
                n_stress = 3 if n_spatial_dims == 2 else 6
                n_strain = 3 if n_spatial_dims == 2 else 6

                self.disp_head = nn.Sequential(
                    nn.Linear(base_out, 32), nn.ReLU(),
                    nn.Linear(32, n_disp),
                )
                self.stress_head = nn.Sequential(
                    nn.Linear(base_out, 32), nn.ReLU(),
                    nn.Linear(32, n_stress),
                )
                self.strain_head = nn.Sequential(
                    nn.Linear(base_out, 32), nn.ReLU(),
                    nn.Linear(32, n_strain),
                )
            else:
                self.scalar_head = nn.Linear(base_out, 1)

        def _infer_output_dim(self, model):
            """Infer output dimension of base model."""
            if hasattr(model, "n_outputs"):
                # Check if it's actually the last hidden dim
                # For FiberMLP, n_outputs is the final layer output
                return model.n_outputs
            # Try a forward pass
            try:
                dummy = torch.randn(1, model.n_features if hasattr(model, "n_features") else 10)
                out = model(dummy)
                return out.shape[-1]
            except Exception:
                return 64

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            """Forward pass.

            Parameters
            ----------
            x : (batch, n_features)
                Input features (may include spatial coords as last columns).

            Returns
            -------
            dict with keys based on output_mode.
            """
            h = self.base_model(x)

            if self.output_mode == "field":
                return {
                    "displacement": self.disp_head(h),
                    "stress": self.stress_head(h),
                    "strain": self.strain_head(h),
                }
            else:
                return {"prediction": self.scalar_head(h)}

        def compute_loss(
            self,
            x: torch.Tensor,
            y: torch.Tensor,
            coords: Optional[torch.Tensor] = None,
            boundary_mask: Optional[torch.Tensor] = None,
            target_bc: Optional[torch.Tensor] = None,
            data_weight: float = 1.0,
        ) -> Dict[str, torch.Tensor]:
            """Compute combined data + physics loss.

            Parameters
            ----------
            x : input features
            y : target values
            coords : spatial coordinates in final two input columns (2-D
                pointwise fields only). Without coordinates and boundaries
                this method is explicitly a supervised-only displacement fit.
            boundary_mask : boundary node mask
            target_bc : target boundary values
            data_weight : weight for data loss vs physics loss

            Returns
            -------
            dict of loss components
            """
            physics_requested = coords is not None or boundary_mask is not None or target_bc is not None
            if physics_requested:
                if self.output_mode != "field" or self.n_spatial_dims != 2:
                    raise ValueError("physics training supports only 2-D field outputs")
                if coords is not None:
                    self.physics_loss._field(coords, 2, "coords", len(x))
                    if (x.ndim != 2 or x.shape[1] < 2 or coords.dtype != x.dtype
                            or coords.device != x.device or not torch.equal(x[:,-2:], coords)):
                        raise ValueError("coords must equal the final two input feature columns")
                    # The actual forward input depends on the same tensor
                    # with respect to which the spatial residual is evaluated.
                    if not coords.requires_grad:
                        coords = coords.detach().requires_grad_(True)
                    x = torch.cat((x[:,:-2], coords),dim=1)
                # BatchNorm training statistics couple distinct spatial
                # points; freeze these and dropout for a pointwise field
                # during physics evaluation, while retaining parameter gradients.
                changed = []
                for layer in self.modules():
                    if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                        if not layer.track_running_stats:
                            raise ValueError("physics fields require pointwise BatchNorm evaluation")
                        changed.append((layer,layer.training))
                    elif isinstance(layer, nn.modules.dropout._DropoutNd):
                        changed.append((layer,layer.training))
                try:
                    for layer,_ in changed: layer.eval()
                    predictions = self.forward(x)
                finally:
                    for layer,training in changed: layer.train(training)
            else:
                # No physics input means an explicitly supervised-only loss.
                predictions = self.forward(x)
            losses = {}

            # Data loss
            key = "displacement" if self.output_mode == "field" else "prediction"
            if predictions[key].shape != y.shape:
                raise ValueError("PINN prediction and target shapes must match")
            if self.output_mode == "field":
                data_loss = F.mse_loss(predictions["displacement"], y)
            else:
                data_loss = F.mse_loss(predictions["prediction"], y)
            losses["data"] = data_loss

            # Physics loss
            if physics_requested:
                physics_losses = self.physics_loss(
                    predictions, coords, boundary_mask, target_bc,
                )
                losses.update(physics_losses)
                total = data_weight * data_loss + physics_losses["total_physics"]
            else:
                total = data_weight * data_loss

            losses["total"] = total
            return losses


    def train_pinn(
        model: PINNModel,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        coords: Optional[np.ndarray] = None,
        boundary_mask: Optional[np.ndarray] = None,
        target_bc: Optional[np.ndarray] = None,
        epochs: int = 100,
        lr: float = 1e-3,
        batch_size: int = 64,
        data_weight: float = 1.0,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """Train PINN with physics-informed loss.

        Parameters
        ----------
        model : PINNModel
            Physics-informed model.
        X_train, y_train : array-like
            Training data.
        X_val, y_val : array-like, optional
            Validation data.
        coords : array-like, optional
            Spatial coordinates for physics loss.
        boundary_mask : array-like, optional
            Boolean boundary mask.
        target_bc : array-like, optional
            Boundary condition values.
        epochs : int
            Training epochs.
        lr : float
            Learning rate.
        batch_size : int
            Batch size.
        data_weight : float
            Weight for data loss.

        Returns
        -------
        dict
            Training history.
        """
        from fibernet.ml.training import TrainingHistory

        if boundary_mask is not None and np.asarray(boundary_mask).dtype != np.bool_:
            raise ValueError("boundary mask must contain boolean values")
        if (boundary_mask is None) != (target_bc is None):
            raise ValueError("boundary_mask and target_bc must be supplied together")
        X_t = torch.tensor(X_train, dtype=torch.float32)
        y_t = torch.tensor(y_train, dtype=torch.float32)
        coords_t = torch.tensor(coords, dtype=torch.float32, requires_grad=True) if coords is not None else None
        bc_mask_t = torch.tensor(boundary_mask, dtype=torch.bool) if boundary_mask is not None else None
        target_bc_t = torch.tensor(target_bc, dtype=torch.float32) if target_bc is not None else None

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        history = TrainingHistory()

        n = len(X_t)
        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(n)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                idx = perm[start:end]

                xb = X_t[idx]
                yb = y_t[idx]
                cb = coords_t[idx] if coords_t is not None else None
                bm = bc_mask_t[idx] if bc_mask_t is not None else None
                tb = target_bc_t[idx] if target_bc_t is not None else None

                optimizer.zero_grad()
                losses = model.compute_loss(xb, yb, cb, bm, tb, data_weight)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += losses["total"].item()
                n_batches += 1

            scheduler.step()
            epoch_loss /= max(n_batches, 1)

            # Validation
            val_loss = None
            if X_val is not None and y_val is not None:
                model.eval()
                with torch.no_grad():
                    X_v = torch.tensor(X_val, dtype=torch.float32)
                    y_v = torch.tensor(y_val, dtype=torch.float32)
                    pred = model(X_v)
                    if model.output_mode == "field":
                        val_loss = F.mse_loss(pred["displacement"], y_v).item()
                    else:
                        val_loss = F.mse_loss(pred["prediction"], y_v).item()

            history.update(epoch, epoch_loss, val_loss,
                          lr=optimizer.param_groups[0]["lr"])

            if verbose and (epoch % max(epochs // 10, 1) == 0 or epoch == epochs - 1):
                val_str = f" | val={val_loss:.4f}" if val_loss else ""
                print(f"Epoch {epoch:3d} | loss={epoch_loss:.4f}{val_str}")

        return {"history": history, "final_loss": epoch_loss}


    def generate_collocation_points(
        n_points: int,
        bounds: Tuple[Tuple[float, float], ...],
        seed: int = 42,
    ) -> np.ndarray:
        """Generate collocation points for PINN physics loss.

        Parameters
        ----------
        n_points : int
            Number of points.
        bounds : tuple of (min, max) per dimension
            Domain bounds, e.g., ((0, 10), (0, 10)).
        seed : int
            Random seed.

        Returns
        -------
        (n_points, n_dims) array
        """
        rng = np.random.RandomState(seed)
        n_dims = len(bounds)
        points = np.zeros((n_points, n_dims))
        for d in range(n_dims):
            lo, hi = bounds[d]
            points[:, d] = rng.uniform(lo, hi, n_points)
        return points

else:
    class PhysicsLoss:
        def __init__(self, *a, **kw):
            _require_torch()

    class PINNModel:
        def __init__(self, *a, **kw):
            _require_torch()

    def train_pinn(*a, **kw):
        _require_torch()

    def generate_collocation_points(*a, **kw):
        _require_torch()
