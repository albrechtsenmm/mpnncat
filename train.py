import os
import json
from typing import List, Tuple, Sequence, Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

import matplotlib.pyplot as plt


# ============================================================================
# SECTION 1: ATOMIC FEATURE ENGINEERING
# ============================================================================
class AtomFeaturizer:
    """
    4-D feature vector per atom:
      1) electronegativity / 4.0
      2) covalent radius / 2.1
      3) atomic number / 36.0
      4) degree (num bonds) / 6.0
    """

    def __init__(self):
        self.atomic_nums = {
            'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8,
            'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15,
            'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22,
            'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29,
            'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
            'UNK': 0
        }

        self.electronegativity = {
            'H': 2.20, 'He': 0.0, 'Li': 0.98, 'Be': 1.57, 'B': 2.04, 'C': 2.55,
            'N': 3.04, 'O': 3.44, 'F': 3.98, 'Ne': 0.0, 'Na': 0.93, 'Mg': 1.31,
            'Al': 1.61, 'Si': 1.90, 'P': 2.19, 'S': 2.58, 'Cl': 3.16, 'Ar': 0.0,
            'K': 0.82, 'Ca': 1.00, 'Sc': 1.36, 'Ti': 1.54, 'V': 1.63, 'Cr': 1.66,
            'Mn': 1.55, 'Fe': 1.83, 'Co': 1.88, 'Ni': 1.91, 'Cu': 1.90, 'Zn': 1.65,
            'Ga': 1.81, 'Ge': 2.01, 'As': 2.18, 'Se': 2.55, 'Br': 2.96, 'Kr': 3.00,
            'UNK': 0.0
        }

        self.covalent_radius = {
            'H': 0.31, 'He': 0.28, 'Li': 1.28, 'Be': 0.96, 'B': 0.84, 'C': 0.73,
            'N': 0.71, 'O': 0.66, 'F': 0.57, 'Ne': 0.58, 'Na': 1.66, 'Mg': 1.41,
            'Al': 1.21, 'Si': 1.11, 'P': 1.07, 'S': 1.05, 'Cl': 1.02, 'Ar': 1.06,
            'K': 2.03, 'Ca': 1.76, 'Sc': 1.70, 'Ti': 1.60, 'V': 1.53, 'Cr': 1.39,
            'Mn': 1.50, 'Fe': 1.42, 'Co': 1.38, 'Ni': 1.24, 'Cu': 1.32, 'Zn': 1.22,
            'Ga': 1.22, 'Ge': 1.20, 'As': 1.19, 'Se': 1.20, 'Br': 1.20, 'Kr': 1.16,
            'UNK': 0.0
        }

        self.feature_dim = 4

    def featurize_atom(self, atom_symbol: str, num_bonds: int = 0) -> torch.Tensor:
        a = atom_symbol.strip()
        if a not in self.atomic_nums:
            a = 'UNK'
        Z = self.atomic_nums[a]
        en = self.electronegativity[a]
        cr = self.covalent_radius[a]

        feats = [
            en / 4.0,
            cr / 2.1,
            Z / 36.0,
            (num_bonds or 0) / 6.0,
        ]
        return torch.tensor(feats, dtype=torch.float32)

    def featurize_atoms_from_graph(self, atom_symbols: list, adjacency_matrix: torch.Tensor) -> torch.Tensor:
        feats = []
        for i, sym in enumerate(atom_symbols):
            deg = int(adjacency_matrix[i].sum().item())
            feats.append(self.featurize_atom(sym, num_bonds=deg))
        return torch.stack(feats)


# ============================================================================
# SECTION 2: DATASET + COLLATE
# ============================================================================
class MolecularGraphDataset(Dataset):
    def __init__(self,
                 adjacency_matrices: List[np.ndarray],
                 atom_labels: List[List[str]],
                 eq_targets: List[float],
                 ax_targets: List[float],
                 featurizer: AtomFeaturizer,
                 target_type: str = 'both'):
        self.adjacency_matrices = adjacency_matrices
        self.atom_labels = atom_labels
        self.eq_targets = eq_targets
        self.ax_targets = ax_targets
        self.featurizer = featurizer
        self.target_type = target_type

        assert len(adjacency_matrices) == len(atom_labels) == len(eq_targets) == len(ax_targets)

        self.output_dim = 2 if target_type == 'both' else 1

        print(f"Dataset initialized with {len(self)} molecules")
        print(f"Max graph size: {max(adj.shape[0] for adj in adjacency_matrices)}")
        print(f"Feature dimension: {featurizer.feature_dim}")
        print(f"Target type: {target_type}")
        print(f"Output dimension: {self.output_dim}")

    def __len__(self): return len(self.adjacency_matrices)

    def __getitem__(self, idx):
        adj = torch.tensor(self.adjacency_matrices[idx], dtype=torch.float32)
        atoms = self.atom_labels[idx]

        if self.target_type == 'eq':
            target = torch.tensor(self.eq_targets[idx], dtype=torch.float32)
        elif self.target_type == 'ax':
            target = torch.tensor(self.ax_targets[idx], dtype=torch.float32)
        else:
            target = torch.tensor([self.eq_targets[idx], self.ax_targets[idx]], dtype=torch.float32)

        node_features = []
        for i, atom in enumerate(atoms):
            deg = int(adj[i].sum().item())
            node_features.append(self.featurizer.featurize_atom(atom, deg))
        node_features = torch.stack(node_features)

        return {
            'node_features': node_features,           # (N, 4)
            'adjacency_matrix': adj,                  # (N, N)
            'target': target,                         # (2,) or scalar
            'num_nodes': len(atoms)
        }


def collate_molecular_graphs(batch):
    max_nodes = max(item['num_nodes'] for item in batch)
    B = len(batch)
    D = batch[0]['node_features'].shape[1]

    X = torch.zeros(B, max_nodes, D)
    A = torch.zeros(B, max_nodes, max_nodes)
    y = torch.stack([item['target'] for item in batch])
    Ns = torch.tensor([item['num_nodes'] for item in batch])

    for i, item in enumerate(batch):
        n = item['num_nodes']
        X[i, :n] = item['node_features']
        A[i, :n, :n] = item['adjacency_matrix']
    return {'node_features': X, 'adjacency_matrix': A, 'target': y, 'num_nodes': Ns}


# ============================================================================
# SECTION 2.1: SIZE-AWARE BATCH SAMPLER
# ============================================================================
class BucketBatchSampler(Sampler[List[int]]):
    def __init__(self, sizes: Sequence[int], base_batch_size: int = 32, anchor: int = 128, drop_last: bool = False):
        self.sizes = np.asarray(list(sizes))
        self.base_bs = int(max(1, base_batch_size))
        self.anchor = max(1, int(anchor))
        self.drop_last = drop_last
        self._order = np.argsort(self.sizes) 

    def __iter__(self) -> Iterator[List[int]]:
        idx = self._order.copy()
        # block shuffle to keep similar sizes together but randomize epoch-to-epoch
        block = 64
        blocks = [idx[i*block:(i+1)*block] for i in range(int(np.ceil(len(idx)/block)))]
        rng = np.random.default_rng()
        rng.shuffle(blocks)
        idx = np.concatenate(blocks)

        batch, cur_max = [], 0
        for i in idx:
            n = int(self.sizes[i])
            cur_max = max(cur_max, n)
            shrink = max(1, cur_max // self.anchor)
            eff_bs = max(1, self.base_bs // shrink)
            batch.append(int(i))
            if len(batch) >= eff_bs:
                yield batch
                batch, cur_max = [], 0
        if batch and not self.drop_last:
            yield batch

    def __len__(self): 
        return len(self.sizes)


# ============================================================================
# SECTION 3: MPNN ARCHITECTURE 
# ============================================================================
class UndirectedMessagePassingLayer(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, message_dim: int):
        super().__init__()
        self.message_dim = message_dim
        self.message_net = nn.Sequential(
            nn.Linear(node_dim + edge_dim, message_dim),
            nn.ReLU(),
            nn.Linear(message_dim, message_dim),
            nn.ReLU()
        )
        self.update_net = nn.Sequential(
            nn.Linear(node_dim + message_dim, node_dim),
            nn.ReLU(),
            nn.Linear(node_dim, node_dim)
        )
        self.layer_norm = nn.LayerNorm(node_dim)

    def forward(self, node_features, edge_features, adjacency_matrix):
        B, N, D = node_features.shape
        A = (adjacency_matrix + adjacency_matrix.transpose(-2, -1)).clamp(0, 1)
        neighbors = node_features.unsqueeze(1).expand(-1, N, -1, -1)       # (B, N, N, D)
        msg_in = torch.cat([neighbors, edge_features], dim=-1)             # (B, N, N, D+E)
        messages = self.message_net(msg_in)                                # (B, N, N, M)
        messages = messages * A.unsqueeze(-1)
        agg = messages.sum(dim=2)                                          # (B, N, M)
        upd_in = torch.cat([node_features, agg], dim=-1)
        out = self.update_net(upd_in)
        return self.layer_norm(out + node_features)


class EdgeFeatureGenerator(nn.Module):
    def __init__(self, edge_dim: int):
        super().__init__()
        self.edge_net = nn.Sequential(
            nn.Linear(1, edge_dim),
            nn.ReLU(),
            nn.Linear(edge_dim, edge_dim)
        )

    def forward(self, adjacency_matrix):
        return self.edge_net(adjacency_matrix.unsqueeze(-1))  # (B, N, N, E)


class GraphReadoutLayer(nn.Module):
    def __init__(self, node_dim: int, readout_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(node_dim, readout_dim),
            nn.Tanh(),
            nn.Linear(readout_dim, 1)
        )
        self.proj = nn.Linear(node_dim, readout_dim)

    def forward(self, node_features, num_nodes):
        B, N, D = node_features.shape
        attn = torch.softmax(self.attn(node_features), dim=1)               # (B, N, 1)
        mask = (torch.arange(N, device=node_features.device).expand(B, -1)
                < num_nodes.to(node_features.device).unsqueeze(1)).float().unsqueeze(-1)
        attn = attn * mask
        attn = attn / (attn.sum(dim=1, keepdim=True) + 1e-8)
        return (self.proj(node_features) * attn).sum(dim=1)                 # (B, R)


class MPNN(nn.Module):
    def __init__(self, node_dim=4, edge_dim=16, message_dim=64, readout_dim=128, output_dim=2, num_layers=3, dropout=0.1):
        super().__init__()
        self.edge_generator = EdgeFeatureGenerator(edge_dim)
        self.mp_layers = nn.ModuleList([UndirectedMessagePassingLayer(node_dim, edge_dim, message_dim)
                                        for _ in range(num_layers)])
        self.readout = GraphReadoutLayer(node_dim, readout_dim)
        self.predictor = nn.Sequential(
            nn.Linear(readout_dim, readout_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(readout_dim // 2, readout_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(readout_dim // 4, output_dim),
        )
        print("MPNN Model Architecture:")
        print(f"Node dim: {node_dim}\nEdge dim: {edge_dim}\nMessage dim: {message_dim}\nReadout dim: {readout_dim}")
        print(f"Number of MP layers: {num_layers}")
        print(f"Parameters: {sum(p.numel() for p in self.parameters()):,}")

    def forward(self, node_features, adjacency_matrix, num_nodes):
        E = self.edge_generator(adjacency_matrix)
        x = node_features
        for layer in self.mp_layers:
            x = layer(x, E, adjacency_matrix)
        g = self.readout(x, num_nodes)
        return self.predictor(g)


# ============================================================================
# SECTION 4: TRAINER 
# ============================================================================
class ModelTrainer:
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses, self.val_losses = [], []
        self.best_val_loss = float('inf')
        self.best_model_state = None

    def train_epoch(self, loader, optim_, crit):
        self.model.train()
        total, n = 0.0, 0
        for batch in loader:
            X = batch['node_features'].to(self.device, non_blocking=True)
            A = batch['adjacency_matrix'].to(self.device, non_blocking=True)
            y = batch['target'].to(self.device, non_blocking=True)
            N = batch['num_nodes'].to(self.device, non_blocking=True)

            optim_.zero_grad(set_to_none=True)
            preds = self.model(X, A, N)

            if preds.shape[-1] == 1 and y.ndim == 1:
                loss = crit(preds.squeeze(-1), y)
            elif preds.shape[-1] == 1 and y.ndim == 2 and y.shape[-1] == 1:
                loss = crit(preds, y)
            else:
                loss = crit(preds, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optim_.step()

            total += float(loss.detach().cpu()); n += 1
        return total / max(1, n)

    @torch.no_grad()
    def validate(self, loader, crit):
        self.model.eval()
        total, n = 0.0, 0
        preds_all, targs_all = [], []
        for batch in loader:
            X = batch['node_features'].to(self.device, non_blocking=True)
            A = batch['adjacency_matrix'].to(self.device, non_blocking=True)
            y = batch['target'].to(self.device, non_blocking=True)
            N = batch['num_nodes'].to(self.device, non_blocking=True)

            preds = self.model(X, A, N)

            if preds.shape[-1] == 1 and y.ndim == 1:
                loss = crit(preds.squeeze(-1), y)
                p_np, y_np = preds.squeeze(-1).cpu().numpy(), y.cpu().numpy()
            elif preds.shape[-1] == 1 and y.ndim == 2 and y.shape[-1] == 1:
                loss = crit(preds, y)
                p_np, y_np = preds.squeeze(-1).cpu().numpy(), y.squeeze(-1).cpu().numpy()
            else:
                loss = crit(preds, y)
                p_np, y_np = preds.cpu().numpy(), y.cpu().numpy()

            total += float(loss.detach().cpu()); n += 1
            preds_all.append(p_np); targs_all.append(y_np)
        avg = total / max(1, n)
        P = np.concatenate(preds_all) if preds_all else np.array([])
        T = np.concatenate(targs_all) if preds_all else np.array([])
        return avg, P, T

    def train(self, train_loader, val_loader, epochs, lr=1e-3):
        optim_ = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        crit = nn.MSELoss()
        sched = optim.lr_scheduler.ReduceLROnPlateau(optim_, patience=10, factor=0.5)

        print(f"Starting training for {epochs} epochs...")
        print(f"Learning rate: {lr} | Device: {self.device}")
        os.makedirs("checkpoints", exist_ok=True)

        for e in range(epochs):
            tr = self.train_epoch(train_loader, optim_, crit)
            self.train_losses.append(tr)
            vl, vp, vt = self.validate(val_loader, crit)
            self.val_losses.append(vl)
            sched.step(vl)

            if vl < self.best_val_loss:
                self.best_val_loss = vl
                self.best_model_state = self.model.state_dict()
                torch.save(self.model.state_dict(), "checkpoints/best_weights.pth")
                torch.save({
                    "epoch": e+1,
                    "model_state": self.model.state_dict(),
                    "optimizer_state": optim_.state_dict(),
                    "scheduler_state": sched.state_dict(),
                    "best_val_loss": self.best_val_loss,
                    "hyperparams": {"learning_rate": lr}
                }, "checkpoints/best.ckpt")

            if vp.size and vt.size:
                try:
                    mae = mean_absolute_error(vt, vp)
                    r2 = r2_score(vt, vp)
                except Exception:
                    mae, r2 = float('nan'), float('nan')
            else:
                mae, r2 = float('nan'), float('nan')

            print(f"Epoch {e+1:3d}/{epochs} | Train Loss: {tr:.6f} | Val Loss: {vl:.6f} | Val MAE: {mae:.6f} | Val R²: {r2:.6f}")

        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print(f"Training completed. Best validation loss: {self.best_val_loss:.6f}")

    def plot_training_curves(self, outpath='training_curves.pdf'):
        plt.figure(figsize=(10,5))
        epochs = range(1, len(self.train_losses)+1)
        plt.plot(epochs, self.train_losses, label='Training Loss')
        plt.plot(epochs, self.val_losses, label='Validation Loss')
        plt.xlabel('Epoch'); plt.ylabel('MSE Loss'); plt.title('Training and Validation Loss')
        plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig(outpath)
        print(f"Saved training curves to {outpath}")


# ============================================================================
# SECTION 5: JSON LOADER
# ============================================================================
def load_molecular_data_from_json(json_file_path: str, loaded_already: bool = False
                                  ) -> Tuple[List[np.ndarray], List[List[str]], List[float], List[float]]:
    print(f"Loading molecular data from: {json_file_path}")
    if loaded_already:
        data = json_file_path
    else:
        with open(json_file_path, 'r') as f:
            data = json.load(f)

    if isinstance(data, dict) and "graph" in data:
        molecules = [data]
    elif isinstance(data, list):
        molecules = data
    else:
        raise ValueError("JSON format not recognized.")

    print(f"Processing {len(molecules)} molecules...")
    A_list, atoms_list, eq_t, ax_t = [], [], [], []
    for i, mol in enumerate(molecules):
        try:
            A_list.append(np.array(mol["graph"]))
            atoms_list.append(mol["atoms"])
            eq_list = mol["eq_BL"]; ax_list = mol["ax_BL"]
            eq_t.append(float(np.mean(eq_list)) if eq_list else 0.0)
            ax_t.append(float(np.mean(ax_list)) if ax_list else 0.0)
            if len(eq_list) != 4: print(f"Molecule {i}: eq_BL has {len(eq_list)} values (expected 4)")
            if len(ax_list) != 2: print(f"Molecule {i}: ax_BL has {len(ax_list)} values (expected 2)")
        except KeyError as e:
            print(f"Error processing molecule {i}: Missing key {e}")
        except Exception as e:
            print(f"Error processing molecule {i}: {e}")

    print(f"Successfully loaded {len(A_list)} molecules")
    if A_list:
        print(f"Graph sizes (first 3): {[a.shape for a in A_list[:3]]}")
        print(f"Sample atoms (first 2): {atoms_list[:2]}")
        print(f"Eq BL range: {np.min(eq_t):.3f} - {np.max(eq_t):.3f}")
        print(f"Ax BL range: {np.min(ax_t):.3f} - {np.max(ax_t):.3f}")
    return A_list, atoms_list, eq_t, ax_t





# ============================================================================
# SECTION 7: TRAINING WORKFLOW (SAVES COMPATIBLE ARTIFACTS)
# ============================================================================
def train_bond_length_mpnn(json_file_path,
                           target_type='both',
                           test_size=0.2,
                           val_size=0.15,
                           base_batch_size=32,
                           num_epochs=200,
                           learning_rate=1e-4,
                           anchor_nodes=128,
                           weights_out="/content/model_weights.pth",
                           preds_out="/results/test_predictions.npz"):
    """
    Trains the model and saves:
      - model weights to `weights_out` (PyTorch state_dict)
      - test predictions to `preds_out` with npz keys: 'preds', 'targets'
    """
    print("Starting Training Workflow")
    print("=" * 60)

    # 1) Load
    print("1: Loading data from JSON file...")
    A, atoms, eq_t, ax_t = load_molecular_data_from_json(json_file_path)

    # 2) Featurizer (4 features)
    print("2: Initializing atom featurizer...")
    featurizer = AtomFeaturizer()  # feature_dim = 4

    # 3) Split
    print("3: Splitting data...")
    A_trv, A_te, atoms_trv, atoms_te, eq_trv, eq_te, ax_trv, ax_te = train_test_split(
        A, atoms, eq_t, ax_t, test_size=test_size, random_state=42, shuffle=True
    )
    A_tr, A_va, atoms_tr, atoms_va, eq_tr, eq_va, ax_tr, ax_va = train_test_split(
        A_trv, atoms_trv, eq_trv, ax_trv, test_size=val_size/(1-test_size), random_state=42, shuffle=True
    )

    print(f"Training set: {len(A_tr)} | Validation set: {len(A_va)} | Test set: {len(A_te)}")
    print(f" Predicting: {target_type} bond lengths")

    # 4) Datasets
    print("4: Creating datasets...")
    ds_tr = MolecularGraphDataset(A_tr, atoms_tr, eq_tr, ax_tr, featurizer, target_type=target_type)
    ds_va = MolecularGraphDataset(A_va, atoms_va, eq_va, ax_va, featurizer, target_type=target_type)
    ds_te = MolecularGraphDataset(A_te, atoms_te, eq_te, ax_te, featurizer, target_type=target_type)

    # 5) Loaders (size-aware)
    print("5: Creating data loaders (bucketed by graph size)...")
    sizes_tr = [a.shape[0] for a in A_tr]
    sizes_va = [a.shape[0] for a in A_va]
    sizes_te = [a.shape[0] for a in A_te]
    bs_tr = BucketBatchSampler(sizes_tr, base_batch_size=base_batch_size, anchor=anchor_nodes)
    bs_va = BucketBatchSampler(sizes_va, base_batch_size=base_batch_size, anchor=anchor_nodes)
    bs_te = BucketBatchSampler(sizes_te, base_batch_size=base_batch_size, anchor=anchor_nodes)

    dl_tr = DataLoader(ds_tr, batch_sampler=bs_tr, pin_memory=True, collate_fn=collate_molecular_graphs)
    dl_va = DataLoader(ds_va, batch_sampler=bs_va, pin_memory=True, collate_fn=collate_molecular_graphs)
    dl_te = DataLoader(ds_te, batch_sampler=bs_te, pin_memory=True, collate_fn=collate_molecular_graphs)

    # 6) Model
    print("6: Initializing MPNN model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dim = 2 if target_type == 'both' else 1
    model = MPNN(node_dim=featurizer.feature_dim, edge_dim=16, message_dim=64, readout_dim=128,
                 output_dim=output_dim, num_layers=3, dropout=0.1).to(device)

    # 7) Train
    print("7: Training model...")
    trainer = ModelTrainer(model, device=device)
    trainer.train(dl_tr, dl_va, num_epochs, learning_rate)

    # 8) Plot
    print("8: Plotting training curves...")
    trainer.plot_training_curves(outpath='training_curves.pdf')

    # 9) Test eval
    print("9: Evaluating on test set...")
    test_loss, test_preds, test_targets = trainer.validate(dl_te, nn.MSELoss())

    # 10) Save artifacts (compat with your downstream code)
    print("10: Saving artifacts for downstream code...")
    for d in [os.path.dirname(weights_out), os.path.dirname(preds_out)]:
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)

    torch.save(model.state_dict(), weights_out)
    np.savez(preds_out, preds=test_preds, targets=test_targets)
    print(f"Saved model weights to: {weights_out}")
    print(f"Saved test predictions to: {preds_out}")

    # Also keep local copies
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/best_weights.pth")
    np.savez("results_test_predictions.npz", preds=test_preds, targets=test_targets)

    if target_type == 'both' and test_preds.size and test_targets.size:
        eq_p, ax_p = test_preds[:,0], test_preds[:,1]
        eq_tgt, ax_tgt = test_targets[:,0], test_targets[:,1]
        print("\n Test Set Performance:")
        print(f"   Equatorial - MAE: {mean_absolute_error(eq_tgt, eq_p):.4f}, "
              f"RMSE: {np.sqrt(mean_squared_error(eq_tgt, eq_p)):.4f}, "
              f"R²: {r2_score(eq_tgt, eq_p):.4f}")
        print(f"   Axial      - MAE: {mean_absolute_error(ax_tgt, ax_p):.4f}, "
              f"RMSE: {np.sqrt(mean_squared_error(ax_tgt, ax_p)):.4f}, "
              f"R²: {r2_score(ax_tgt, ax_p):.4f}")

    return model, {'test_loss': float(test_loss)}



# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    train_bond_length_mpnn(
        json_file_path="data/compressed_graph_data.json",
        target_type="both",
        test_size=0.2,
        val_size=0.15,
        base_batch_size=32,
        num_epochs=200,
        learning_rate=1e-4,
        anchor_nodes=128,
        weights_out="model_results/model_weights.pth",
        preds_out="model_results/test_predictions.npz",
    )
