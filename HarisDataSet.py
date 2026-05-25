# ============================================================
# HARIS Dataset Generator — Kaggle Compatible Version
# Paper:
# "Hybrid Active-Passive RIS Channel Estimation for 6G:
#  A Low-Overhead Two-Phase Approach"

# OUTPUT:
# /kaggle/working/HARIS_Dataset/haris_dataset.h5
# ============================================================

# ============================================================
# Cell 1: Imports & Storage Setup
# ============================================================

import numpy as np
import h5py
import os
import time

# Kaggle working directory
BASE_DIR = "/kaggle/working/HARIS_Dataset"
os.makedirs(BASE_DIR, exist_ok=True)

SAVE_PATH = os.path.join(BASE_DIR, "haris_dataset.h5")

print("=" * 60)
print("HARIS Dataset Generator (Kaggle Version)")
print(f"Dataset will be saved to:\n{SAVE_PATH}")
print("=" * 60)

# ============================================================
# Cell 2: System Parameters
# ============================================================

class P:
    M = 32                 # BS antennas
    N = 64                 # RIS elements
    Na = 8                 # Active RIS elements
    Np = 56                # Passive RIS elements

    Ppilot = 16            # Pilot frames
    K = 3                  # Sparse paths

    fc = 28e9              # 28 GHz carrier
    d = 0.5                # λ/2 spacing

    snr_min = -10.0
    snr_max = 25.0

    N_train = 8000
    N_val = 1000
    N_test = 1000
    N_total = 10000

    active_idx = np.arange(8)
    passive_idx = np.arange(8, 64)

    v_kmh = 30.0
    coh_T = 50

    doppler_max = (v_kmh / 3.6) * (fc / 3e8)

# ============================================================
# Cell 3: Channel Functions
# ============================================================

def steering(N, theta):
    return np.exp(
        1j * np.pi * np.sin(theta) * np.arange(N)
    ) / np.sqrt(N)

def gen_G(rng):
    """
    BS → RIS channel (N × M)
    Saleh-Valenzuela mmWave channel
    """

    G = np.zeros((P.N, P.M), dtype=complex)

    pl = 10 ** (-80 / 20)
    Krice = 5.0

    # LOS component
    aod = rng.uniform(-np.pi/6, np.pi/6)
    aoa = rng.uniform(-np.pi/6, np.pi/6)

    G += (
        np.sqrt(Krice / (Krice + 1))
        * pl
        * np.outer(
            steering(P.N, aoa),
            steering(P.M, aod).conj()
        )
    )

    # NLOS sparse paths
    for _ in range(P.K - 1):

        g = (
            rng.standard_normal()
            + 1j * rng.standard_normal()
        ) / np.sqrt(2)

        G += (
            np.sqrt(1 / (Krice + 1))
            / np.sqrt(P.K - 1)
            * pl
            * g
            * np.outer(
                steering(
                    P.N,
                    rng.uniform(-np.pi/3, np.pi/3)
                ),
                steering(
                    P.M,
                    rng.uniform(-np.pi/3, np.pi/3)
                ).conj()
            )
        )

    return G

def gen_hr(rng):
    """
    RIS → User channel
    Sparse NLOS model
    """

    h = np.zeros(P.N, dtype=complex)

    pl = 10 ** (-90 / 20)

    for _ in range(P.K):

        g = (
            rng.standard_normal()
            + 1j * rng.standard_normal()
        ) / np.sqrt(2)

        h += (
            pl
            * g
            * steering(
                P.N,
                rng.uniform(-np.pi/3, np.pi/3)
            )
        )

    return h

def add_doppler(h, slot, rng):

    phase = (
        2 * np.pi
        * P.doppler_max
        * slot
        / P.coh_T
    )

    return h * np.exp(
        1j * (
            phase
            + 0.05 * rng.standard_normal(h.shape)
        )
    )

def dft_pilots():

    ii = (
        np.arange(P.Ppilot)[:, None]
        * np.arange(P.M)[None, :]
    )

    return (
        np.exp(1j * 2 * np.pi * ii / P.M)
        / np.sqrt(P.M)
    )

def ris_phases(rng, size, bits=2):

    levels = 2 ** bits

    return np.exp(
        1j
        * rng.integers(0, levels, size)
        * (2 * np.pi / levels)
    )

def received_pilots(H, X, snr_db, rng):

    snr = 10 ** (snr_db / 10)

    signal_power = np.mean(
        np.abs(H @ X.T.conj()) ** 2
    )

    noise_var = signal_power / snr if signal_power > 0 else 1e-10

    def noise(shape):
        return np.sqrt(noise_var / 2) * (
            rng.standard_normal(shape)
            + 1j * rng.standard_normal(shape)
        )

    Ya = (
        (H[P.active_idx, :] @ X.T.conj()).T
        + noise((P.Ppilot, P.Na))
    )

    Yf = (
        (H @ X.T.conj()).T
        + noise((P.Ppilot, P.N))
    )

    return Ya, Yf

# ============================================================
# Cell 4: Channel Estimation Methods
# ============================================================

def ls_estimate(Y, X):

    return (np.linalg.pinv(X) @ Y).T

def omp_estimate(Y, X, K=6):

    FM = np.fft.fft(np.eye(P.M), axis=0) / np.sqrt(P.M)

    Psi = X @ FM

    H_ang = np.zeros((P.N, P.M), dtype=complex)

    for n in range(P.N):

        y = Y[:, n]
        residual = y.copy()

        support = []

        for _ in range(K):

            k = int(
                np.argmax(
                    np.abs(Psi.conj().T @ residual)
                )
            )

            if k not in support:
                support.append(k)

            coeff, _, _, _ = np.linalg.lstsq(
                Psi[:, support],
                y,
                rcond=None
            )

            residual = y - Psi[:, support] @ coeff

        H_ang[n, support] = coeff

    return H_ang @ FM.conj().T

def nmse_db(H_true, H_est):

    error = np.linalg.norm(
        H_true - H_est,
        'fro'
    ) ** 2

    signal = np.linalg.norm(
        H_true,
        'fro'
    ) ** 2

    return 10 * np.log10(error / signal)

# ============================================================
# Cell 5: Dataset Generation
# ============================================================

print("\nGenerating HARIS Dataset...")
print("=" * 60)

rng = np.random.default_rng(42)

X = dft_pilots()

N = P.N_total

snr_arr = np.linspace(
    P.snr_min,
    P.snr_max,
    N
)

rng.shuffle(snr_arr)

# Allocate storage

store = {

    'Y_active':
        np.zeros((N, P.Ppilot, P.Na), dtype=complex),

    'Y_full':
        np.zeros((N, P.Ppilot, P.N), dtype=complex),

    'Phi_active':
        np.zeros((N, P.Na), dtype=complex),

    'Phi_passive':
        np.zeros((N, P.Np), dtype=complex),

    'snr_db':
        snr_arr,

    'H_cascade':
        np.zeros((N, P.N, P.M), dtype=complex),

    'G_true':
        np.zeros((N, P.N, P.M), dtype=complex),

    'h_r_true':
        np.zeros((N, P.N), dtype=complex),

    'H_est_LS':
        np.zeros((N, P.N, P.M), dtype=complex),

    'H_est_OMP':
        np.zeros((N, P.N, P.M), dtype=complex),

    'nmse_ls_db':
        np.zeros(N),

    'nmse_omp_db':
        np.zeros(N),

    'doppler_slot':
        np.zeros(N, dtype=int),
}

t0 = time.time()

for i in range(N):

    if i % 1000 == 0:
        print(f"[{i:5d}/{N}] elapsed={time.time()-t0:.1f}s")

    slot = rng.integers(0, P.coh_T)

    G = gen_G(rng)

    hr = add_doppler(
        gen_hr(rng),
        slot,
        rng
    )

    # Cascaded channel
    H_eff = np.diag(hr) @ G

    # RIS phase shifts
    phi_a = 2.0 * ris_phases(rng, P.Na)
    phi_p = ris_phases(rng, P.Np)

    # Received pilots
    Ya, Yf = received_pilots(
        H_eff,
        X,
        snr_arr[i],
        rng
    )

    # Estimation
    H_ls = ls_estimate(Yf, X)
    H_omp = omp_estimate(Yf, X)

    # Store
    store['Y_active'][i] = Ya
    store['Y_full'][i] = Yf

    store['Phi_active'][i] = phi_a
    store['Phi_passive'][i] = phi_p

    store['H_cascade'][i] = H_eff
    store['G_true'][i] = G
    store['h_r_true'][i] = hr

    store['H_est_LS'][i] = H_ls
    store['H_est_OMP'][i] = H_omp

    store['nmse_ls_db'][i] = nmse_db(H_eff, H_ls)
    store['nmse_omp_db'][i] = nmse_db(H_eff, H_omp)

    store['doppler_slot'][i] = slot

print("\nDataset Generation Completed!")
print(f"Total Time: {time.time()-t0:.1f} seconds")

# ============================================================
# Cell 6: Save Dataset
# ============================================================

print("\nSaving Dataset...")

splits = {
    'train': slice(0, P.N_train),
    'val': slice(P.N_train, P.N_train + P.N_val),
    'test': slice(P.N_train + P.N_val, None),
}

with h5py.File(SAVE_PATH, 'w') as f:

    meta = f.create_group('metadata')

    metadata_items = [
        ('M', P.M),
        ('N', P.N),
        ('Na', P.Na),
        ('Np', P.Np),
        ('P_pilots', P.Ppilot),
        ('K_sparse', P.K),
        ('fc_GHz', P.fc / 1e9),
        ('snr_min', P.snr_min),
        ('snr_max', P.snr_max),
        ('N_train', P.N_train),
        ('N_val', P.N_val),
        ('N_test', P.N_test),
    ]

    for k, v in metadata_items:
        meta.attrs[k] = v

    meta.attrs['X_pilot_real'] = X.real
    meta.attrs['X_pilot_imag'] = X.imag

    for split, sl in splits.items():

        g = f.create_group(split)

        for key, arr in store.items():

            sub = arr[sl]

            if np.iscomplexobj(sub):

                g.create_dataset(
                    key + '_real',
                    data=sub.real,
                    compression='gzip'
                )

                g.create_dataset(
                    key + '_imag',
                    data=sub.imag,
                    compression='gzip'
                )

            else:

                g.create_dataset(
                    key,
                    data=sub,
                    compression='gzip'
                )

print("\nDataset Saved Successfully!")
print(f"Location:\n{SAVE_PATH}")

size_mb = os.path.getsize(SAVE_PATH) / 1e6
print(f"File Size: {size_mb:.2f} MB")

# ============================================================
# Cell 7: Verification
# ============================================================

with h5py.File(SAVE_PATH, 'r') as f:

    ls = f['test']['nmse_ls_db'][:]
    omp = f['test']['nmse_omp_db'][:]
    snr = f['test']['snr_db'][:]

print("\n" + "=" * 60)
print("TEST SET NMSE STATISTICS")
print("=" * 60)

print(f"LS Mean NMSE   : {np.mean(ls):.2f} dB")
print(f"LS STD         : {np.std(ls):.2f} dB")

print(f"OMP Mean NMSE  : {np.mean(omp):.2f} dB")
print(f"OMP STD        : {np.std(omp):.2f} dB")

high_snr = snr > 15
low_snr = snr < 0

print("\nHigh SNR (>15 dB)")
print(f"LS  : {np.mean(ls[high_snr]):.2f} dB")
print(f"OMP : {np.mean(omp[high_snr]):.2f} dB")

print("\nLow SNR (<0 dB)")
print(f"LS  : {np.mean(ls[low_snr]):.2f} dB")
print(f"OMP : {np.mean(omp[low_snr]):.2f} dB")

print("=" * 60)
print("Dataset Ready for Deep Learning Training")
print("=" * 60)

# ============================================================
# Cell 8: PyTorch Dataset Loader
# ============================================================

print("\nPyTorch Loader Example:\n")

print(r'''
import h5py
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

class HARISDataset(Dataset):

    def __init__(self, h5_path, split="train"):

        self.f = h5py.File(h5_path, "r")
        self.grp = self.f[split]

        self.n = self.grp["snr_db"].shape[0]

    def __len__(self):
        return self.n

    def _complex_to_tensor(self, key, i):

        real = self.grp[key + "_real"][i]
        imag = self.grp[key + "_imag"][i]

        return torch.tensor(
            np.stack([real, imag], axis=0),
            dtype=torch.float32
        )

    def __getitem__(self, i):

        return {

            "input":
                self._complex_to_tensor("Y_active", i),

            "label":
                self._complex_to_tensor("H_cascade", i),

            "snr_db":
                torch.tensor(
                    self.grp["snr_db"][i],
                    dtype=torch.float32
                )
        }

# Usage Example

train_ds = HARISDataset(
    "/kaggle/working/HARIS_Dataset/haris_dataset.h5",
    "train"
)

loader = DataLoader(
    train_ds,
    batch_size=64,
    shuffle=True
)
''')