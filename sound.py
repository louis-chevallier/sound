import numpy as np
import pyroomacoustics as pra
from scipy.io import wavfile
from scipy.signal import stft, istft, butter, lfilter


import numpy as np
from pydub import AudioSegment
import numpy as np
from pydub import AudioSegment

def mp3_to_numpy_pydub(filepath: str, duration: float, fs: int = 16000) -> np.ndarray:
    audio = AudioSegment.from_mp3(filepath)
    audio = audio.set_channels(1).set_frame_rate(fs)

    samples = np.array(audio.get_array_of_samples(), dtype=np.float64)
    max_val = float(1 << (8 * audio.sample_width - 1))
    signal = samples / max_val

    target_len = int(fs * duration)
    if len(signal) == 0:
        return np.zeros(target_len, dtype=np.float64)

    if len(signal) < target_len:
        repeats = int(np.ceil(target_len / len(signal)))
        signal = np.tile(signal, repeats)

    return signal[:target_len]


# ==============================================================================
# 1. PARAMÈTRES GLOBAUX ET GÉOMÉTRIE
# ==============================================================================
FS = 16000                 # Fréquence d'échantillonnage (16 kHz)
DURATION = 5.0             # Durée (secondes)
C = 343.0                  # Vitesse du son (m/s)

# Géométrie broadside logarithmique des 7 micros (en mètres)
MIC_POSITIONS = np.array([-0.14, -0.06, -0.02, 0.00, 0.02, 0.06, 0.14])

# Indices des sous-réseaux pour le MVDR imbriqué
SUBARRAYS = {
    "low":  [0, 1, 3, 5, 6],  # [-14, -6, 0, +6, +14] cm (300 - 2143 Hz)
    "mid":  [1, 2, 4, 5],     # [-6, -2, +2, +6] cm      (2143 - 4287 Hz)
    "high": [2, 3, 4],        # [-2, 0, +2] cm           (4287 - 8000 Hz)
}

# Indices des 5 micros utilisés pour le Delay-and-Sum (les 5 centraux : 12 cm d'ouverture)
DAS_5_INDICES = [1, 2, 3, 4, 5]  # [-6, -2, 0, +2, +6] cm

# ==============================================================================
# 2. GÉNÉRATION DES SIGNAUX (SOURCE CIBLE + BRUIT AMBIANT DIFFUS)
# ==============================================================================
def generate_bird_or_voice_target(fs, duration):
    """
    Génère une source cible facile à reconnaître à l'oreille :
    un motif de chant d'oiseau / sifflement modulé (1500 - 3800 Hz).
    (Remplaçable par wavfile.read() pour une vraie voix.)
    """
    n_samples = int(fs * duration)
    t = np.arange(n_samples) / fs
    signal = np.zeros(n_samples)

    # Quelques "gazouillis" répartis sur la durée
    chirp_starts = [0.4, 1.3, 2.2, 3.1, 4.0]
    for start in chirp_starts:
        idx_start = int(start * fs)
        dur = int(0.45 * fs)
        idx_end = min(idx_start + dur, n_samples)
        lt = np.arange(idx_end - idx_start) / fs

        # Enveloppe douce
        env = np.sin(np.pi * lt / 0.45) ** 2
        # Modulation de fréquence caractéristique (type oiseau)
        f_inst = 2200.0 + 900.0 * np.sin(2 * np.pi * 6.0 * lt) + 400.0 * lt
        phase = 2 * np.pi * np.cumsum(f_inst) / fs
        signal[idx_start:idx_end] += env * np.sin(phase)

    peak = np.max(np.abs(signal))
    return (signal / (peak + 1e-12)) * 0.9


def generate_diffuse_ambient_noise(fs, duration, rng):
    """
    Génère un bruit ambiant façon vent / brouhaha de salle :
    bruit blanc filtré en passe-bas (bruit rose/brun approximé) + légère modulation lente.
    """
    n_samples = int(fs * duration)
    white = rng.normal(0, 1.0, n_samples)
    # Filtre passe-bas doux à 2500 Hz pour simuler le vent / rumeur de fond
    b, a = butter(3, 2500.0 / (fs / 2), btype="low")
    filtered = lfilter(b, a, white)
    # Modulation lente (comme des rafales de vent ou des vagues de conversations)
    t = np.arange(n_samples) / fs
    mod = 0.7 + 0.3 * np.sin(2 * np.pi * (0.2 + 0.3 * rng.random()) * t + rng.random() * 2 * np.pi)
    noise = filtered * mod
    return noise / (np.max(np.abs(noise)) + 1e-12) * 0.25

# ==============================================================================
# 3. ALGORITHMES DE BEAMFORMING
# ==============================================================================
def delay_and_sum_beamformer(X_stft, freqs, mic_positions, theta_deg=0.0, c=C):
    """Delay-and-Sum classique dans le domaine fréquentiel (STFT)."""
    M, F, T = X_stft.shape
    theta_rad = np.deg2rad(theta_deg)
    Y_stft = np.zeros((F, T), dtype=np.complex128)

    for f_idx, f in enumerate(freqs):
        delays = (mic_positions * np.sin(theta_rad)) / c
        d = np.exp(-1j * 2 * np.pi * f * delays)
        w = d / M  # Pondération uniforme normalisée
        Y_stft[f_idx, :] = w.conj().T @ X_stft[:, f_idx, :]

    return Y_stft


def _compute_mvdr_subarray(X_f, mic_pos, f, theta_rad, c=C, diag_load=1e-3):
    M_sub, T = X_f.shape
    R_xx = (X_f @ X_f.conj().T) / T
    trace_R = np.trace(R_xx).real
    R_reg = R_xx + (diag_load * max(trace_R, 1e-12) / M_sub) * np.eye(M_sub)

    delays = (mic_pos * np.sin(theta_rad)) / c
    d = np.exp(-1j * 2 * np.pi * f * delays)

    v = np.linalg.solve(R_reg, d)
    denom = np.vdot(d, v)
    w = v / (denom if abs(denom) > 1e-12 else 1e-12)
    return w.conj().T @ X_f


def nested_mvdr_beamformer(
    X_stft, freqs, mic_positions=MIC_POSITIONS, theta_deg=0.0,
    c=C, diag_load=1e-3, f_low_mid=2143.0, f_mid_high=4287.0, transition_bw=300.0
):
    _, F, T = X_stft.shape
    theta_rad = np.deg2rad(theta_deg)
    Y_stft = np.zeros((F, T), dtype=np.complex128)
    half_bw = transition_bw / 2.0

    for f_idx, f in enumerate(freqs):
        if f <= 0.0:
            Y_stft[f_idx, :] = np.mean(X_stft[SUBARRAYS["high"], f_idx, :], axis=0)
        elif f <= f_low_mid - half_bw:
            idx = SUBARRAYS["low"]
            Y_stft[f_idx, :] = _compute_mvdr_subarray(X_stft[idx, f_idx, :], mic_positions[idx], f, theta_rad, c, diag_load)
        elif f < f_low_mid + half_bw:
            alpha = (f - (f_low_mid - half_bw)) / transition_bw
            y_low = _compute_mvdr_subarray(X_stft[SUBARRAYS["low"], f_idx, :], mic_positions[SUBARRAYS["low"]], f, theta_rad, c, diag_load)
            y_mid = _compute_mvdr_subarray(X_stft[SUBARRAYS["mid"], f_idx, :], mic_positions[SUBARRAYS["mid"]], f, theta_rad, c, diag_load)
            Y_stft[f_idx, :] = (1.0 - alpha) * y_low + alpha * y_mid
        elif f <= f_mid_high - half_bw:
            idx = SUBARRAYS["mid"]
            Y_stft[f_idx, :] = _compute_mvdr_subarray(X_stft[idx, f_idx, :], mic_positions[idx], f, theta_rad, c, diag_load)
        elif f < f_mid_high + half_bw:
            alpha = (f - (f_mid_high - half_bw)) / transition_bw
            y_mid = _compute_mvdr_subarray(X_stft[SUBARRAYS["mid"], f_idx, :], mic_positions[SUBARRAYS["mid"]], f, theta_rad, c, diag_load)
            y_high = _compute_mvdr_subarray(X_stft[SUBARRAYS["high"], f_idx, :], mic_positions[SUBARRAYS["high"]], f, theta_rad, c, diag_load)
            Y_stft[f_idx, :] = (1.0 - alpha) * y_mid + alpha * y_high
        else:
            idx = SUBARRAYS["high"]
            Y_stft[f_idx, :] = _compute_mvdr_subarray(X_stft[idx, f_idx, :], mic_positions[idx], f, theta_rad, c, diag_load)

    return Y_stft

# ==============================================================================
# 4. SIMULATION ET COMPARAISON DES 3 SIGNAUX
# ==============================================================================
def save_wav(filename, signal, fs=FS):
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak * 0.95
    wavfile.write(filename, fs, np.int16(signal * 32767))


def main():
    rng = np.random.default_rng(123)

    # 1. Créer une pièce 3D (8m x 8m x 3m) avec réverbération modérée
    room = pra.ShoeBox([8.0, 8.0, 3.0], fs=FS,
					   materials=pra.Material(0.45),					   
					   #absorption=0.45,
					   max_order=3)

    # 2. Placer le réseau de 7 micros au centre (4.0, 4.0, 1.5)
    center = np.array([4.0, 4.0, 1.5])
    mic_coords = np.vstack([
        MIC_POSITIONS + center[0],
        np.full(7, center[1]),
        np.full(7, center[2]),
    ])
    room.add_microphone_array(mic_coords)

    # 3. Ajouter la source cible en face (angle 0°, distance 2.0 m)
    target_signal = generate_bird_or_voice_target(FS, DURATION)
    room.add_source([center[0], center[1] + 2.0, center[2]], signal=target_signal)

    # 4. Ajouter le bruit ambiant diffus : 16 sources indépendantes réparties sur 360°
    n_diffuse_sources = 16
    radius = 3.2
    for i in range(n_diffuse_sources):
        angle = 2 * np.pi * i / n_diffuse_sources
        pos = [
            center[0] + radius * np.cos(angle),
            center[1] + radius * np.sin(angle),
            center[2] + rng.uniform(-0.6, 0.6),  # Légère variation en hauteur (3D)
        ]
        ambient_sig = generate_diffuse_ambient_noise(FS, DURATION, rng)
        room.add_source(pos, signal=ambient_sig)

    # 5. Lancer la simulation acoustique 3D
    print("Simulation de la scène avec source cible + bruit diffus (16 sources)...")
    room.simulate(snr=30)
    mic_signals = room.mic_array.signals  # forme (7, N)

    # 6. Passage en STFT
    nperseg = 512
    noverlap = 256
    freqs, _, Zxx = stft(mic_signals, fs=FS, window="hann", nperseg=nperseg, noverlap=noverlap, axis=-1)

    # --- Signal 1 : Simple micro (micro central, indice 3 -> x = 0 cm) ---
    sig_1_single = mic_signals[3, :]

    # --- Signal 2 : MVDR imbriqué (7 micros) pointé sur la source (0°) ---
    print("Calcul du MVDR (7 micros)...")
    Y_mvdr = nested_mvdr_beamformer(Zxx, freqs, theta_deg=0.0, diag_load=1e-3)
    _, sig_2_mvdr = istft(Y_mvdr, fs=FS, window="hann", nperseg=nperseg, noverlap=noverlap)

    # --- Signal 3 : Delay-and-Sum (5 micros centraux) pointé sur la source (0°) ---
    print("Calcul du Delay-and-Sum (5 micros)...")
    Y_das = delay_and_sum_beamformer(
        Zxx[DAS_5_INDICES, :, :], freqs, MIC_POSITIONS[DAS_5_INDICES], theta_deg=0.0
    )
    _, sig_3_das = istft(Y_das, fs=FS, window="hann", nperseg=nperseg, noverlap=noverlap)

    # Alignement des longueurs
    n_len = min(len(sig_1_single), len(sig_2_mvdr), len(sig_3_das))
    sig_1_single = sig_1_single[:n_len]
    sig_2_mvdr = sig_2_mvdr[:n_len]
    sig_3_das = sig_3_das[:n_len]

    # Sauvegarde des 3 fichiers WAV
    save_wav("1_micro_simple.wav", sig_1_single, FS)
    save_wav("2_mvdr_7_micros.wav", sig_2_mvdr, FS)
    save_wav("3_delay_and_sum_5_micros.wav", sig_3_das, FS)

    print("\nTerminé ! Les 3 fichiers WAV ont été générés :")
    print("  1. 1_micro_simple.wav")
    print("  2. 2_mvdr_7_micros.wav")
    print("  3. 3_delay_and_sum_5_micros.wav")


if __name__ == "__main__":
    main()
