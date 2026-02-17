import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import savemat  # Keep only savemat since you're not using loadmat
import json
from datetime import datetime
from scipy import stats
import warnings
import pickle
warnings.filterwarnings('ignore')


def save_structured_results(all_results, condition_label, results_folder, experiment_name):
    """
    Save analysis results in multiple formats for easy statistical comparison.
    This should be called at the end of process_neuro_data().
    """
    import os

    # Create timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. Save comprehensive HDF5 file
    # ========== CHANGE THIS LINE ==========
    h5_filename = os.path.join(results_folder, f'{condition_label}_full_results.h5')
    with h5py.File(h5_filename, 'w') as f:
        # Save metadata
        f.attrs['condition'] = condition_label
        f.attrs['experiment_name'] = experiment_name
        f.attrs['timestamp'] = timestamp
        f.attrs['description'] = 'Electrophysiology analysis results for statistical comparison'
        f.attrs['sampling_rate'] = all_results.get('sampling_rate', 20000)  # ADD THIS

        # Spike data
        if 'spike_times_all' in all_results and all_results['spike_times_all'] is not None:
            spike_group = f.create_group('spike_analysis')
            for i, spike_times in enumerate(all_results['spike_times_all']):
                if len(spike_times) > 0:
                    spike_group.create_dataset(f'channel_{i}_spike_times_ms',
                                               data=spike_times * 1000)  # Convert s to ms

        # Burst data - standard parameters
        if 'burst_comparison_results' in all_results:
            burst_group = f.create_group('burst_analysis')
            burst_group.create_dataset('standard_burst_rates',
                                       data=all_results['burst_comparison_results']['standard_params'][
                                           'burst_rates'])
            if 'all_spikes_per_burst' in all_results['burst_comparison_results']['standard_params'] and \
                    len(all_results['burst_comparison_results']['standard_params']['all_spikes_per_burst']) > 0:
                burst_group.create_dataset('standard_all_spikes_per_burst',
                                           data=all_results['burst_comparison_results']['standard_params'][
                                               'all_spikes_per_burst'])
            if 'all_durations' in all_results['burst_comparison_results']['standard_params'] and \
                    len(all_results['burst_comparison_results']['standard_params']['all_durations']) > 0:
                burst_group.create_dataset('standard_all_durations',
                                           data=all_results['burst_comparison_results']['standard_params'][
                                               'all_durations'])

            # Organoid parameters
            burst_group.create_dataset('organoid_burst_rates',
                                       data=all_results['burst_comparison_results']['organoid_params'][
                                           'burst_rates'])
            if 'all_spikes_per_burst' in all_results['burst_comparison_results']['organoid_params'] and \
                    len(all_results['burst_comparison_results']['organoid_params']['all_spikes_per_burst']) > 0:
                burst_group.create_dataset('organoid_all_spikes_per_burst',
                                           data=all_results['burst_comparison_results']['organoid_params'][
                                               'all_spikes_per_burst'])
            if 'all_durations' in all_results['burst_comparison_results']['organoid_params'] and \
                    len(all_results['burst_comparison_results']['organoid_params']['all_durations']) > 0:
                burst_group.create_dataset('organoid_all_durations',
                                           data=all_results['burst_comparison_results']['organoid_params'][
                                               'all_durations'])

        # ISI data
        if 'all_ISIs_ms_clean' in all_results:
            isi_group = f.create_group('isi_analysis')
            isi_group.create_dataset('isi_ms', data=all_results['all_ISIs_ms_clean'])
            isi_group.create_dataset('mean_isi', data=np.array([all_results.get('mean_ISI', 0)]))
            isi_group.create_dataset('median_isi', data=np.array([all_results.get('median_ISI', 0)]))

        # Spectral data
        if 'Pxx_all_bp' in all_results:
            spec_group = f.create_group('spectral_analysis')
            spec_group.create_dataset('psd', data=all_results['Pxx_all_bp'])
            spec_group.create_dataset('freqs', data=all_results.get('freqs_psd', np.array([])))
            if 'theta_power_per_ch' in all_results and all_results['theta_power_per_ch'] is not None:
                spec_group.create_dataset('theta_power', data=all_results['theta_power_per_ch'])

    print(f"✓ Saved HDF5 file: {h5_filename}")

    # 2. Save simplified NumPy file for easy loading
    # ========== CHANGE THIS LINE ==========
    npz_filename = os.path.join(results_folder, f'{condition_label}_statistics.npz')

    # Extract key statistics
    stats_data = {}

    # Burst statistics - standard parameters
    if 'burst_comparison_results' in all_results:
        stats_data['burst_rates_standard'] = all_results['burst_comparison_results']['standard_params'][
            'burst_rates']

        # Add safe checks for these keys
        if 'all_durations' in all_results['burst_comparison_results']['standard_params'] and \
                len(all_results['burst_comparison_results']['standard_params']['all_durations']) > 0:
            stats_data['burst_durations_standard'] = all_results['burst_comparison_results']['standard_params'][
                'all_durations']
            stats_data['burst_duration_mean_standard'] = np.mean(
                all_results['burst_comparison_results']['standard_params']['all_durations'])
            stats_data['burst_duration_std_standard'] = np.std(
                all_results['burst_comparison_results']['standard_params']['all_durations'])

        if 'all_spikes_per_burst' in all_results['burst_comparison_results']['standard_params'] and \
                len(all_results['burst_comparison_results']['standard_params']['all_spikes_per_burst']) > 0:
            stats_data['spikes_per_burst_standard'] = all_results['burst_comparison_results']['standard_params'][
                'all_spikes_per_burst']
            stats_data['spikes_per_burst_mean_standard'] = np.mean(
                all_results['burst_comparison_results']['standard_params']['all_spikes_per_burst'])
            stats_data['spikes_per_burst_std_standard'] = np.std(
                all_results['burst_comparison_results']['standard_params']['all_spikes_per_burst'])

        stats_data['burst_rate_mean_standard'] = all_results['burst_comparison_results']['standard_params'].get(
            'mean_burst_rate', 0)

    # Burst statistics - organoid parameters
    if 'burst_comparison_results' in all_results:
        stats_data['burst_rates_organoid'] = all_results['burst_comparison_results']['organoid_params'][
            'burst_rates']

        if 'all_durations' in all_results['burst_comparison_results']['organoid_params'] and \
                len(all_results['burst_comparison_results']['organoid_params']['all_durations']) > 0:
            stats_data['burst_durations_organoid'] = all_results['burst_comparison_results']['organoid_params'][
                'all_durations']
            stats_data['burst_duration_mean_organoid'] = np.mean(
                all_results['burst_comparison_results']['organoid_params']['all_durations'])
            stats_data['burst_duration_std_organoid'] = np.std(
                all_results['burst_comparison_results']['organoid_params']['all_durations'])

        if 'all_spikes_per_burst' in all_results['burst_comparison_results']['organoid_params'] and \
                len(all_results['burst_comparison_results']['organoid_params']['all_spikes_per_burst']) > 0:
            stats_data['spikes_per_burst_organoid'] = all_results['burst_comparison_results']['organoid_params'][
                'all_spikes_per_burst']
            stats_data['spikes_per_burst_mean_organoid'] = np.mean(
                all_results['burst_comparison_results']['organoid_params']['all_spikes_per_burst'])
            stats_data['spikes_per_burst_std_organoid'] = np.std(
                all_results['burst_comparison_results']['organoid_params']['all_spikes_per_burst'])

        stats_data['burst_rate_mean_organoid'] = all_results['burst_comparison_results']['organoid_params'].get(
            'mean_burst_rate', 0)

    # ISI statistics
    if 'all_ISIs_ms_clean' in all_results:
        stats_data['isi_values'] = all_results['all_ISIs_ms_clean']
        stats_data['isi_mean'] = all_results.get('mean_ISI', 0)
        stats_data['isi_median'] = all_results.get('median_ISI', 0)
        stats_data['isi_std'] = all_results.get('std_ISI', 0)

    # Spike statistics - FIX THIS PART
    if 'spike_times_all' in all_results:
        # Calculate total spikes
        total_spikes = sum(len(st) for st in all_results['spike_times_all'])
        stats_data['total_spikes'] = total_spikes

        # Get recording duration from all_results instead of local scope
        recording_duration = all_results.get('recording_duration', 60)  # Default 60 seconds
        stats_data['spike_rate_per_channel'] = total_spikes / len(
            all_results['spike_times_all']) / recording_duration

    # Spectral statistics
    if 'theta_power_per_ch' in all_results and all_results['theta_power_per_ch'] is not None:
        stats_data['theta_power_mean'] = np.mean(all_results['theta_power_per_ch'])
        stats_data['theta_power_std'] = np.std(all_results['theta_power_per_ch'])

    # Save numpy file
    np.savez_compressed(npz_filename, **stats_data)
    print(f"✓ Saved statistics file: {npz_filename}")

    # 3. Save JSON metadata
    # ========== CHANGE THIS LINE ==========
    json_filename = os.path.join(results_folder, f'{condition_label}_metadata.json')
    metadata = {
        'condition': condition_label,
        'experiment_name': experiment_name,
        'analysis_timestamp': timestamp,
        'file_paths': {
            'h5_file': h5_filename,
            'npz_file': npz_filename,
            'plots_folder': results_folder
        },
        'statistics_summary': {
            'n_channels_analyzed': len(all_results.get('spike_times_all', [])),
            'total_spikes': stats_data.get('total_spikes', 0),
            'mean_burst_rate_standard': float(stats_data.get('burst_rate_mean_standard', 0)),
            'mean_burst_rate_organoid': float(stats_data.get('burst_rate_mean_organoid', 0)),
            'mean_isi': float(stats_data.get('isi_mean', 0)),
            'median_isi': float(stats_data.get('isi_median', 0))
        }
    }

    with open(json_filename, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Saved metadata: {json_filename}")

    # 4. Create a special file for statistical comparison
    # ========== CHANGE THIS LINE ==========
    comparison_filename = os.path.join(results_folder, f'comparison_data_{condition_label}.npy')

    # Prepare comparison data
    comparison_data = {
        'condition': condition_label,
        'experiment_name': experiment_name,
        'burst_rates_standard': stats_data.get('burst_rates_standard', np.array([])),
        'burst_rates_organoid': stats_data.get('burst_rates_organoid', np.array([])),
        'burst_durations_standard': stats_data.get('burst_durations_standard', np.array([])),
        'burst_durations_organoid': stats_data.get('burst_durations_organoid', np.array([])),
        'spikes_per_burst_standard': stats_data.get('spikes_per_burst_standard', np.array([])),
        'spikes_per_burst_organoid': stats_data.get('spikes_per_burst_organoid', np.array([])),
        'isi_values': stats_data.get('isi_values', np.array([])),
        'summary_stats': {
            'burst_rate_mean_standard': stats_data.get('burst_rate_mean_standard', 0),
            'burst_rate_mean_organoid': stats_data.get('burst_rate_mean_organoid', 0),
            'burst_duration_mean_standard': stats_data.get('burst_duration_mean_standard', 0),
            'burst_duration_mean_organoid': stats_data.get('burst_duration_mean_organoid', 0),
            'spikes_per_burst_mean_standard': stats_data.get('spikes_per_burst_mean_standard', 0),
            'spikes_per_burst_mean_organoid': stats_data.get('spikes_per_burst_mean_organoid', 0),
            'isi_mean': stats_data.get('isi_mean', 0),
            'isi_median': stats_data.get('isi_median', 0),
            'isi_std': stats_data.get('isi_std', 0)
        }
    }

    np.save(comparison_filename, comparison_data, allow_pickle=True)
    print(f"✓ Saved comparison data: {comparison_filename}")

    # 5. Save cleaned trace for spike shape comparison
    # Check if trace_uV is in all_results
    if 'trace_uV' in all_results:
        # ========== CHANGE THIS LINE ==========
        trace_filename = os.path.join(results_folder, f'trace_uV_cleaned_{condition_label.lower()}.h5')
        with h5py.File(trace_filename, 'w') as f:
            f.create_dataset('trace_uV', data=all_results['trace_uV'])
            f.attrs['sampling_rate'] = all_results.get('sampling_rate', 20000)
            f.attrs['condition'] = condition_label
            f.attrs['n_channels'] = all_results['trace_uV'].shape[0] if len(
                all_results['trace_uV'].shape) > 1 else 1
        print(f"✓ Saved cleaned trace: {trace_filename}")

    return {
        'h5_file': h5_filename,
        'npz_file': npz_filename,
        'json_file': json_filename,
        'comparison_file': comparison_filename,
        'stats': stats_data
    }


# CHANGE ONLY THIS FIRST LINE:
def process_neuro_data(input_file=None, temp_folder=None, results_folder=None,
                       experiment_name=None, condition_label=None):
    """Main function to process neurophysiology data"""
    import pickle
    # ========== ADD THIS BLOCK (Parameter handling) ==========
    # Use default values if parameters not provided (for backward compatibility)
    if input_file is None:
        input_file = '/home/s.tesema1/SCO_N6C9_D120/Phase_ScOs_N6C9_d120_Glut_00.brw.brw'  # Updated for server
    if temp_folder is None:
        temp_folder = '/home/s.tesema1/temp_brw'  # Updated for server
    if results_folder is None:
        results_folder = '/home/s.tesema1/figures_and_results'  # Updated for server
    if experiment_name is None:
        experiment_name = 'N6C9_D120_Glut'
    if condition_label is None:
        condition_label = 'C9_Glut'  # Default label
    # ========================================================

    # %% Load and Preprocess – Disk-Based + Correct Attribute Path
    file_name_psd = input_file  # <-- CHANGE THIS: use parameter instead of hardcoded path

    output_dir = temp_folder  # <-- CHANGE THIS: use parameter instead of hardcoded path
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Explore HDF5 structure
    with h5py.File(file_name_psd, 'r') as f:
        print("Available keys:", list(f.keys()))
        # For nested structure in /Well_A1
        if 'Well_A1' in f:
            print("/Well_A1 keys:", list(f['Well_A1'].keys()))

        # Read attributes from root
        fs = f.attrs['SamplingRate']
        minDig = f.attrs['MinDigitalValue']
        maxDig = f.attrs['MaxDigitalValue']
        minAna = f.attrs['MinAnalogValue']  # in µV
        maxAna = f.attrs['MaxAnalogValue']  # in µV

    print(f"Sampling rate: {fs} Hz")
    print(f"Digital range: [{minDig}, {maxDig}]")
    print(f"Analog range: [{minAna}, {maxAna}] µV")

    # Parameters
    num_channels_total = 4096
    num_channels_use = 4000
    num_samples_to_read = 1000000  # ~5 sec at 20 kHz

    # Stim & artifact info
    stim_times = np.arange(0.36, 4.8 + 0.4, 0.4)
    artifact_window_ms = 10
    artifact_samples = int(artifact_window_ms * fs / 1000)

    # Precompute artifact mask over time
    artifact_mask_time = np.zeros(num_samples_to_read, dtype=bool)
    for t_stim in stim_times:
        center_samp = int(round(t_stim * fs))
        start_idx = max(0, center_samp - artifact_samples)
        end_idx = min(num_samples_to_read, center_samp + artifact_samples)
        artifact_mask_time[start_idx:end_idx] = True

    # === PROCESS IN CHUNKS ===
    chunk_size = 10000
    num_chunks = int(np.ceil(num_samples_to_read / chunk_size))

    output_file = os.path.join(output_dir, 'trace_uV_cleaned.mat')

    # ========== CHANGE THIS LINE ==========
    # Modify the output file to include condition label
    output_file = os.path.join(output_dir, f'trace_uV_cleaned_{condition_label}.mat')
    # ======================================

    # For large data, consider using HDF5 or memory-mapped numpy arrays
    trace_uV = np.zeros((num_channels_use, num_samples_to_read), dtype=np.float64)

    with h5py.File(file_name_psd, 'r') as f:
        raw_dataset = f['/Well_A1/Raw']

        for c in range(num_chunks):
            start_samp = c * chunk_size
            end_samp = min((c + 1) * chunk_size, num_samples_to_read)
            chunk_len = end_samp - start_samp

            print(f'Processing chunk {c + 1}/{num_chunks} (samples {start_samp} to {end_samp - 1})')

            # Read raw data for this time window (all channels)
            # HDF5 indexing in Python is 0-based
            start_idx_1D = start_samp * num_channels_total
            count_1D = chunk_len * num_channels_total

            # Read the chunk
            raw_chunk_1D = raw_dataset[start_idx_1D:start_idx_1D + count_1D]

            # Reshape and select first 1000 channels
            raw_chunk = raw_chunk_1D.reshape(num_channels_total, chunk_len, order='F')  # MATLAB uses column-major
            selected_chunk = raw_chunk[:num_channels_use, :].astype(np.float64)

            # Convert to µV
            uV_chunk = (selected_chunk - minDig) / (maxDig - minDig) * (maxAna - minAna) + minAna

            # Clean artifacts
            artifact_mask_chunk = artifact_mask_time[start_samp:end_samp]
            if np.any(artifact_mask_chunk):
                uV_chunk[:, artifact_mask_chunk] = np.nan
                # Fill missing values with linear interpolation
                for ch in range(num_channels_use):
                    mask = ~np.isnan(uV_chunk[ch, :])
                    if np.any(mask):
                        x = np.arange(chunk_len)
                        uV_chunk[ch, :] = np.interp(x, x[mask], uV_chunk[ch, mask])

            # Store in array
            trace_uV[:, start_samp:end_samp] = uV_chunk

    # ✅ FIX: Save as HDF5 using the same variable `output_file`, but with .h5 extension
    output_h5_file = output_file.replace('.mat', '.h5')
    with h5py.File(output_h5_file, 'w') as h5f:
        h5f.create_dataset('trace_uV', data=trace_uV, compression='gzip')
        h5f.attrs['fs'] = fs
    print(f'✅ Preprocessing complete. Data saved to: {output_h5_file}')

    # ========== CHANGE THIS LINE ==========
    # Continue from disk-stored data (low RAM)
    # Don't redefine output_file here - use the one above
    # output_file = '/home/s.tesema1/temp_brw/trace_uV_cleaned.mat'  # <-- COMMENTED OUT - using parameter

    h5_file_to_load = output_file.replace('.mat', '.h5')  # But load the .h5 version
    # ======================================

    # Load using h5py, not loadmat
    with h5py.File(h5_file_to_load, 'r') as f_load:
        trace_uV = f_load['trace_uV'][:]
        fs = f_load.attrs['fs']

    # Get dimensions
    num_channels = trace_uV.shape[0]  # Should be 1000
    num_samples = trace_uV.shape[1]  # Should be 1e6

    # Time vector
    t = np.arange(num_samples) / fs

    # Select a channel to plot
    channel_idx = 9  # Python uses 0-based indexing (so 9 = channel 10 in MATLAB)

    # Get the trace
    trace = trace_uV[channel_idx, :]

    # Apply detrend only (no 50 Hz notch filter)
    trace_detrended = signal.detrend(trace)

    # Bandpass filter for spike potentials (300-7000 Hz)
    b, a = signal.butter(4, [300, 7000], btype='bandpass', fs=fs)
    trace_filtered = signal.filtfilt(b, a, trace_detrended)
    trace_final_for_plotting = signal.detrend(trace_filtered)

    # ========== CHANGE THIS LINE ==========
    save_folder = results_folder  # <-- USE PARAMETER instead of hardcoded path
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)
    # ======================================

    # Plot 1: Final processed trace
    plt.figure(figsize=(12, 4))
    plt.plot(t, trace_final_for_plotting)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (µV)')
    plt.ylim([-40, 40])
    plt.xlim([0, 0.02])
    plt.title(f'Channel {channel_idx + 1} Trace (Filtered 300-7000 Hz) - {condition_label}')
    plt.grid(True)
    plt.tight_layout()

    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'trace_final_{condition_label}.png')  # <-- Add condition label
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Plot 2: Basic trace (raw data)
    plt.figure(figsize=(12, 4))
    plt.plot(t, trace)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (µV)')
    plt.ylim([-40, 100])
    plt.xlim([0, 0.02])
    plt.title(f'Channel {channel_idx + 1} Raw Trace - {condition_label}')
    plt.grid(True)
    plt.tight_layout()

    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'trace_basic_{condition_label}.png')  # <-- Add condition label
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Plot 3: Detrended trace (no filtering)
    plt.figure(figsize=(12, 4))
    plt.plot(t, trace_detrended)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (µV)')
    plt.ylim([-40, 40])
    plt.xlim([0, 0.02])
    plt.title(f'Channel {channel_idx + 1} Detrended Trace - {condition_label}')
    plt.grid(True)
    plt.tight_layout()
    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'trace_detrended_{condition_label}.png')  # <-- Add condition label
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    print('✅ Processing complete without 50 Hz notch filter!')
    # ===== ADD SPATIAL FUNCTIONS HERE =====
    def create_3brain_layout_4000ch(num_channels_use, grid_size=64, pitch=42):
        """Create 3Brain 64x64 MEA coordinates for 4000 channels"""
        print('\n' + '=' * 60)
        print('CREATING 3BRAIN 64x64 LAYOUT FOR 4000 CHANNELS')
        print('=' * 60)

        # Generate grid coordinates (row-major order)
        rows, cols = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing='ij')

        # Convert to micrometers
        x_coords = cols.flatten() * pitch
        y_coords = rows.flatten() * pitch

        # Center the coordinates around 0
        x_coords = x_coords - np.mean(x_coords)
        y_coords = y_coords - np.mean(y_coords)

        # All possible coordinates (4096 channels)
        all_coords = np.column_stack([x_coords, y_coords])

        # Your first num_channels_use channels
        channel_coords = all_coords[:num_channels_use, :]

        # Create mapping
        channel_mapping = {}
        for ch in range(num_channels_use):
            row = ch // grid_size
            col = ch % grid_size
            channel_mapping[ch] = {'row': row, 'col': col}

        # Print summary
        rows_covered = num_channels_use // grid_size
        cols_in_last_row = num_channels_use % grid_size

        print(f"\n📊 Layout Summary:")
        print(f"  Total channels available: {all_coords.shape[0]}")
        print(f"  Channels being used: {num_channels_use}")
        print(f"  Grid: {grid_size}×{grid_size}")
        print(f"  Pitch: {pitch} μm")
        print(f"\n  Coverage:")
        print(f"  - Full rows: {rows_covered} rows (rows 0-{rows_covered - 1})")
        if cols_in_last_row > 0:
            print(f"  - Partial row {rows_covered}: {cols_in_last_row} columns")

        return channel_coords, all_coords, channel_mapping

    def define_quadrants_4000ch(channel_coords, channel_mapping, grid_size=64):
        """Define spatial quadrants for 4000 channels"""
        print('\n' + '=' * 60)
        print('DEFINING SPATIAL QUADRANTS')
        print('=' * 60)

        num_channels = channel_coords.shape[0]

        # Calculate boundaries
        x_coords = channel_coords[:, 0]
        y_coords = channel_coords[:, 1]

        x_min, x_max = np.min(x_coords), np.max(x_coords)
        y_min, y_max = np.min(y_coords), np.max(y_coords)

        x_mid = (x_min + x_max) / 2
        y_mid = (y_min + y_max) / 2
        row_mid = grid_size // 2

        print(f"\nBoundaries:")
        print(f"  X: [{x_min:.0f}, {x_max:.0f}] μm, mid: {x_mid:.0f} μm")
        print(f"  Y: [{y_min:.0f}, {y_max:.0f}] μm, mid: {y_mid:.0f} μm")

        # Initialize regions
        regions = {
            'top_left': [], 'top_right': [], 'bottom_left': [], 'bottom_right': [],
            'top_half_rows': [], 'bottom_half_rows': [],
            'left_half_cols': [], 'right_half_cols': [],
            'Q1_top_left': [], 'Q2_top_right': [], 'Q3_bottom_left': [], 'Q4_bottom_right': [],
            'far_top_left': [], 'far_top_right': [], 'far_bottom_left': [], 'far_bottom_right': [],
            'center': [], 'edge': []
        }

        for ch in range(num_channels):
            row = channel_mapping[ch]['row']
            col = channel_mapping[ch]['col']
            x = channel_coords[ch, 0]
            y = channel_coords[ch, 1]

            # Coordinate-based quadrants
            if x < x_mid and y > y_mid:
                regions['top_left'].append(ch)
            elif x >= x_mid and y > y_mid:
                regions['top_right'].append(ch)
            elif x < x_mid and y <= y_mid:
                regions['bottom_left'].append(ch)
            else:
                regions['bottom_right'].append(ch)

            # Row/col based
            if row < row_mid:
                regions['top_half_rows'].append(ch)
            else:
                regions['bottom_half_rows'].append(ch)

            if col < row_mid:
                regions['left_half_cols'].append(ch)
            else:
                regions['right_half_cols'].append(ch)

            # Precise quadrants
            if row < 32 and col < 32:
                regions['Q1_top_left'].append(ch)
            elif row < 32 and col >= 32:
                regions['Q2_top_right'].append(ch)
            elif row >= 32 and col < 32:
                regions['Q3_bottom_left'].append(ch)
            elif row >= 32 and col >= 32:
                regions['Q4_bottom_right'].append(ch)

            # Far corners
            if row < 16 and col < 16:
                regions['far_top_left'].append(ch)
            elif row < 16 and col >= 48:
                regions['far_top_right'].append(ch)
            elif row >= 48 and col < 16:
                regions['far_bottom_left'].append(ch)
            elif row >= 48 and col >= 48:
                regions['far_bottom_right'].append(ch)

            # Edge vs center
            x_range = x_max - x_min
            y_range = y_max - y_min
            edge_threshold = 0.1

            if (abs(x - x_min) < edge_threshold * x_range or
                    abs(x - x_max) < edge_threshold * x_range or
                    abs(y - y_min) < edge_threshold * y_range or
                    abs(y - y_max) < edge_threshold * y_range):
                regions['edge'].append(ch)
            else:
                regions['center'].append(ch)

        # Print summary
        print('\n📊 Region Sizes:')
        for region_name, indices in regions.items():
            print(f"  {region_name:20s}: {len(indices):4d} channels")

        return regions

    def visualize_quadrants(channel_coords, channel_mapping, regions, save_folder, condition_label):
        """Visualize quadrant definitions"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()

        num_channels = channel_coords.shape[0]

        # Plot 1: Basic layout
        ax = axes[0]
        scatter = ax.scatter(channel_coords[:, 0], channel_coords[:, 1],
                             c=np.arange(num_channels), cmap='jet', s=20, alpha=0.7)
        plt.colorbar(scatter, ax=ax, label='Channel #')
        ax.set_title('All 4000 Channels (colored by index)')
        ax.set_xlabel('X position (μm)')
        ax.set_ylabel('Y position (μm)')
        ax.axis('equal')
        ax.grid(True, alpha=0.3)

        # Plot 2: Four quadrants
        ax = axes[1]
        colors = ['red', 'blue', 'green', 'purple']
        quadrant_names = ['Q1_top_left', 'Q2_top_right', 'Q3_bottom_left', 'Q4_bottom_right']

        for q_name, color in zip(quadrant_names, colors):
            idx = regions[q_name]
            if len(idx) > 0:
                ax.scatter(channel_coords[idx, 0], channel_coords[idx, 1],
                           c=color, label=q_name, s=20, alpha=0.7)

        ax.set_title('Four Quadrants (by row/col)')
        ax.set_xlabel('X position (μm)')
        ax.set_ylabel('Y position (μm)')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.axis('equal')
        ax.grid(True, alpha=0.3)

        # Plot 3: Top vs Bottom half
        ax = axes[2]
        ax.scatter(channel_coords[regions['top_half_rows'], 0],
                   channel_coords[regions['top_half_rows'], 1],
                   c='orange', label='Top half (rows 0-31)', s=20, alpha=0.7)
        ax.scatter(channel_coords[regions['bottom_half_rows'], 0],
                   channel_coords[regions['bottom_half_rows'], 1],
                   c='cyan', label='Bottom half (rows 32-63)', s=20, alpha=0.7)
        ax.set_title('Top vs Bottom Half')
        ax.set_xlabel('X position (μm)')
        ax.set_ylabel('Y position (μm)')
        ax.legend()
        ax.axis('equal')
        ax.grid(True, alpha=0.3)

        # Plot 4: Left vs Right half
        ax = axes[3]
        ax.scatter(channel_coords[regions['left_half_cols'], 0],
                   channel_coords[regions['left_half_cols'], 1],
                   c='pink', label='Left half (cols 0-31)', s=20, alpha=0.7)
        ax.scatter(channel_coords[regions['right_half_cols'], 0],
                   channel_coords[regions['right_half_cols'], 1],
                   c='lightgreen', label='Right half (cols 32-63)', s=20, alpha=0.7)
        ax.set_title('Left vs Right Half')
        ax.set_xlabel('X position (μm)')
        ax.set_ylabel('Y position (μm)')
        ax.legend()
        ax.axis('equal')
        ax.grid(True, alpha=0.3)

        # Plot 5: Center vs Edge
        ax = axes[4]
        ax.scatter(channel_coords[regions['edge'], 0],
                   channel_coords[regions['edge'], 1],
                   c='gray', label='Edge', s=20, alpha=0.7)
        ax.scatter(channel_coords[regions['center'], 0],
                   channel_coords[regions['center'], 1],
                   c='gold', label='Center', s=20, alpha=0.7)
        ax.set_title('Center vs Edge')
        ax.set_xlabel('X position (μm)')
        ax.set_ylabel('Y position (μm)')
        ax.legend()
        ax.axis('equal')
        ax.grid(True, alpha=0.3)

        # Plot 6: Far corners
        ax = axes[5]
        far_colors = ['darkred', 'darkblue', 'darkgreen', 'purple']
        far_names = ['far_top_left', 'far_top_right', 'far_bottom_left', 'far_bottom_right']

        for f_name, color in zip(far_names, far_colors):
            idx = regions[f_name]
            if len(idx) > 0:
                ax.scatter(channel_coords[idx, 0], channel_coords[idx, 1],
                           c=color, label=f_name, s=50, alpha=0.8, edgecolors='black')

        ax.set_title('Far Corners (extreme long-range)')
        ax.set_xlabel('X position (μm)')
        ax.set_ylabel('Y position (μm)')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.axis('equal')
        ax.grid(True, alpha=0.3)

        plt.suptitle(f'Spatial Quadrants - {condition_label}', fontsize=16, fontweight='bold')
        plt.tight_layout()

        # Save
        save_path = os.path.join(save_folder, f'spatial_quadrants_{condition_label}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        return fig

    def save_spatial_regions(channel_coords, channel_mapping, regions, save_folder, condition_label):
        """Save spatial region definitions"""
        spatial_data = {
            'channel_coords': channel_coords,
            'channel_mapping': channel_mapping,
            'regions': regions,
            'grid_size': 64,
            'pitch': 42,
            'num_channels': channel_coords.shape[0]
        }

        # Save as pickle
        pickle_file = os.path.join(save_folder, f'spatial_regions_{condition_label}.pkl')
        with open(pickle_file, 'wb') as f:
            pickle.dump(spatial_data, f)

        # Save as NPZ
        npz_file = os.path.join(save_folder, f'spatial_regions_{condition_label}.npz')

        regions_dict = {}
        for key, value in regions.items():
            regions_dict[key] = np.array(value)

        np.savez_compressed(npz_file,
                            channel_coords=channel_coords,
                            **regions_dict)

        print(f"\n✅ Spatial regions saved:")
        print(f"   - Pickle: {pickle_file}")
        print(f"   - NPZ: {npz_file}")

        return spatial_data

    # ===== NOW USE THE FUNCTIONS =====
    print("\n" + "=" * 60)
    print("SPATIAL REGION DEFINITION")
    print("=" * 60)

    # Create layout (using your num_channels_use parameter)
    channel_coords, all_coords, channel_mapping = create_3brain_layout_4000ch(
        num_channels_use=num_channels_use
    )

    # Define quadrants
    regions = define_quadrants_4000ch(channel_coords, channel_mapping)

    # Visualize
    fig = visualize_quadrants(channel_coords, channel_mapping, regions,
                              results_folder, condition_label)
    plt.close(fig)

    # Save for later use
    spatial_data = save_spatial_regions(channel_coords, channel_mapping, regions,
                                        results_folder, condition_label)


    # ==================== PSD FOR ALL CHANNELS ====================
    print("\nComputing PSD for all channels...")

    win_sec = 2
    win_samples = int(win_sec * fs)
    noverlap = int(0.5 * win_samples)
    nfft = int(2 ** np.ceil(np.log2(win_samples)))
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    max_freq = 500
    idx_plot = freqs <= max_freq

    Pxx_all = np.zeros((len(freqs), num_channels))

    for ch in range(num_channels):
        signal_ch = trace_uV[ch, :]

        # Only detrend - NO notch filter
        signal_ch = signal.detrend(signal_ch)

        # Compute PSD using Welch method
        freqs_ch, Pxx = signal.welch(signal_ch, fs=fs, window='hann',
                                     nperseg=win_samples, noverlap=noverlap,
                                     nfft=nfft, scaling='density')
        Pxx_all[:, ch] = Pxx

        if (ch + 1) % 50 == 0 or ch == num_channels - 1:
            print(f'  ... done {ch + 1}/{num_channels}')

    # Plot PSD (0-500 Hz)
    plt.figure(figsize=(10, 6))
    for ch in range(num_channels):
        plt.semilogy(freqs[idx_plot], Pxx_all[idx_plot, ch], linewidth=0.8, alpha=0.7)

    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power / Frequency ($\mu V^2$/Hz)')
    plt.title(f'PSD of All Channels (0-500 Hz) - {condition_label}')
    plt.grid(True)
    plt.box(True)
    plt.xlim([0, max_freq])
    plt.ylim([1e-8, 1e2])  # Adjust based on your data
    plt.tight_layout()

    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'psd_{condition_label}.png')  # <-- Add condition label
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    print('✅ PSD computation complete!')

    # Optional: Save PSD results
    # ========== CHANGE THIS LINE ==========
    psd_output_file = os.path.join(save_folder, f'psd_results_{condition_label}.mat')
    savemat(psd_output_file, {
        'Pxx_all': Pxx_all,
        'freqs': freqs,
        'fs': fs,
        'channel_indices': np.arange(num_channels) + 1  # 1-based indexing for MATLAB compatibility
    }, do_compression=True)
    print(f'PSD results saved to: {psd_output_file}')

    # %% Continue from disk-stored data (low RAM)
    # ✅ FIX: Load from the correct HDF5 file, NOT .mat
    # ========== CHANGE THIS LINE ==========
    # This line appears to be redundant - the file was already loaded above
    # I'm keeping it but updating the path

    #output_file = '/home/s.tesema1/temp_brw/trace_uV_cleaned.mat'  # Updated for server
    # ======================================

    h5_file_to_load = output_file.replace('.mat', '.h5')  # But load the .h5 version

    # Load using h5py, not loadmat
    with h5py.File(h5_file_to_load, 'r') as f_load:
        trace_uV = f_load['trace_uV'][:]
        fs = f_load.attrs['fs']

    # Get dimensions
    num_channels = trace_uV.shape[0]  # Should be 1000
    num_samples = trace_uV.shape[1]  # Should be 1e6

    # Time vector
    t = np.arange(num_samples) / fs

    # Select a channel to plot
    channel_idx = 9  # Python uses 0-based indexing (so 9 = channel 10 in MATLAB)

    # Get the trace
    trace = trace_uV[channel_idx, :]

    # Apply detrend only (no 50 Hz notch filter)
    trace_detrended = signal.detrend(trace)

    # Bandpass filter for spike potentials (300-7000 Hz)
    b, a = signal.butter(4, [300, 7000], btype='bandpass', fs=fs)
    trace_filtered = signal.filtfilt(b, a, trace_detrended)
    trace_final_for_plotting = signal.detrend(trace_filtered)

    # Plot 1: Final processed trace
    # ========== CHANGE THIS LINE ==========
    save_folder = '/home/s.tesema1/figures_and_results'  # Updated for server
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    plt.figure(figsize=(12, 4))
    plt.plot(t, trace_final_for_plotting)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (µV)')
    plt.ylim([-40, 40])
    plt.xlim([0, 0.02])
    plt.title(f'Channel {channel_idx + 1} Trace (Filtered 300-7000 Hz)')
    plt.grid(True)
    plt.tight_layout()

    full_path = os.path.join(save_folder, 'trace_final_c9.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Plot 2: Basic trace (raw data)
    plt.figure(figsize=(12, 4))
    plt.plot(t, trace)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (µV)')
    plt.ylim([-40, 100])
    plt.xlim([0, 0.02])
    plt.title(f'Channel {channel_idx + 1} Raw Trace')
    plt.grid(True)
    plt.tight_layout()

    full_path = os.path.join(save_folder, 'trace_basic_c9.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Plot 3: Detrended trace (no filtering)
    plt.figure(figsize=(12, 4))
    plt.plot(t, trace_detrended)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (µV)')
    plt.ylim([-40, 40])
    plt.xlim([0, 0.02])
    plt.title(f'Channel {channel_idx + 1} Detrended Trace')
    plt.grid(True)
    plt.tight_layout()

    full_path = os.path.join(save_folder, 'trace_detrended_c9.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    print('✅ Processing complete without 50 Hz notch filter!')
    # ==================== PSD FOR ALL CHANNELS ====================
    print("\nComputing PSD for all channels...")

    win_sec = 2
    win_samples = int(win_sec * fs)
    noverlap = int(0.5 * win_samples)
    nfft = int(2 ** np.ceil(np.log2(win_samples)))
    freqs = np.fft.rfftfreq(nfft, 1 / fs)
    max_freq = 500
    idx_plot = freqs <= max_freq

    Pxx_all = np.zeros((len(freqs), num_channels))

    for ch in range(num_channels):
        signal_ch = trace_uV[ch, :]

        # Only detrend - NO notch filter
        signal_ch = signal.detrend(signal_ch)

        # Compute PSD using Welch method
        freqs_ch, Pxx = signal.welch(signal_ch, fs=fs, window='hann',
                                     nperseg=win_samples, noverlap=noverlap,
                                     nfft=nfft, scaling='density')
        Pxx_all[:, ch] = Pxx

        if (ch + 1) % 50 == 0 or ch == num_channels - 1:
            print(f'  ... done {ch + 1}/{num_channels}')

    # Plot PSD (0-500 Hz)
    plt.figure(figsize=(10, 6))
    for ch in range(num_channels):
        plt.semilogy(freqs[idx_plot], Pxx_all[idx_plot, ch], linewidth=0.8, alpha=0.7)

    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power / Frequency ($\mu V^2$/Hz)')
    plt.title(f'PSD of All Channels (0-500 Hz) - {condition_label}')
    plt.grid(True)
    plt.box(True)
    plt.xlim([0, max_freq])
    plt.ylim([1e-8, 1e2])  # Adjust based on your data
    plt.tight_layout()

    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'psd_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    print('✅ PSD computation complete!')

    # Optional: Save PSD results
    # ========== CHANGE THIS LINE ==========
    psd_output_file = os.path.join(save_folder, f'psd_results_{condition_label}.mat')
    savemat(psd_output_file, {
        'Pxx_all': Pxx_all,
        'freqs': freqs,
        'fs': fs,
        'channel_indices': np.arange(num_channels) + 1  # 1-based indexing for MATLAB compatibility
    }, do_compression=True)
    print(f'PSD results saved to: {psd_output_file}')

    # ==================== THETA POWER (4–8 Hz) ====================
    print("\nAnalyzing theta power...")
    theta_band = [4, 8]
    theta_mask = (freqs >= theta_band[0]) & (freqs <= theta_band[1])

    if np.any(theta_mask):
        theta_power_per_ch = np.mean(Pxx_all[theta_mask, :], axis=0)  # shape: 1000,
        avg_theta_power = np.mean(theta_power_per_ch)
        print(f'Average theta (4-8 Hz) power across channels: {avg_theta_power:.2e} µV²/Hz')

        # Additional: Plot theta power distribution
        plt.figure(figsize=(10, 6))
        plt.bar(range(1, num_channels + 1), theta_power_per_ch)
        plt.xlabel('Channel')
        plt.ylabel('Theta Power (µV²/Hz)')
        plt.title(f'Theta (4-8 Hz) Power Distribution Across Channels - {condition_label}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # ========== CHANGE THIS LINE ==========
        full_path = os.path.join(save_folder, f'theta_distribution_{condition_label}.png')
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        plt.show()
    else:
        warnings.warn('No frequency bins in theta band.')

    # ==================== SPECTROGRAM FOR ONE CHANNEL ====================
    print("\nGenerating spectrogram...")
    target_ch = channel_idx  # Using channel_idx from your script (which is 9)
    signal_spec = trace_uV[target_ch, :].copy()
    signal_spec = signal.detrend(signal_spec)

    # NO notch filter here either

    # Spectrogram parameters
    win_sec_spec = 1
    win_samples_spec = int(win_sec_spec * fs)
    noverlap_spec = int(0.75 * win_samples_spec)
    nfft_spec = max(256, int(2 ** np.ceil(np.log2(win_samples_spec))))

    # Compute spectrogram
    freqs_spec, times_spec, Sxx = signal.spectrogram(
        signal_spec, fs=fs, window='hann',
        nperseg=win_samples_spec, noverlap=noverlap_spec,
        nfft=nfft_spec, scaling='density', mode='psd'
    )

    # Convert to dB
    P_spec_dB = 10 * np.log10(Sxx + np.finfo(float).eps)

    # Limit to 500 Hz for plotting
    max_freq_spec = 500
    freq_mask_spec = freqs_spec <= max_freq_spec
    F_plot = freqs_spec[freq_mask_spec]
    P_plot_dB = P_spec_dB[freq_mask_spec, :]

    # Calculate percentile limits for color scaling
    lowPct = np.percentile(P_plot_dB, 2)
    highPct = np.percentile(P_plot_dB, 98)

    # Plot spectrogram
    plt.figure(figsize=(12, 8))
    plt.pcolormesh(times_spec, F_plot, P_plot_dB, shading='gouraud', cmap='jet')
    plt.xlabel('Time (s)')
    plt.ylabel('Frequency (Hz)')
    plt.title(f'Spectrogram (0-500 Hz) - Channel {target_ch + 1} - {condition_label}')
    plt.colorbar(label='Power/Frequency (dB)')
    plt.clim(lowPct, highPct)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'spectral_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    print('✅ Spectrogram complete!')

    # %% === 3. Theta Power Over Time (for target channel) ===
    theta_mask_spec = (freqs_spec >= 4) & (freqs_spec <= 8)

    if np.any(theta_mask_spec):
        # Extract theta band power
        theta_power_time = np.mean(Sxx[theta_mask_spec, :], axis=0)
        theta_power_time_dB = 10 * np.log10(theta_power_time + np.finfo(float).eps)

        # Plot theta power over time
        plt.figure(figsize=(12, 5))
        plt.plot(times_spec, theta_power_time_dB, 'b-', linewidth=1.5)
        plt.xlabel('Time (s)')
        plt.ylabel('Theta Power (dB re 1 µV²/Hz)')
        plt.title(f'Theta Band (4-8 Hz) Power Over Time - Ch {target_ch + 1} - {condition_label}')
        plt.grid(True)
        plt.tight_layout()

        # ========== CHANGE THIS LINE ==========
        full_path = os.path.join(save_folder, f'theta_power_{condition_label}.png')
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        plt.show()

        # Also plot histogram of theta power
        plt.figure(figsize=(10, 5))
        plt.hist(theta_power_time_dB, bins=50, edgecolor='black', alpha=0.7)
        plt.xlabel('Theta Power (dB)')
        plt.ylabel('Count')
        plt.title(f'Distribution of Theta Power - Ch {target_ch + 1} - {condition_label}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # ========== CHANGE THIS LINE ==========
        full_path = os.path.join(save_folder, f'theta_histogram_{condition_label}.png')
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        plt.show()

    # %% === 4. Optional: Average Spectrum (across time, for target channel) ===
    avg_spectrum = np.mean(Sxx, axis=1)

    plt.figure(figsize=(10, 6))
    plt.semilogy(freqs_spec[freqs_spec <= 1000], avg_spectrum[freqs_spec <= 1000])
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Average Power (µV²/Hz)')
    plt.title(f'Average Spectrum (0-1000 Hz) - {condition_label}')
    plt.grid(True)
    plt.tight_layout()

    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'AVg_spec_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # %% === 5. PSD with Bandpass Filter (300-3000 Hz) ===
    # Recalculate PSD with bandpass filtering
    win_sec = 2
    win_samples = int(win_sec * fs)
    noverlap = int(0.5 * win_samples)
    nfft = int(2 ** np.ceil(np.log2(win_samples)))

    # Get frequency vector
    freqs_psd = np.fft.rfftfreq(nfft, 1 / fs)
    max_freq_plot = 500
    idx_plot_psd = freqs_psd <= max_freq_plot

    # Preallocate PSD matrix
    Pxx_all_bp = np.zeros((len(freqs_psd), num_channels))

    # Design bandpass filter (300-3000 Hz, 4th order Butterworth)
    b_bp, a_bp = signal.butter(4, [300, 3000], btype='bandpass', fs=fs)

    print('Computing PSD with bandpass filter (300-3000 Hz)...')

    for ch in range(num_channels):
        signal_ch = trace_uV[ch, :].copy()

        # Detrend
        signal_ch = signal.detrend(signal_ch)

        # Apply bandpass filter
        signal_ch = signal.filtfilt(b_bp, a_bp, signal_ch)

        # Compute PSD
        freqs_ch, Pxx = signal.welch(signal_ch, fs=fs, window='hann',
                                     nperseg=win_samples, noverlap=noverlap,
                                     nfft=nfft, scaling='density')
        Pxx_all_bp[:, ch] = Pxx

        if (ch + 1) % 50 == 0 or ch == num_channels - 1:
            print(f'  ... done {ch + 1}/{num_channels}')

    # Plot PSD (300-500 Hz - note your MATLAB code shows 300 to max_freq)
    plt.figure(figsize=(10, 6))
    for ch in range(num_channels):
        plt.semilogy(freqs_psd[idx_plot_psd], Pxx_all_bp[idx_plot_psd, ch],
                     linewidth=0.8, alpha=0.7)

    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power / Frequency (µV²/Hz)')
    plt.title(f'PSD of All Channels (300-500 Hz) with Bandpass Filter - {condition_label}')
    plt.grid(True)
    plt.box(True)
    plt.xlim([300, max_freq_plot])
    plt.tight_layout()

    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'plot_to_500_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # %% === 6. Spike Detection and Analysis ===
    # Calculate total time
    total_time_sec = num_samples / fs
    print(f'Total recording time: {total_time_sec:.1f} seconds')

    # Select channel for spike detection
    ch_spike = 9  # Python 0-based (channel 10 in MATLAB)
    signal_raw_spike = trace_uV[ch_spike, :].copy()

    # Preprocessing
    signal_detrended = signal.detrend(signal_raw_spike, type='constant')

    # Apply bandpass filter (300-3000 Hz)
    signal_filtered_spike = signal.filtfilt(b_bp, a_bp, signal_detrended)

    # Spike detection
    sd_factor = -4
    threshold = sd_factor * np.std(signal_filtered_spike)
    spike_indices = np.where(signal_filtered_spike < threshold)[0]

    # Apply refractory period (2 ms)
    refractory_period_ms = 2
    refractory_samples = int(refractory_period_ms * fs / 1000)

    true_spike_indices = []
    if len(spike_indices) > 0:
        true_spike_indices.append(spike_indices[0])
        for idx in spike_indices[1:]:
            if idx - true_spike_indices[-1] > refractory_samples:
                true_spike_indices.append(idx)

    true_spike_indices = np.array(true_spike_indices)
    spike_times = true_spike_indices / fs

    print(f'Channel {ch_spike + 1}: Found {len(true_spike_indices)} spikes in {total_time_sec:.1f} seconds.')
    print(f'Mean firing rate: {len(true_spike_indices) / total_time_sec:.2f} Hz')

    # Plot full trace with spikes
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # Top: Full filtered trace
    axes[0].plot(t, signal_filtered_spike, color=[0.1, 0.1, 0.4], linewidth=0.6)
    if len(true_spike_indices) > 0:
        axes[0].plot(spike_times, signal_filtered_spike[true_spike_indices],
                     'r.', markersize=8)
    axes[0].axhline(y=threshold, color='r', linestyle='--', alpha=0.7, label='Threshold')
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Voltage (µV)')
    axes[0].set_title(
        f'Full Trace ({total_time_sec:.1f} s) - Channel {ch_spike + 1} with {len(true_spike_indices)} Spikes - {condition_label}')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    # Bottom: Raster plot
    axes[1].eventplot(spike_times if len(spike_times) > 0 else [],
                      colors='black', lineoffsets=1, linelengths=0.8)
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Channel')
    axes[1].set_yticks([1])
    axes[1].set_yticklabels([f'Ch {ch_spike + 1}'])
    axes[1].set_title('Spike Raster')
    axes[1].set_ylim([0.5, 1.5])
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'signal_filtered_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # %% === 7. Raster Plot for All Channels ===
    num_channels_raster = 4000  # As per your MATLAB code
    print(f'Detecting spikes in {num_channels_raster} channels...')

    # Pre-allocate list for spike times
    spike_times_all = []

    # Define refractory period (if not already defined)
    refractory_period_ms = 2
    refractory_samples = int(refractory_period_ms * fs / 1000)

    for ch in range(num_channels_raster):
        signal_ch = trace_uV[ch, :].copy()

        # Preprocess - NO notch filter
        signal_ch = signal.detrend(signal_ch, type='constant')

        # Spike detection
        threshold_ch = -4 * np.std(signal_ch)
        spike_indices_ch = np.where(signal_ch < threshold_ch)[0]

        # Apply refractory period
        if len(spike_indices_ch) > 0:
            true_indices_ch = [spike_indices_ch[0]]
            for idx in spike_indices_ch[1:]:
                if idx - true_indices_ch[-1] > refractory_samples:
                    true_indices_ch.append(idx)
            spike_times_ch = np.array(true_indices_ch) / fs
        else:
            spike_times_ch = np.array([])

        spike_times_all.append(spike_times_ch)

        if (ch + 1) % 50 == 0 or ch == num_channels_raster - 1:
            print(f'  ... done {ch + 1}/{num_channels_raster}')

    # Plot raster for all channels
    plt.figure(figsize=(14, 10))

    # Create raster plot
    for ch in range(num_channels_raster):
        if len(spike_times_all[ch]) > 0:
            plt.plot(spike_times_all[ch], np.ones_like(spike_times_all[ch]) * (ch + 1),
                     'k.', markersize=3, alpha=0.7)

    plt.gca().invert_yaxis()  # Reverse Y-axis so Ch 1 is at bottom
    plt.xlabel('Time (s)')
    plt.ylabel('Channel')
    plt.title(f'Spike Raster Plot - First {num_channels_raster} Channels - {condition_label}')
    plt.grid(True, alpha=0.3)

    # Set y-ticks
    yticks = np.arange(1, num_channels_raster + 1, 50)
    plt.yticks(yticks, [str(i) for i in yticks])

    plt.xlim([0, t[-1]])
    plt.tight_layout()

    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'spike_raster_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    print('✅ Raster plot complete!')

    # %% === 8. Single Spike Waveforms ===
    if len(true_spike_indices) > 0:
        window_ms = 3
        window_samples = int(window_ms * fs / 1000)

        # Collect aligned spike waveforms
        aligned_spikes = []

        # Process first 10 spikes (or all if less than 10)
        n_spikes_to_plot = min(10, len(true_spike_indices))

        for i in range(n_spikes_to_plot):
            idx = true_spike_indices[i]

            # Check bounds
            if idx - window_samples >= 0 and idx + window_samples < len(signal_filtered_spike):
                # Extract snippet
                snippet = signal_filtered_spike[idx - window_samples:idx + window_samples + 1]

                # Find minimum within ±1 ms
                search_window_ms = 1
                search_samples = int(search_window_ms * fs / 1000)
                search_start = max(0, window_samples - search_samples)
                search_end = min(len(snippet), window_samples + search_samples + 1)

                search_segment = snippet[search_start:search_end]
                min_idx_local = np.argmin(search_segment)
                min_idx_global = search_start + min_idx_local

                # Align to minimum
                shift = window_samples - min_idx_global

                if shift >= 0:
                    aligned = np.zeros(2 * window_samples + 1)
                    aligned[:len(snippet) - shift] = snippet[shift:]
                else:
                    aligned = np.zeros(2 * window_samples + 1)
                    aligned[-shift:] = snippet[:len(snippet) + shift]

                aligned_spikes.append(aligned)

        if aligned_spikes:
            aligned_spikes = np.array(aligned_spikes)

            # Time vector in ms
            t_wave = np.arange(-window_samples, window_samples + 1) / fs * 1000

            # Plot individual spikes and average
            plt.figure(figsize=(12, 6))

            # Plot individual spikes
            for i in range(aligned_spikes.shape[0]):
                plt.plot(t_wave, aligned_spikes[i, :], 'b-', linewidth=0.5, alpha=0.5)

            # Plot average
            avg_spike = np.mean(aligned_spikes, axis=0)
            plt.plot(t_wave, avg_spike, 'r-', linewidth=3, label='Average')

            plt.xlabel('Time (ms)')
            plt.ylabel('Voltage (µV)')
            plt.title(
                f'First {n_spikes_to_plot} Spike Waveforms + Average (Channel {ch_spike + 1}) - {condition_label}')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            # ========== CHANGE THIS LINE ==========
            full_path = os.path.join(save_folder, f'single_spike_{condition_label}.png')
            plt.savefig(full_path, dpi=300, bbox_inches='tight')
            plt.show()

            # Additional analysis: Spike width and amplitude
            spike_widths = []
            spike_amplitudes = []

            for spike in aligned_spikes:
                # Find peak (minimum) and zero crossings
                peak_idx = np.argmin(spike)
                peak_amplitude = spike[peak_idx]

                # Find width at half amplitude
                half_amplitude = peak_amplitude / 2
                left_idx = np.where(spike[:peak_idx] > half_amplitude)[0]
                right_idx = np.where(spike[peak_idx:] > half_amplitude)[0]

                if len(left_idx) > 0 and len(right_idx) > 0:
                    width = (right_idx[0] + peak_idx - left_idx[-1]) / fs * 1000  # in ms
                    spike_widths.append(width)
                    spike_amplitudes.append(-peak_amplitude)  # Convert to positive

            if spike_widths:
                print(f'Average spike width: {np.mean(spike_widths):.2f} ± {np.std(spike_widths):.2f} ms')
                print(f'Average spike amplitude: {np.mean(spike_amplitudes):.2f} ± {np.std(spike_amplitudes):.2f} µV')

                # Plot spike statistics
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))

                axes[0].hist(spike_widths, bins=20, edgecolor='black', alpha=0.7)
                axes[0].set_xlabel('Spike Width (ms)')
                axes[0].set_ylabel('Count')
                axes[0].set_title('Spike Width Distribution')
                axes[0].grid(True, alpha=0.3)

                axes[1].hist(spike_amplitudes, bins=20, edgecolor='black', alpha=0.7)
                axes[1].set_xlabel('Spike Amplitude (µV)')
                axes[1].set_ylabel('Count')
                axes[1].set_title('Spike Amplitude Distribution')
                axes[1].grid(True, alpha=0.3)

                plt.tight_layout()
                # ========== CHANGE THIS LINE ==========
                full_path = os.path.join(save_folder, f'spike_statistics_{condition_label}.png')
                plt.savefig(full_path, dpi=300, bbox_inches='tight')
                plt.show()

    print('✅ All analyses complete!')

    # Save analysis results
    analysis_results = {
        'spike_times_all': spike_times_all,
        'theta_power_per_ch': theta_power_per_ch if 'theta_power_per_ch' in locals() else None,
        'Pxx_all_bp': Pxx_all_bp,
        'freqs_psd': freqs_psd,
        'aligned_spikes': aligned_spikes if 'aligned_spikes' in locals() else None,
        'spike_statistics': {
            'widths': spike_widths if 'spike_widths' in locals() else [],
            'amplitudes': spike_amplitudes if 'spike_amplitudes' in locals() else []
        }
    }
    # %% AVERAGE SPIKE SHAPE ACROSS MULTIPLE CHANNELS
    # Load from HDF5 instead of .mat — using your existing variable `output_file`
    h5_file_path = output_file.replace('.mat', '.h5')
    with h5py.File(h5_file_path, 'r') as f_load:
        trace_uV = f_load['trace_uV'][:]
        fs = f_load.attrs['fs']

    num_channels = 4000
    ch_list = list(range(num_channels))  # 0-based indexing

    # Filter design (same as before - bandpass 300-2000 Hz)
    b_bp_avg, a_bp_avg = signal.butter(4, [300, 2000], btype='bandpass', fs=fs)

    # Spike extraction settings
    window_ms = 3
    window_samples = int(window_ms * fs / 1000)
    t_wave = np.arange(-window_samples, window_samples + 1) / fs * 1000

    max_spikes_per_ch = 5  # limit to reduce memory
    all_snippets = []  # will grow — but controlled

    print(f'Extracting spikes from {len(ch_list)} channels...')

    for ch_idx, ch in enumerate(ch_list):
        # Load and preprocess
        signal_raw = trace_uV[ch, :].copy()
        signal_processed = signal.detrend(signal_raw, type='constant')
        signal_processed = signal.filtfilt(b_bp_avg, a_bp_avg, signal_processed)

        # Detect spikes
        threshold = -5 * np.std(signal_processed)
        spike_indices = np.where(signal_processed < threshold)[0]

        if len(spike_indices) == 0:
            continue

        # Enforce refractory period (2 ms)
        refractory_samples = int(2 * fs / 1000)
        true_spikes = [spike_indices[0]]

        for idx in spike_indices[1:]:
            if idx - true_spikes[-1] > refractory_samples:
                true_spikes.append(idx)

        true_spikes = np.array(true_spikes)

        # Take up to max_spikes_per_ch (skip if too close to edge)
        n_use = min(max_spikes_per_ch, len(true_spikes))
        spikes_added = 0

        for i in range(n_use):
            idx = true_spikes[i]

            # Check bounds
            if idx <= window_samples or idx >= len(signal_processed) - window_samples:
                continue  # skip edge spikes

            # Extract snippet
            snippet = signal_processed[idx - window_samples:idx + window_samples + 1]

            # Align to peak in ±1.5 ms window
            search_samples = int(1.5 * fs / 1000)
            s_start = max(0, window_samples - search_samples)
            s_end = min(len(snippet), window_samples + search_samples + 1)

            search_segment = snippet[s_start:s_end]
            min_idx_local = np.argmin(search_segment)
            min_idx_global = s_start + min_idx_local

            # Re-align to center
            aligned = np.zeros(2 * window_samples + 1)
            shift = window_samples - min_idx_global  # Note: different calculation than MATLAB

            if shift >= 0:
                aligned[:len(snippet) - shift] = snippet[shift:]
            else:
                aligned[-shift:] = snippet[:len(snippet) + shift]

            all_snippets.append(aligned)
            spikes_added += 1

        if (ch + 1) % 50 == 0:
            print(f'  ... done channel {ch + 1} (added {spikes_added} spikes)')

    # Compute grand average
    if len(all_snippets) == 0:
        print('Error: No valid spikes found across channels.')
    else:
        all_snippets_array = np.array(all_snippets)
        grand_avg = np.mean(all_snippets_array, axis=0)
        grand_sem = np.std(all_snippets_array, axis=0, ddof=1) / np.sqrt(len(all_snippets_array))

        # Plot grand average spike shape
        plt.figure(figsize=(10, 6))
        plt.plot(t_wave, grand_avg, 'b-', linewidth=2)
        plt.fill_between(t_wave,
                         grand_avg - grand_sem,
                         grand_avg + grand_sem,
                         color='b', alpha=0.2)
        plt.xlabel('Time (ms)')
        plt.ylabel('Voltage (µV)')
        plt.title(
            f'Grand Average Spike Shape — {len(ch_list)} Channels, {len(all_snippets_array)} Spikes - {condition_label}')
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        plt.xlim([-2, 2])
        plt.tight_layout()

        # ========== CHANGE THIS LINE ==========
        full_path = os.path.join(save_folder, f'average_spike_{condition_label}.png')
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        plt.show()

        # Save average spike data
        spike_data = {
            't_wave': t_wave,
            'grand_avg': grand_avg,
            'grand_sem': grand_sem,
            'all_snippets': all_snippets_array,
            'n_channels': len(ch_list),
            'n_spikes': len(all_snippets_array)
        }

        # ========== CHANGE THIS LINE ==========
        np.save(os.path.join(save_folder, f'average_spike_data_{condition_label}.npy'), spike_data)
        print(f'Average spike data saved with {len(all_snippets_array)} spikes')

    # %% INTERSPIKE INTERVAL (ISI) FOR ALL CHANNELS
    if 'spike_times_all' not in locals():
        print("Computing spike times for ISI analysis...")
        spike_times_all = []
        num_channels_isi = 4000  # SAME

        # SAME filter
        b_bp, a_bp = signal.butter(4, [300, 2000], btype='bandpass', fs=fs)

        refractory_samples = int(2 * fs / 1000)
        align_samples = int(1.5 * fs / 1000)  # NEW: peak alignment window

        for ch in range(num_channels_isi):
            signal_raw = trace_uV[ch, :].copy()

            # 1. SAME detrend
            signal_ch = signal.detrend(signal_raw, type='constant')

            # 2. SAME bandpass
            signal_ch = signal.filtfilt(b_bp, a_bp, signal_ch)

            # ❗ FIX 1: SAME threshold as MATLAB
            threshold_ch = -5 * np.std(signal_ch)

            # SAME threshold crossings
            spike_indices_ch = np.where(signal_ch < threshold_ch)[0]

            # SAME refractory logic
            if len(spike_indices_ch) > 0:
                true_indices_ch = [spike_indices_ch[0]]
                for idx in spike_indices_ch[1:]:
                    if idx - true_indices_ch[-1] > refractory_samples:
                        true_indices_ch.append(idx)

                # ❗ FIX 2: ALIGN TO LOCAL MINIMUM (MATLAB behavior)
                aligned_indices = []
                for idx in true_indices_ch:
                    start = max(0, idx - align_samples)
                    end = min(len(signal_ch), idx + align_samples)
                    local_min = start + np.argmin(signal_ch[start:end])
                    aligned_indices.append(local_min)

                spike_times_ch = np.array(aligned_indices) / fs
            else:
                spike_times_ch = np.array([])

            spike_times_all.append(spike_times_ch)

            if (ch + 1) % 20 == 0:
                print(f'  Channel {ch + 1}: {len(spike_times_ch)} spikes detected')

    # Compute ISI for each channel
    ISI_all = []
    total_spikes = 0

    print(f'\nComputing ISI for {len(spike_times_all)} channels...')

    for ch_idx, spike_times_ch in enumerate(spike_times_all):
        if len(spike_times_ch) < 2:  # Need at least 2 spikes for ISI
            ISI_all.append(np.array([]))
        else:
            ISI_ch = np.diff(spike_times_ch) * 1000  # Convert to ms immediately
            ISI_all.append(ISI_ch)
            total_spikes += len(spike_times_ch)

            # Debug: Print stats for first few channels
            if ch_idx < 5 and len(ISI_ch) > 0:
                print(f'  Channel {ch_idx + 1}: {len(spike_times_ch)} spikes, '
                      f'ISI mean={np.mean(ISI_ch):.1f} ms, '
                      f'median={np.median(ISI_ch):.1f} ms')

    print(f'✅ ISI computed. Total spikes: {total_spikes}')

    # Combine all ISIs into one array
    all_ISIs_ms = np.array([])  # Start empty

    for ISI_ch in ISI_all:
        if len(ISI_ch) > 0:
            all_ISIs_ms = np.concatenate([all_ISIs_ms, ISI_ch])

    print(f'Total ISIs: {len(all_ISIs_ms):,}')

    # IMPORTANT: Apply the same filtering as MATLAB
    all_ISIs_ms_clean = all_ISIs_ms[all_ISIs_ms <= 2000]

    # Also apply lower bound like MATLAB does with log scale (xlim([1, 2000]))
    # But for statistics, use the clean data
    print(f'\nISI Statistics (0-2000 ms range):')
    print(f'  Total ISIs in range: {len(all_ISIs_ms_clean):,}')
    print(f'  ISIs > 2000 ms: {np.sum(all_ISIs_ms > 2000):,}')

    # Compute statistics - SAME as MATLAB
    mean_ISI = np.mean(all_ISIs_ms_clean)
    median_ISI = np.median(all_ISIs_ms_clean)
    std_ISI = np.std(all_ISIs_ms_clean)

    print(f'\n📊 Final Statistics:')
    print(f'  Mean: {mean_ISI:.1f} ms')
    print(f'  Median: {median_ISI:.1f} ms')
    print(f'  Std: {std_ISI:.1f} ms')
    print(f'  Min: {np.min(all_ISIs_ms_clean):.1f} ms')
    print(f'  Max: {np.max(all_ISIs_ms_clean):.1f} ms')
    print(f'  25th percentile: {np.percentile(all_ISIs_ms_clean, 25):.1f} ms')
    print(f'  75th percentile: {np.percentile(all_ISIs_ms_clean, 75):.1f} ms')

    # Plot ISI Distribution - MATCH MATLAB FORMAT
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Plot 1: Linear scale (0-2000 ms) - MATCH MATLAB
    axes[0].hist(all_ISIs_ms_clean, bins=200, color='b', edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Interspike Interval (ms)')
    axes[0].set_ylabel('Count')
    axes[0].set_title(f'Linear Scale - {condition_label}')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, 2000])

    # Add statistics text - MATCH MATLAB format
    stats_text = f'Mean: {mean_ISI:.1f} ms\nMedian: {median_ISI:.1f} ms\nStd: {std_ISI:.1f} ms'
    axes[0].text(0.95, 0.95, stats_text, transform=axes[0].transAxes,
                 fontsize=10, verticalalignment='top',
                 horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Plot 2: Log scale - MATCH MATLAB
    axes[1].hist(all_ISIs_ms_clean, bins=200, color='b', edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Interspike Interval (ms)')
    axes[1].set_ylabel('Count')
    axes[1].set_title(f'Log Scale (x-axis) - {condition_label}')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xscale('log')
    axes[1].set_xlim([1, 2000])  # Avoid log(0) - MATCH MATLAB xlim([1, 2000])

    # Add statistics text to log scale plot too
    axes[1].text(0.95, 0.95, stats_text, transform=axes[1].transAxes,
                 fontsize=10, verticalalignment='top',
                 horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()

    # Save the figure
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'all_isi_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f'\nFigure saved to: {full_path}')
    plt.show()

    # %% Additional diagnostic plots
    print("\n🔍 Additional Diagnostics:")
    print(
        f"1. Percentage of ISIs < 50 ms (burst range): {100 * np.sum(all_ISIs_ms_clean < 50) / len(all_ISIs_ms_clean):.1f}%")
    print(f"2. Percentage of ISIs < 100 ms: {100 * np.sum(all_ISIs_ms_clean < 100) / len(all_ISIs_ms_clean):.1f}%")
    print(f"3. Percentage of ISIs > 500 ms: {100 * np.sum(all_ISIs_ms_clean > 500) / len(all_ISIs_ms_clean):.1f}%")

    # Histogram of spike counts per channel
    spike_counts = [len(st) for st in spike_times_all]
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.bar(range(1, len(spike_counts) + 1), spike_counts, color='gray', alpha=0.7)
    ax2.set_xlabel('Channel')
    ax2.set_ylabel('Spike Count')
    ax2.set_title(f'Spike Counts per Channel (Total: {np.sum(spike_counts):,}) - {condition_label}')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'spike_counts_per_channel_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\n📈 Channel spike count statistics:")
    print(f"   Mean spikes per channel: {np.mean(spike_counts):.1f}")
    print(f"   Median spikes per channel: {np.median(spike_counts):.1f}")
    print(f"   Channels with no spikes: {np.sum(np.array(spike_counts) == 0)}")
    print(f"   Channels with < 10 spikes: {np.sum(np.array(spike_counts) < 10)}")

    # %% CREATE A SEPARATE FIGURE FOR ADDITIONAL PLOTS
    print("\n📊 Creating additional ISI plots...")

    # Create a new figure for log-log and CDF plots
    fig3, axes3 = plt.subplots(1, 3, figsize=(20, 6))

    # Plot 1: Log scale (same as before but keep for reference)
    axes3[0].hist(all_ISIs_ms_clean, bins=200, color='b', edgecolor='black', alpha=0.7)
    axes3[0].set_xlabel('Interspike Interval (ms)')
    axes3[0].set_ylabel('Count')
    axes3[0].set_title(f'Log Scale (x-axis) - {condition_label}')
    axes3[0].grid(True, alpha=0.3)
    axes3[0].set_xscale('log')
    axes3[0].set_xlim([1, 2000])

    # Add statistics text
    axes3[0].text(0.95, 0.95, stats_text, transform=axes3[0].transAxes,
                  fontsize=10, verticalalignment='top',
                  horizontalalignment='right',
                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Plot 2: Log-log scale
    axes3[1].hist(all_ISIs_ms_clean, bins=200, color='g', edgecolor='black', alpha=0.7)
    axes3[1].set_xlabel('Interspike Interval (ms)')
    axes3[1].set_ylabel('Count')
    axes3[1].set_title(f'Log-Log Scale - {condition_label}')
    axes3[1].grid(True, alpha=0.3)
    axes3[1].set_xscale('log')
    axes3[1].set_yscale('log')
    axes3[1].set_xlim([1, 2000])

    # Plot 3: Cumulative distribution
    sorted_isi = np.sort(all_ISIs_ms_clean)
    cumulative = np.arange(1, len(sorted_isi) + 1) / len(sorted_isi)
    axes3[2].plot(sorted_isi, cumulative, 'r-', linewidth=2)
    axes3[2].set_xlabel('Interspike Interval (ms)')
    axes3[2].set_ylabel('Cumulative Probability')
    axes3[2].set_title(f'Cumulative Distribution - {condition_label}')
    axes3[2].grid(True, alpha=0.3)
    axes3[2].set_xlim([0, 2000])
    axes3[2].set_ylim([0, 1])

    # Add vertical line at median
    axes3[2].axvline(x=median_ISI, color='k', linestyle='--', alpha=0.5)
    axes3[2].text(median_ISI * 1.1, 0.5, f'Median: {median_ISI:.1f} ms',
                  rotation=90, verticalalignment='center')

    # Also add line at 50 ms (burst threshold)
    axes3[2].axvline(x=50, color='b', linestyle='--', alpha=0.5)
    axes3[2].text(55, 0.2, '50 ms', rotation=90, verticalalignment='center')

    plt.tight_layout()

    # Save the additional figure
    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'ISI_dist_{condition_label}_additional.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f'Additional figure saved to: {full_path}')
    plt.show()

    # Plot 2: Combined linear and log scale
    plt.figure(figsize=(14, 6))

    # Linear scale
    plt.subplot(1, 2, 1)
    plt.hist(all_ISIs_ms_clean, bins=200, color='b', edgecolor='black', alpha=0.7)
    plt.xlabel('Interspike Interval (ms)')
    plt.ylabel('Count')
    plt.title(f'Linear Scale - {condition_label}')
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 2000])
    plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Log scale (x only)
    plt.subplot(1, 2, 2)
    plt.hist(all_ISIs_ms_clean, bins=200, color='g', edgecolor='black', alpha=0.7)
    plt.xlabel('Interspike Interval (ms)')
    plt.ylabel('Count')
    plt.title(f'Log Scale (x-axis) - {condition_label}')
    plt.grid(True, alpha=0.3)
    plt.xscale('log')
    plt.xlim([10, 2000])
    plt.text(0.95, 0.95, stats_text, transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'all_isi_combined_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # %% Fit exponential distribution to ISI data
    data = all_ISIs_ms_clean

    # 1. Create histogram (as probability density)
    num_bins = 100
    counts, edges = np.histogram(data, bins=num_bins, density=True)
    bin_centers = (edges[:-1] + edges[1:]) / 2

    # 2. Fit exponential distribution: f(x) = λ * exp(-λ * x)
    # MLE estimate of λ = 1 / mean(ISI)
    lambda_hat = 1 / np.mean(data)

    # Evaluate fitted PDF at bin centers
    fitted_pdf_exp = lambda_hat * np.exp(-lambda_hat * bin_centers)

    # 3. Compute R² between empirical and fitted PDF
    SS_res = np.sum((counts - fitted_pdf_exp) ** 2)
    SS_tot = np.sum((counts - np.mean(counts)) ** 2)
    R_squared_exp = 1 - SS_res / SS_tot

    # 4. Plot exponential fit
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.bar(bin_centers, counts, width=bin_centers[1] - bin_centers[0],
            color=[0.1, 0.1, 1], edgecolor='none', alpha=0.7)
    plt.plot(bin_centers, fitted_pdf_exp, 'r--', linewidth=2)
    plt.xlabel('Interspike Interval (ms)')
    plt.ylabel('Probability Density')
    plt.title(f'Exponential Fit — R² = {R_squared_exp:.3f} - {condition_label}')
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 2000])
    plt.legend(['Empirical ISI', 'Exponential Fit'])

    # 5. Fit gamma distribution
    from scipy.stats import gamma

    # Fit gamma distribution
    params_gamma = gamma.fit(data, floc=0)  # force location parameter to 0
    shape, loc, scale = params_gamma  # shape = k, scale = θ

    # Evaluate fitted PDF
    fitted_pdf_gamma = gamma.pdf(bin_centers, shape, loc=loc, scale=scale)

    # Compute R² for gamma fit
    SS_res_gamma = np.sum((counts - fitted_pdf_gamma) ** 2)
    R_squared_gamma = 1 - SS_res_gamma / SS_tot

    # Plot gamma fit
    plt.subplot(1, 2, 2)
    plt.bar(bin_centers, counts, width=bin_centers[1] - bin_centers[0],
            color=[0.1, 0.1, 1], edgecolor='none', alpha=0.7)
    plt.plot(bin_centers, fitted_pdf_gamma, 'g--', linewidth=2)
    plt.xlabel('Interspike Interval (ms)')
    plt.ylabel('Probability Density')
    plt.title(f'Gamma Fit — R² = {R_squared_gamma:.3f}\nShape = {shape:.2f}, Scale = {scale:.2f} - {condition_label}')
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 2000])
    plt.legend(['Empirical ISI', 'Gamma Fit'])

    plt.tight_layout()
    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'gamma_fit_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f'Exponential Fit: λ = {lambda_hat:.4f}, R² = {R_squared_exp:.3f}')
    print(f'Gamma Fit: Shape = {shape:.2f}, Scale = {scale:.2f}, R² = {R_squared_gamma:.3f}')

    # %% ADDITIONAL STATISTICS: Peak Mean Spike Voltage and Enhanced ISI Analysis
    print('\n' + '=' * 80)
    print('ADDITIONAL STATISTICS ANALYSIS')
    print('=' * 80)

    # 1. Peak Mean Spike Voltage Calculation
    print('\n1. Calculating peak mean spike voltage...')

    # Extract spike waveforms (1.5ms before to 2ms after spike peak)
    pre_samples = int(1.5 * fs / 1000)  # 1.5ms before peak
    post_samples = int(1.5 * fs / 1000)  # 2ms after peak
    waveform_duration = pre_samples + post_samples

    all_spike_waveforms = []
    all_spike_amplitudes = []

    # Re-filter with standard parameters for spike extraction
    b_bp_spike, a_bp_spike = signal.butter(4, [300, 3000], btype='bandpass', fs=fs)

    # Sample 3000 channels to avoid memory issues
    sample_channels = min(4000, num_channels)
    rng = np.random.default_rng(seed=42)  # fixed seed → reproducible result
    channel_indices = rng.choice(num_channels, sample_channels, replace=False)

    for ch_idx in channel_indices:
        try:
            # Load and preprocess signal
            signal_raw = trace_uV[ch_idx, :].copy()
            signal_ch = signal.detrend(signal_raw, type='constant')
            signal_ch = signal.filtfilt(b_bp_spike, a_bp_spike, signal_ch)

            # Detect spikes with standard threshold
            threshold_ch = -4 * np.std(signal_ch)
            spike_indices_ch = np.where(signal_ch < threshold_ch)[0]

            # Apply refractory period
            refractory_samples = int(2 * fs / 1000)
            if len(spike_indices_ch) > 0:
                true_indices_ch = [spike_indices_ch[0]]
                for idx in spike_indices_ch[1:]:
                    if idx - true_indices_ch[-1] > refractory_samples:
                        true_indices_ch.append(idx)

                # Align to local minimum
                align_samples = int(1.5 * fs / 1000)
                aligned_indices = []
                for idx in true_indices_ch:
                    start = max(0, idx - align_samples)
                    end = min(len(signal_ch), idx + align_samples)
                    local_min = start + np.argmin(signal_ch[start:end])
                    aligned_indices.append(local_min)

                # Extract spike waveforms
                for spike_idx in aligned_indices:
                    start_idx = max(0, spike_idx - pre_samples)
                    end_idx = min(len(signal_ch), spike_idx + post_samples)

                    if end_idx - start_idx == waveform_duration:
                        waveform = signal_ch[start_idx:end_idx]
                        all_spike_waveforms.append(waveform)
                        all_spike_amplitudes.append(signal_ch[spike_idx])  # Negative peak value

        except Exception as e:
            continue

    # Calculate peak mean spike voltage
    if len(all_spike_waveforms) > 0:
        all_spike_waveforms = np.array(all_spike_waveforms)
        average_spike_waveform = np.mean(all_spike_waveforms, axis=0)
        peak_mean_spike_voltage = float(np.mean(all_spike_amplitudes))  # Most negative point
        sem_spike_waveform = stats.sem(all_spike_waveforms, axis=0)

        # Time array for waveform (in ms)
        time_waveform = np.arange(-pre_samples, post_samples) * 1000 / fs

        print(f'✓ Analyzed {len(all_spike_waveforms)} spikes from {sample_channels} channels')
        print(f'  Peak mean spike voltage: {peak_mean_spike_voltage:.2f} µV')
        print(f'  Mean spike amplitude: {np.mean(all_spike_amplitudes):.2f} µV')
        print(f'  Spike amplitude std: {np.std(all_spike_amplitudes):.2f} µV')

        # Plot average spike waveform
        plt.figure(figsize=(10, 6))
        plt.plot(time_waveform, average_spike_waveform, 'b-', linewidth=2, label='Average spike')
        plt.fill_between(time_waveform,
                         average_spike_waveform - sem_spike_waveform,
                         average_spike_waveform + sem_spike_waveform,
                         alpha=0.3, color='blue')

        plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
        plt.axvline(x=0, color='k', linestyle='--', alpha=0.5, label='Spike peak')

        # Mark the peak
        peak_idx = np.argmin(average_spike_waveform)
        plt.plot(time_waveform[peak_idx], average_spike_waveform[peak_idx],
                 'ro', markersize=8, label=f'Peak: {peak_mean_spike_voltage:.2f} µV')

        plt.xlabel('Time (ms)')
        plt.ylabel('Voltage (µV)')
        plt.title(
            f'Average Spike Waveform - {condition_label}\n{len(all_spike_waveforms)} spikes from {sample_channels} channels')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # Save the figure
        full_path = os.path.join(save_folder, f'average_spike_waveform_{condition_label}.png')
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        print(f'✓ Average spike waveform saved to: {full_path}')
        plt.show()

    else:
        print('⚠️ No spikes found for waveform analysis')
        peak_mean_spike_voltage = np.nan
        average_spike_waveform = None
        sem_spike_waveform = None
        time_waveform = None

    # 2. Enhanced ISI Statistics
    print('\n2. Enhanced ISI analysis...')

    if len(all_ISIs_ms_clean) > 0:
        # Basic ISI statistics (already computed)
        isi_mean = np.mean(all_ISIs_ms_clean)
        isi_median = np.median(all_ISIs_ms_clean)
        isi_std = np.std(all_ISIs_ms_clean)

        # Additional ISI metrics
        isi_cv = isi_std / isi_mean  # Coefficient of variation
        isi_cv2 = np.mean(np.abs(np.diff(all_ISIs_ms_clean)) / (0.5 * (all_ISIs_ms_clean[:-1] + all_ISIs_ms_clean[1:])))

        # Percentiles
        isi_percentiles = np.percentile(all_ISIs_ms_clean, [5, 25, 50, 75, 95])

        # Burst-related ISI metrics (using organoid parameters)
        burst_isi_threshold = 150  # ms
        fraction_in_bursts = np.sum(all_ISIs_ms_clean < burst_isi_threshold) / len(all_ISIs_ms_clean)

        # ISI mode detection (using histogram)
        hist, bin_edges = np.histogram(all_ISIs_ms_clean, bins=100)
        isi_mode = bin_edges[np.argmax(hist)]

        print(f'  ISI Mean: {isi_mean:.1f} ms')
        print(f'  ISI Median: {isi_median:.1f} ms')
        print(f'  ISI Std: {isi_std:.1f} ms')
        print(f'  ISI CV: {isi_cv:.3f}')
        print(f'  ISI CV2: {isi_cv2:.3f}')
        print(f'  ISI Mode: {isi_mode:.1f} ms')
        print(f'  ISI Percentiles (5,25,50,75,95): {isi_percentiles}')
        print(f'  Fraction of ISIs < {burst_isi_threshold}ms: {fraction_in_bursts:.3f}')

        # Create enhanced ISI statistics dictionary
        enhanced_isi_stats = {
            'mean': isi_mean,
            'median': isi_median,
            'std': isi_std,
            'cv': isi_cv,
            'cv2': isi_cv2,
            'mode': isi_mode,
            'percentiles': isi_percentiles,
            'fraction_in_bursts': fraction_in_bursts,
            'total_is_is': len(all_ISIs_ms_clean),
            'isi_array': all_ISIs_ms_clean
        }
        # After creating average_spike_data dictionary, SAVE IT TO DISK:

        # Create results folder if it doesn't exist
        spike_data_folder = 'figures_and_results/SPIKE_DATA'
        os.makedirs(spike_data_folder, exist_ok=True)

        # Option 1: Save as NPZ (best for numpy arrays)
        np.savez(
            os.path.join(spike_data_folder, f'spike_waveform_data_{condition_label}.npz'),
            average_spike_waveform=average_spike_waveform if average_spike_waveform is not None else np.array([]),
            sem_spike_waveform=sem_spike_waveform if sem_spike_waveform is not None else np.array([]),
            spike_waveform_time=time_waveform if time_waveform is not None else np.array([]),
            peak_mean_spike_voltage=peak_mean_spike_voltage,  # now = mean of per-spike peaks
            mean_spike_amplitude=peak_mean_spike_voltage,  # same value for clarity
            std_spike_amplitude=np.std(all_spike_amplitudes) if len(all_spike_amplitudes) > 0 else np.nan,
            n_spikes_analyzed=len(all_spike_waveforms),
            all_spike_amplitudes_array=np.array(all_spike_amplitudes) if len(all_spike_amplitudes) > 0 else np.array(
                []),
        )

        print(
            f'✓ Spike waveform data saved to: {os.path.join(spike_data_folder, f"spike_waveform_data_{condition_label}.npz")}')

        # Option 2: Also save a pickle with all the data (including ISI stats if needed)
        import pickle
        all_spike_data = {
            'average_spike_waveform': average_spike_waveform if average_spike_waveform is not None else np.array([]),
            'sem_spike_waveform': sem_spike_waveform if sem_spike_waveform is not None else np.array([]),
            'spike_waveform_time': time_waveform if time_waveform is not None else np.array([]),
            'peak_mean_spike_voltage': peak_mean_spike_voltage,
            'mean_spike_amplitude': np.mean(all_spike_amplitudes) if len(all_spike_amplitudes) > 0 else np.nan,
            'std_spike_amplitude': np.std(all_spike_amplitudes) if len(all_spike_amplitudes) > 0 else np.nan,
            'n_spikes_analyzed': len(all_spike_waveforms),
            'condition': condition_label,
            'isi_stats': enhanced_isi_stats if 'enhanced_isi_stats' in locals() else {}
        }

        with open(os.path.join(spike_data_folder, f'all_spike_data_{condition_label}.pkl'), 'wb') as f:
            pickle.dump(all_spike_data, f)

        print(
            f'✓ Complete spike data saved to: {os.path.join(spike_data_folder, f"all_spike_data_{condition_label}.pkl")}')
        # Plot ISI cumulative distribution with enhanced annotations
        plt.figure(figsize=(12, 8))

        # Subplot 1: ISI histogram with multiple thresholds
        plt.subplot(2, 2, 1)
        plt.hist(all_ISIs_ms_clean, bins=100, color='skyblue', edgecolor='black', alpha=0.7)

        # Add threshold lines
        thresholds = [50, 100, 150, 200]
        colors = ['red', 'orange', 'green', 'purple']
        labels = ['Burst threshold (50ms)', '100ms', 'Organoid burst (150ms)', '200ms']

        for thresh, color, label in zip(thresholds, colors, labels):
            plt.axvline(x=thresh, color=color, linestyle='--', alpha=0.7, label=label)

        plt.xlabel('ISI (ms)')
        plt.ylabel('Count')
        plt.title(f'ISI Distribution with Thresholds - {condition_label}')
        plt.legend(loc='upper right', fontsize=8)
        plt.grid(True, alpha=0.3)

        # Subplot 2: Log-log plot of ISI distribution
        plt.subplot(2, 2, 2)
        hist, bin_edges = np.histogram(all_ISIs_ms_clean, bins=np.logspace(np.log10(1), np.log10(2000), 100))
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        plt.loglog(bin_centers, hist, 'bo-', markersize=3)
        plt.xlabel('ISI (ms, log scale)')
        plt.ylabel('Count (log scale)')
        plt.title(f'Log-Log ISI Distribution - {condition_label}')
        plt.grid(True, alpha=0.3, which='both')

        # Subplot 3: ISI CV2 scatter
        plt.subplot(2, 2, 3)
        if len(all_ISIs_ms_clean) > 1000:
            # Sample for visualization
            sample_idx = np.random.choice(len(all_ISIs_ms_clean) - 1, 1000, replace=False)
            isi_n = all_ISIs_ms_clean[sample_idx]
            isi_n1 = all_ISIs_ms_clean[sample_idx + 1]
            cv2_values = 2 * np.abs(isi_n1 - isi_n) / (isi_n + isi_n1)
            plt.scatter(isi_n, cv2_values, alpha=0.5, s=10)
            plt.xlabel('ISI_n (ms)')
            plt.ylabel('CV2')
            plt.title(f'ISI CV2 Scatter Plot - {condition_label}')
            plt.axhline(y=1, color='r', linestyle='--', alpha=0.5, label='CV2 = 1')
            plt.legend()
            plt.grid(True, alpha=0.3)

        # Subplot 4: ISI return map
        plt.subplot(2, 2, 4)
        if len(all_ISIs_ms_clean) > 1000:
            sample_idx = np.random.choice(len(all_ISIs_ms_clean) - 1, 1000, replace=False)
            plt.scatter(all_ISIs_ms_clean[sample_idx], all_ISIs_ms_clean[sample_idx + 1],
                        alpha=0.5, s=10)
            plt.plot([0, 2000], [0, 2000], 'r--', alpha=0.5, label='y = x')
            plt.xlabel('ISI_n (ms)')
            plt.ylabel('ISI_{n+1} (ms)')
            plt.title(f'ISI Return Map - {condition_label}')
            plt.legend()
            plt.grid(True, alpha=0.3)

        plt.tight_layout()
        full_path = os.path.join(save_folder, f'enhanced_isi_analysis_{condition_label}.png')
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        print(f'✓ Enhanced ISI analysis saved to: {full_path}')
        plt.show()

    else:
        print('⚠️ No ISI data available for enhanced analysis')
        enhanced_isi_stats = {}

    # 3. Organoid Burst Rate Statistics (from your existing code)
    print('\n3. Organoid burst rate statistics...')

    # This will be calculated in your existing organoid burst detection section
    # We'll reference the results that will be calculated later
    print('  (Organoid burst rates will be calculated in the burst detection section)')

    # Save average spike data for later statistical comparison
    average_spike_data = {
        'peak_mean_spike_voltage': peak_mean_spike_voltage,
        'average_spike_waveform': average_spike_waveform if average_spike_waveform is not None else np.array([]),
        'sem_spike_waveform': sem_spike_waveform if sem_spike_waveform is not None else np.array([]),
        'spike_waveform_time': time_waveform if time_waveform is not None else np.array([]),
        'mean_spike_amplitude': np.mean(all_spike_amplitudes) if len(all_spike_amplitudes) > 0 else np.nan,
        'std_spike_amplitude': np.std(all_spike_amplitudes) if len(all_spike_amplitudes) > 0 else np.nan,
        'n_spikes_analyzed': len(all_spike_waveforms) if len(all_spike_waveforms) > 0 else 0
    }

    # Save enhanced ISI statistics
    isi_stats_file = os.path.join(save_folder, f'enhanced_isi_stats_{condition_label}.npy')
    np.save(isi_stats_file, enhanced_isi_stats, allow_pickle=True)
    print(f'✓ Enhanced ISI statistics saved to: {isi_stats_file}')

    # Save average spike data
    avg_spike_file = os.path.join(results_folder, f'average_spike_data_{condition_label}.npy')
    np.save(avg_spike_file, average_spike_data, allow_pickle=True)
    print(f'✓ Average spike data saved to: {avg_spike_file}')
    # %% BURST DETECTION FOR ALL CHANNELS (updated parameters)
    # ========== CHANGE THESE LINES ==========


    # Load from HDF5 instead of .mat — using your existing output_file variable
    h5_file_path = output_file.replace('.mat', '.h5')
    with h5py.File(h5_file_path, 'r') as f_load:
        trace_uV = f_load['trace_uV'][:]
        fs = f_load.attrs['fs']

    num_channels = trace_uV.shape[0]

    # Burst criteria (in ms) - updated parameters
    max_isi_in_burst_ms = 50  # max ISI between spikes in a burst
    min_isi_around_burst_ms = 150  # min ISI before/after burst
    min_spikes_per_burst = 2

    # Preallocate results
    burst_rates = np.zeros(num_channels)  # bursts per second
    spikes_per_burst = []
    burst_durations = []
    spike_counts_all = np.zeros(num_channels)

    # Filter design for burst detection
    b_bp, a_bp = signal.butter(4, [300, 2000], btype='bandpass', fs=fs)

    print(f'Detecting bursts in {num_channels} channels (updated parameters)...')

    for ch in range(num_channels):
        # --- Load and preprocess signal ---
        signal_raw = trace_uV[ch, :].copy()
        signal_processed = signal.detrend(signal_raw, type='constant')
        signal_processed = signal.filtfilt(b_bp, a_bp, signal_processed)

        # --- Detect spikes ---
        threshold = -4 * np.std(signal_processed)
        spike_indices = np.where(signal_processed < threshold)[0]
        spike_counts_all[ch] = len(spike_indices)

        if len(spike_indices) < min_spikes_per_burst:
            burst_rates[ch] = 0
            spikes_per_burst.append([])
            burst_durations.append([])
            continue

        # Enforce refractory period (2 ms)
        refractory_samples = int(2 * fs / 1000)
        true_spike_indices = [spike_indices[0]]

        for idx in spike_indices[1:]:
            if idx - true_spike_indices[-1] > refractory_samples:
                true_spike_indices.append(idx)

        true_spike_indices = np.array(true_spike_indices)

        if len(true_spike_indices) < min_spikes_per_burst:
            burst_rates[ch] = 0
            spikes_per_burst.append([])
            burst_durations.append([])
            continue

        # Convert to time (seconds)
        spike_times = true_spike_indices / fs  # in seconds

        if len(spike_times) < 2:
            burst_rates[ch] = 0
            spikes_per_burst.append([])
            burst_durations.append([])
            continue

        ISIs = np.diff(spike_times)  # in seconds

        # BURST DETECTION ALGORITHM - FIXED VERSION
        # Step 1: Find ISIs that are SHORT (≤ max_isi_in_burst)
        short_isi = ISIs <= (max_isi_in_burst_ms / 1000)

        # Pad with False at both ends for edge detection
        short_isi_padded = np.concatenate([[False], short_isi, [False]])

        # Step 2: Find start/end of bursts (transitions)
        burst_starts = np.where(~short_isi_padded[:-1] & short_isi_padded[1:])[0]
        burst_ends = np.where(short_isi_padded[:-1] & ~short_isi_padded[1:])[0]
        burst_ends = burst_ends - 1

        # Validate bursts (pre/post quiet periods)
        valid_bursts = []

        for b_idx in range(len(burst_starts)):
            start_idx = burst_starts[b_idx]  # index of first spike in burst
            end_idx = burst_ends[b_idx] + 1  # index of last spike in burst (inclusive)

            # Ensure indices are valid
            if start_idx > end_idx or end_idx >= len(spike_times):
                continue

            n_spikes = end_idx - start_idx + 1
            if n_spikes < min_spikes_per_burst:
                continue

            # Check pre-burst ISI
            if start_idx == 0:
                pre_isi_ok = True  # no spike before → assume quiet
            else:
                pre_isi = spike_times[start_idx] - spike_times[start_idx - 1]
                pre_isi_ok = (pre_isi >= min_isi_around_burst_ms / 1000)

            # Check post-burst ISI
            if end_idx == len(spike_times) - 1:
                post_isi_ok = True  # no spike after → assume quiet
            else:
                post_isi = spike_times[end_idx + 1] - spike_times[end_idx]
                post_isi_ok = (post_isi >= min_isi_around_burst_ms / 1000)

            if pre_isi_ok and post_isi_ok:
                valid_bursts.append((start_idx, end_idx))

        if len(valid_bursts) == 0:
            burst_rates[ch] = 0
            spikes_per_burst.append([])
            burst_durations.append([])
        else:
            # Compute metrics
            n_bursts = len(valid_bursts)
            total_time_sec = len(signal_processed) / fs
            burst_rates[ch] = n_bursts / total_time_sec  # bursts per second

            # Spikes per burst and durations
            n_spikes_vec = []
            durations_vec = []

            for start_idx, end_idx in valid_bursts:
                n_spikes = end_idx - start_idx + 1
                duration_sec = spike_times[end_idx] - spike_times[start_idx]

                n_spikes_vec.append(n_spikes)
                durations_vec.append(duration_sec * 1000)  # convert to ms

            spikes_per_burst.append(n_spikes_vec)
            burst_durations.append(durations_vec)

        if (ch + 1) % 50 == 0 or ch == num_channels - 1:
            n_bursts_ch = len(spikes_per_burst[ch]) if ch < len(spikes_per_burst) and spikes_per_burst[ch] else 0
            print(f'  ... done channel {ch + 1} (spikes={int(spike_counts_all[ch])}, bursts={n_bursts_ch})')

    print('✅ Burst detection complete.')

    # Calculate overall statistics
    burst_rates_nonzero = burst_rates[burst_rates > 0]
    if len(burst_rates_nonzero) > 0:
        mean_burst_rate = np.mean(burst_rates_nonzero)
        print(f'Mean burst rate (channels with bursts): {mean_burst_rate:.3f} bursts/sec')
    else:
        mean_burst_rate = 0
        print('No bursts detected in any channel')

    print(f'Channels with bursts: {np.sum(burst_rates > 0)}/{num_channels}')
    # Plot burst rate per channel
    plt.figure(figsize=(12, 6))

    plt.subplot(2, 2, 1)
    plt.bar(range(1, num_channels + 1), burst_rates, color=[0.2, 0.6, 0.8])
    plt.xlabel('Channel')
    plt.ylabel('Burst Rate (bursts/sec)')
    plt.title(f'Burst Rate per Channel (Updated Params) - {condition_label}')
    plt.grid(True, alpha=0.3)

    # Histogram of burst rates
    plt.subplot(2, 2, 2)
    if len(burst_rates_nonzero) > 0:
        plt.hist(burst_rates_nonzero, bins=20, color='orange', edgecolor='black', alpha=0.7)
        plt.xlabel('Burst Rate (bursts/sec)')
        plt.ylabel('Number of Channels')
        plt.title(f'Burst Rate Distribution - {condition_label}\n(Mean: {np.mean(burst_rates_nonzero):.3f} bursts/sec)')
    else:
        plt.text(0.5, 0.5, 'No bursts detected', horizontalalignment='center',
                 verticalalignment='center', fontsize=12)
        plt.title(f'No Burst Data - {condition_label}')
        # Add channel axis for consistency with MATLAB output
        plt.xticks([0, 25, 50, 75, 100, 125, 150, 175, 200])
    plt.grid(True, alpha=0.3)

    # Optional: Plot spike counts
    plt.subplot(2, 2, 3)
    plt.bar(range(1, num_channels + 1), spike_counts_all, color='gray', alpha=0.7)
    plt.xlabel('Channel')
    plt.ylabel('Spike Count')
    plt.title(f'Spike Count per Channel - {condition_label}')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save the figure
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'burstrate_2_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f'Figure saved to: {full_path}')
    plt.show()

    # Combine spikes per burst from all channels
    all_spikes_per_burst = []
    for spb in spikes_per_burst:
        all_spikes_per_burst.extend(spb)

    if all_spikes_per_burst:
        all_spikes_per_burst = np.array(all_spikes_per_burst)
        mean_spikes_per_burst = np.mean(all_spikes_per_burst)
        print(f'Mean spikes per burst: {mean_spikes_per_burst:.2f}')
    else:
        print('No spikes per burst data available.')
        all_spikes_per_burst = np.array([])

    # Combine burst durations from all channels
    all_durations = []
    for bd in burst_durations:
        all_durations.extend(bd)

    if all_durations:
        all_durations = np.array(all_durations)

        # Plot burst duration distribution
        plt.figure(figsize=(10, 6))
        plt.hist(all_durations, bins=30, color='red', edgecolor='black', alpha=0.7)
        plt.xlabel('Burst Duration (ms)')
        plt.ylabel('Count')
        plt.title(f'Burst Duration Distribution - {condition_label}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # ========== CHANGE THIS LINE ==========
        full_path = os.path.join(save_folder, f'burstduration_2_{condition_label}.png')
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        plt.show()

        # Print burst statistics
        print(f'\nBurst Statistics:')
        print(f'  Total bursts detected: {len(all_durations)}')
        print(f'  Mean burst duration: {np.mean(all_durations):.1f} ± {np.std(all_durations):.1f} ms')
        print(f'  Median burst duration: {np.median(all_durations):.1f} ms')
        print(f'  Range: [{np.min(all_durations):.1f}, {np.max(all_durations):.1f}] ms')
    else:
        print('No burst duration data available.')

    # %% Burst detection for organoid recordings - Robust defaults + diagnostics
    # %% Burst detection for organoid recordings - Robust defaults + diagnostics
    print('\n' + '=' * 80)
    print('Running burst detection with organoid-optimized parameters...')
    print('=' * 80)

    # Recommended starting parameters for spinal organoids
    bp_low = 100  # try 100 Hz lower bound
    bp_high = 3000  # or 2000 if you have HF noise

    # Thresholding: choose either 'mad' or 'std'
    threshold_method = 'mad'  # 'mad' or 'std'
    mad_mult = 3.0  # multiplier for MAD (suggest 3-5; lower = more spikes)
    std_mult = 3.0  # multiplier for std (if using std method)

    # Burst criteria (ms) - organoid optimized
    max_isi_in_burst_ms = 150  # try 100-300 for organoids
    min_isi_around_burst_ms = 200  # pre/post quiet: 150-400
    min_spikes_per_burst = 2

    # refractory period to avoid double-detection (ms)
    refractory_ms = 1.0  # can be 1-2 ms

    # ADD THIS: Alignment option for spike times (recommended for cross-correlation)
    do_alignment = True  # Set to True to align spikes to local minimum
    align_ms = 1.5  # alignment window in ms

    # Diagnostics: choose one channel to inspect interactively
    DIAG_CHANNEL = 49  # Python 0-based (channel 50 in MATLAB)
    PLOT_DIAG = True

    # Preallocate results for organoid detection
    burst_rates_org = np.zeros(num_channels)
    spikes_per_burst_org = []
    burst_durations_org = []
    spike_counts_org = np.zeros(num_channels)

    # ADD THIS: Initialize list for MAD-based spike times (for cross-correlation)
    spike_times_all_org = []  # <-- NEW: Will store spike times for all channels

    print(f'\nDetecting bursts in {num_channels} channels with organoid parameters...')
    print(f'Threshold method: {threshold_method}')
    print(f'Bandpass filter: {bp_low}-{bp_high} Hz')
    print(f'Burst criteria: max_isi={max_isi_in_burst_ms}ms, min_isi_around={min_isi_around_burst_ms}ms')
    print(f'Will also collect spike times for cross-correlation (alignment={do_alignment})')  # <-- NEW

    # Design bandpass filter for organoid detection
    b_bp_org, a_bp_org = signal.butter(4, [bp_low, bp_high], btype='bandpass', fs=fs)

    # ADD THIS: Calculate alignment samples if needed
    if do_alignment:
        align_samples = int(align_ms * fs / 1000)

    for ch in range(num_channels):
        # --- Load and preprocess signal ---
        signal_raw = trace_uV[ch, :].copy()
        # Don't name it 'signal' - use a different name like 'signal_data'
        signal_data = signal.detrend(signal_raw, type='constant')
        signal_data = signal.filtfilt(b_bp_org, a_bp_org, signal_data)  # Use scipy.signal.filtfilt

        # ---------- Threshold (robust MAD or std) ----------
        if threshold_method.lower() == 'mad':
            # median absolute deviation -> sigma approx = median(|x|)/0.6745
            sigma_est = np.median(np.abs(signal_data)) / 0.6745
            threshold = -mad_mult * sigma_est
        else:
            sigma_est = np.std(signal_data)
            threshold = -std_mult * sigma_est

        # Detect candidate negative crossings
        crossing = np.where(signal_data < threshold)[0]
        spike_counts_org[ch] = len(crossing)

        if len(crossing) == 0:
            burst_rates_org[ch] = 0
            spikes_per_burst_org.append([])
            burst_durations_org.append([])
            # ADD THIS: Append empty array for spike times
            spike_times_all_org.append(np.array([]))
            continue

        # Enforce refractory period
        refractory_samples = int(refractory_ms * fs / 1000)
        true_spike_indices = [crossing[0]]

        for idx in crossing[1:]:
            if idx - true_spike_indices[-1] > refractory_samples:
                true_spike_indices.append(idx)

        true_spike_indices = np.array(true_spike_indices)

        # ADD THIS: Align to local minimum if requested (for better timing precision)
        if do_alignment and len(true_spike_indices) > 0:
            aligned_indices = []
            for idx in true_spike_indices:
                start = max(0, idx - align_samples)
                end = min(len(signal_data), idx + align_samples)
                local_min = start + np.argmin(signal_data[start:end])
                aligned_indices.append(local_min)
            spike_times_for_storage = np.array(aligned_indices) / fs
        else:
            spike_times_for_storage = true_spike_indices / fs

        # ADD THIS: Store spike times for cross-correlation
        spike_times_all_org.append(spike_times_for_storage)

        if len(true_spike_indices) < min_spikes_per_burst:
            burst_rates_org[ch] = 0
            spikes_per_burst_org.append([])
            burst_durations_org.append([])
            continue

        # Convert to time (sec) - for burst detection
        spike_times = true_spike_indices / fs
        ISIs = np.diff(spike_times)  # sec

        # Mark short ISIs (inside a burst)
        short_isi = np.zeros(len(spike_times), dtype=bool)
        short_isi[:-1] = ISIs <= (max_isi_in_burst_ms / 1000)
        short_isi_padded = np.concatenate([[False], short_isi, [False]])

        # Find transitions (burst start/ends)
        burst_starts = np.where(~short_isi_padded[:-1] & short_isi_padded[1:])[0]
        burst_ends = np.where(short_isi_padded[:-1] & ~short_isi_padded[1:])[0] - 1

        # Validate bursts using pre/post quiet
        valid_bursts_idx = []
        burst_info = []

        for b in range(len(burst_starts)):
            s_idx = burst_starts[b]
            e_idx = burst_ends[b] + 1
            n_sp = e_idx - s_idx + 1

            if n_sp < min_spikes_per_burst:
                continue

            # Pre-ISI check
            if s_idx == 0:
                pre_ok = True
            else:
                pre_isi = spike_times[s_idx] - spike_times[s_idx - 1]
                pre_ok = (pre_isi >= min_isi_around_burst_ms / 1000)

            # Post-ISI check
            if e_idx == len(spike_times) - 1:
                post_ok = True
            else:
                post_isi = spike_times[e_idx + 1] - spike_times[e_idx]
                post_ok = (post_isi >= min_isi_around_burst_ms / 1000)

            if pre_ok and post_ok:
                valid_bursts_idx.append(b)
                burst_info.append((s_idx, e_idx))

        if len(burst_info) == 0:
            burst_rates_org[ch] = 0
            spikes_per_burst_org.append([])
            burst_durations_org.append([])
        else:
            n_bursts = len(burst_info)
            total_time_sec = len(signal_data) / fs
            burst_rates_org[ch] = n_bursts / total_time_sec

            # Spikes per burst
            n_spikes_vec = []
            durations_vec = []

            for s_idx, e_idx in burst_info:
                n_spikes = e_idx - s_idx + 1
                duration_sec = spike_times[e_idx] - spike_times[s_idx]

                n_spikes_vec.append(n_spikes)
                durations_vec.append(duration_sec * 1000)  # convert to ms

            spikes_per_burst_org.append(n_spikes_vec)
            burst_durations_org.append(durations_vec)

        # Diagnostic prints every 50 channels
        if (ch + 1) % 50 == 0 or ch == num_channels - 1:
            n_bursts_ch = len(spikes_per_burst_org[ch]) if spikes_per_burst_org[ch] else 0
            print(f'  ... done channel {ch + 1} (spikes={int(spike_counts_org[ch])}, bursts={n_bursts_ch})')

        # Find transitions (burst start/ends)
        burst_starts = np.where(~short_isi_padded[:-1] & short_isi_padded[1:])[0]
        burst_ends = np.where(short_isi_padded[:-1] & ~short_isi_padded[1:])[0] - 1

        # Validate bursts using pre/post quiet
        valid_bursts_idx = []
        burst_info = []

        for b in range(len(burst_starts)):
            s_idx = burst_starts[b]
            e_idx = burst_ends[b] + 1
            n_sp = e_idx - s_idx + 1

            if n_sp < min_spikes_per_burst:
                continue

            # Pre-ISI check
            if s_idx == 0:
                pre_ok = True
            else:
                pre_isi = spike_times[s_idx] - spike_times[s_idx - 1]
                pre_ok = (pre_isi >= min_isi_around_burst_ms / 1000)

            # Post-ISI check
            if e_idx == len(spike_times) - 1:
                post_ok = True
            else:
                post_isi = spike_times[e_idx + 1] - spike_times[e_idx]
                post_ok = (post_isi >= min_isi_around_burst_ms / 1000)

            if pre_ok and post_ok:
                valid_bursts_idx.append(b)
                burst_info.append((s_idx, e_idx))

        if len(burst_info) == 0:
            burst_rates_org[ch] = 0
            spikes_per_burst_org.append([])
            burst_durations_org.append([])
        else:
            n_bursts = len(burst_info)
            total_time_sec = len(signal_data) / fs
            burst_rates_org[ch] = n_bursts / total_time_sec

            # Spikes per burst
            n_spikes_vec = []
            durations_vec = []

            for s_idx, e_idx in burst_info:
                n_spikes = e_idx - s_idx + 1
                duration_sec = spike_times[e_idx] - spike_times[s_idx]

                n_spikes_vec.append(n_spikes)
                durations_vec.append(duration_sec * 1000)  # convert to ms

            spikes_per_burst_org.append(n_spikes_vec)
            burst_durations_org.append(durations_vec)

        # Diagnostic prints every 50 channels
        if (ch + 1) % 50 == 0 or ch == num_channels - 1:
            n_bursts_ch = len(spikes_per_burst_org[ch]) if spikes_per_burst_org[ch] else 0
            print(f'  ... done channel {ch + 1} (spikes={int(spike_counts_org[ch])}, bursts={n_bursts_ch})')

        # ---------- Plot diagnostics for one channel if requested ----------
        if PLOT_DIAG and ch == DIAG_CHANNEL:
            t_plot = np.arange(len(signal_data)) / fs

            fig, axes = plt.subplots(3, 1, figsize=(12, 10))
            fig.suptitle(f'Channel {ch + 1} Diagnostics (Organoid Parameters) - {condition_label}', fontsize=14)

            # Subplot 1: Filtered signal with threshold and spikes
            axes[0].plot(t_plot, signal_data, linewidth=0.5)
            axes[0].axhline(y=threshold, color='r', linestyle='--', linewidth=1.2)
            if len(true_spike_indices) > 0:
                axes[0].scatter(true_spike_indices / fs, signal_data[true_spike_indices],
                                s=20, c='k', marker='o')
            axes[0].set_xlabel('Time (s)')
            axes[0].set_ylabel('µV (filtered)')
            axes[0].set_title(
                f'Ch {ch + 1}: threshold={threshold:.3g}, spikes={spike_counts_org[ch]} - {condition_label}')
            axes[0].grid(True, alpha=0.3)

            # Subplot 2: ISI histogram
            axes[1].set_position([0.125, 0.35, 0.775, 0.2])  # Adjust position

            if len(spike_times) > 1:
                # Plot ISI scatter
                axes[1].plot(spike_times[:min(200, len(spike_times))],
                             signal_data[true_spike_indices[:min(200, len(true_spike_indices))]],
                             'bo', markersize=4)

                # Plot ISI histogram on secondary axis
                ax2 = axes[1].twinx()
                ax2.hist(ISIs * 1000, bins=50, alpha=0.5, color='orange')
                ax2.set_ylabel('Count', color='orange')
                ax2.tick_params(axis='y', labelcolor='orange')

            axes[1].set_xlabel('Time (s)')
            axes[1].set_ylabel('Amplitude (µV)', color='b')
            axes[1].set_title(f'Spike Times and ISI Distribution - {condition_label}')
            axes[1].grid(True, alpha=0.3)

            # Subplot 3: Zoom on first burst (if exists)
            axes[2].set_position([0.125, 0.05, 0.775, 0.2])  # Adjust position

            if len(burst_info) > 0:
                first_burst = burst_info[0]
                burst_time_range = [
                    spike_times[first_burst[0]] - 0.1,
                    spike_times[first_burst[1]] + 0.1
                ]

                idx_range = [
                    max(0, int(burst_time_range[0] * fs)),
                    min(len(signal_data), int(burst_time_range[1] * fs))
                ]

                tt = np.arange(idx_range[0], idx_range[1]) / fs
                axes[2].plot(tt, signal_data[idx_range[0]:idx_range[1]], linewidth=0.5)

                # Mark spikes in the burst
                burst_spike_indices = true_spike_indices[first_burst[0]:first_burst[1] + 1]
                axes[2].scatter(burst_spike_indices / fs, signal_data[burst_spike_indices],
                                s=50, c='r', marker='o', zorder=5)

                axes[2].set_xlabel('Time (s)')
                axes[2].set_ylabel('µV')
                axes[2].set_title(
                    f'Zoom on First Burst ({first_burst[1] - first_burst[0] + 1} spikes) - {condition_label}')
                axes[2].grid(True, alpha=0.3)
            else:
                axes[2].text(0.5, 0.5, 'No bursts detected',
                             horizontalalignment='center', verticalalignment='center',
                             transform=axes[2].transAxes, fontsize=12)
                axes[2].set_title(f'No Bursts Detected - {condition_label}')

            plt.tight_layout()
            # ========== CHANGE THIS LINE ==========
            full_path = os.path.join(save_folder, f'zoom_first_burst_{condition_label}.png')
            plt.savefig(full_path, dpi=300, bbox_inches='tight')
            plt.show()

    print('\n✅ Organoid burst detection complete with spike time collection!')
    active_channels_org = sum(1 for st in spike_times_all_org if len(st) > 0)
    total_spikes_org = sum(len(st) for st in spike_times_all_org)
    print(f'📊 Collected spike times for cross-correlation:')
    print(f'   Active channels: {active_channels_org}/{num_channels}')
    print(f'   Total spikes: {total_spikes_org}')
    print(f'   Mean spikes per active channel: {total_spikes_org / active_channels_org:.1f}')
    print('\n✅ Organoid burst detection complete.')

    # Calculate overall statistics for organoid detection
    mean_burst_rate_org = np.nanmean(burst_rates_org[burst_rates_org > 0])
    channels_with_bursts_org = np.sum(burst_rates_org > 0)

    print(f'Mean burst rate (organoid params): {mean_burst_rate_org:.4f} bursts/sec')
    print(f'Channels with bursts (organoid params): {channels_with_bursts_org}/{num_channels}')

    # Plot burst rate per channel (organoid parameters)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.bar(range(1, num_channels + 1), burst_rates_org, color=[0.2, 0.8, 0.4])
    plt.xlabel('Channel')
    plt.ylabel('Burst Rate (bursts/sec)')
    plt.title(
        f'Burst Rate per Channel (Organoid Params) - {condition_label}\nMean: {mean_burst_rate_org:.4f} bursts/sec')
    plt.grid(True, alpha=0.3)

    # Compare with previous detection method
    plt.subplot(1, 2, 2)
    x = np.arange(num_channels)
    width = 0.35

    plt.bar(x - width / 2, burst_rates, width, label='Standard Params', color=[0.2, 0.6, 0.8])
    plt.bar(x + width / 2, burst_rates_org, width, label='Organoid Params', color=[0.2, 0.8, 0.4])
    plt.xlabel('Channel')
    plt.ylabel('Burst Rate (bursts/sec)')
    plt.title(f'Comparison of Burst Detection Methods - {condition_label}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    # ========== CHANGE THIS LINE ==========
    full_path = os.path.join(save_folder, f'burst_per_channel_{condition_label}.png')
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Safely concatenate spikes_per_burst_org
    spikes_col_org = []
    for spb in spikes_per_burst_org:
        if len(spb) > 0:
            spikes_col_org.extend(spb)

    if len(spikes_col_org) > 0:
        all_spikes_per_burst_org = np.array(spikes_col_org)
        mean_spikes_per_burst_org = np.mean(all_spikes_per_burst_org)
        print(f'Mean spikes per burst (organoid): {mean_spikes_per_burst_org:.2f}')
    else:
        all_spikes_per_burst_org = np.array([])
        mean_spikes_per_burst_org = 0
        print('No bursts detected with organoid parameters.')

    # Safely concatenate burst_durations_org
    durations_col_org = []
    for bd in burst_durations_org:
        if len(bd) > 0:
            durations_col_org.extend(bd)

    if len(durations_col_org) > 0:
        all_durations_org = np.array(durations_col_org)

        # Plot burst duration distribution (organoid)
        plt.figure(figsize=(10, 6))
        plt.hist(all_durations_org, bins=30, color='purple', edgecolor='black', alpha=0.7)
        plt.xlabel('Burst Duration (ms)')
        plt.ylabel('Count')
        plt.title(f'Burst Duration Distribution (Organoid Params) - {condition_label}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        # ========== CHANGE THIS LINE ==========
        full_path = os.path.join(save_folder, f'burstduration_2_organoid_{condition_label}.png')
        plt.savefig(full_path, dpi=300, bbox_inches='tight')
        plt.show()

        # Print organoid burst statistics
        print(f'\nOrganoid Burst Statistics:')
        print(f'  Total bursts detected: {len(all_durations_org)}')
        print(f'  Mean burst duration: {np.mean(all_durations_org):.1f} ± {np.std(all_durations_org):.1f} ms')
        print(f'  Median burst duration: {np.median(all_durations_org):.1f} ms')
        print(f'  Range: [{np.min(all_durations_org):.1f}, {np.max(all_durations_org):.1f}] ms')
    else:
        all_durations_org = np.array([])
        print('No burst duration data available for organoid parameters.')

    # ========== MOVE THIS OUTSIDE THE ELSE BLOCK ==========
    # Save ONLY organoid burst analysis results (since standard params are empty)
    burst_comparison_results = {
        'organoid_params': {
            'burst_rates': burst_rates_org,
            'spikes_per_burst': spikes_per_burst_org,
            'burst_durations': burst_durations_org,
            'all_spikes_per_burst': all_spikes_per_burst_org,
            'all_durations': all_durations_org,
            'mean_burst_rate': mean_burst_rate_org,
            'params': {
                'bp_low': bp_low,
                'bp_high': bp_high,
                'threshold_method': threshold_method,
                'mad_mult': mad_mult,
                'std_mult': std_mult,
                'max_isi_in_burst_ms': max_isi_in_burst_ms,
                'min_isi_around_burst_ms': min_isi_around_burst_ms,
                'min_spikes_per_burst': min_spikes_per_burst,
                'refractory_ms': refractory_ms
            }
        },
        'spike_counts': {
            'organoid': spike_counts_org
        }
    }

    # ========== CHANGE THIS LINE ==========
    comparison_file = os.path.join(save_folder, f'burst_comparison_results_{condition_label}.npy')
    np.save(comparison_file, burst_comparison_results, allow_pickle=True)
    print(f'\nBurst comparison results saved to: {comparison_file}')

    # Summary comparison
    print('\n' + '=' * 80)
    print('SUMMARY - ORGANOID PARAMETERS ONLY')
    print('=' * 80)

    print(f'\nOrganoid Parameters:')
    print(f'  Channels with bursts: {channels_with_bursts_org}/{num_channels}')
    print(f'  Mean burst rate: {mean_burst_rate_org:.4f} bursts/sec')
    if len(all_spikes_per_burst_org) > 0:
        print(f'  Mean spikes per burst: {mean_spikes_per_burst_org:.2f}')
    else:
        print('  No bursts detected')

    print(f"Organoid Mean burst rate: {mean_burst_rate_org:.4f} bursts/sec")

    print('\n✅ All burst detection analyses complete!')

    # Compile all results
    results_dict = {
        # Spike data
        'spike_times_all': spike_times_all,

        # Burst data - ONLY organoid parameters
        'burst_comparison_results': burst_comparison_results,

        # ISI data
        'all_ISIs_ms_clean': all_ISIs_ms_clean,
        'mean_ISI': mean_ISI,
        'median_ISI': median_ISI,
        'std_ISI': std_ISI,

        # Spectral data
        'Pxx_all_bp': Pxx_all_bp,
        'freqs_psd': freqs_psd,
        'theta_power_per_ch': theta_power_per_ch if 'theta_power_per_ch' in locals() else None,

        # Trace data
        'trace_uV': trace_uV,

        # Recording info
        'recording_duration': total_time_sec if 'total_time_sec' in locals() else 50.6,
        'sampling_rate': fs
    }

    def create_spike_trains(spike_times_all, total_duration, fs, bin_size_ms=1):
        """
        Convert spike times to binary spike trains

        Parameters:
        - spike_times_all: list of arrays with spike times per channel (seconds)
        - total_duration: total recording duration (seconds)
        - fs: sampling rate (Hz)
        - bin_size_ms: bin size in milliseconds

        Returns:
        - spike_trains: (n_channels, n_bins) array with spike counts
        - time_bins: center times of bins
        """
        print('\n' + '=' * 60)
        print('CREATING SPIKE TRAINS')
        print('=' * 60)

        n_channels = len(spike_times_all)
        bin_size = bin_size_ms / 1000  # convert to seconds
        n_bins = int(np.ceil(total_duration / bin_size))

        spike_trains = np.zeros((n_channels, n_bins), dtype=np.int16)

        for ch in range(n_channels):
            if len(spike_times_all[ch]) > 0:
                # Convert spike times to bin indices
                bin_indices = (spike_times_all[ch] / bin_size).astype(int)
                bin_indices = bin_indices[bin_indices < n_bins]

                # Count spikes per bin
                unique_bins, counts = np.unique(bin_indices, return_counts=True)
                spike_trains[ch, unique_bins] = counts

            if (ch + 1) % 500 == 0:
                print(f'  Processed {ch + 1}/{n_channels} channels')

        time_bins = np.arange(n_bins) * bin_size + bin_size / 2

        # Calculate firing rates
        active_channels = np.sum(np.sum(spike_trains, axis=1) > 0)
        total_spikes = np.sum(spike_trains)
        mean_firing_rate = total_spikes / n_channels / total_duration

        print(f'\n📊 Spike Train Summary:')
        print(f'  Shape: {n_channels} channels × {n_bins} bins')
        print(f'  Bin size: {bin_size_ms} ms')
        print(f'  Active channels: {active_channels}/{n_channels}')
        print(f'  Total spikes: {total_spikes}')
        print(f'  Mean firing rate: {mean_firing_rate:.2f} Hz')

        return spike_trains, time_bins

    def compute_region_cross_correlation(spike_trains, regions, region1, region2,
                                         max_lag_ms=100, bin_size_ms=1):
        """
        Compute cross-correlation between two spatial regions

        Parameters:
        - spike_trains: (n_channels, n_bins) array
        - regions: dictionary with region indices
        - region1, region2: names of regions to compare
        - max_lag_ms: maximum lag to compute
        - bin_size_ms: bin size in milliseconds

        Returns:
        - mean_corr: mean cross-correlation
        - lags_ms: lag values
        - all_corrs: all individual correlations
        - stats: dictionary with peak correlation and lag
        """
        from scipy import signal

        idx1 = regions[region1]
        idx2 = regions[region2]

        if len(idx1) == 0 or len(idx2) == 0:
            print(f"  ⚠️ Empty region: {region1}({len(idx1)}) or {region2}({len(idx2)})")
            return None, None, None, None

        print(f"\n  Computing {region1} ({len(idx1)} ch) ↔ {region2} ({len(idx2)} ch)")

        # Calculate max lag in bins
        max_lag_bins = int(max_lag_ms // bin_size_ms)

        all_corrs = []

        # For computational efficiency, sample if too many pairs
        max_pairs = 500  # Adjust based on your server
        n_pairs = len(idx1) * len(idx2)

        if n_pairs > max_pairs:
            print(f"    Large number of pairs ({n_pairs}), sampling {max_pairs} pairs")
            # Randomly sample pairs
            rng = np.random.default_rng(42)
            pairs_to_compute = min(max_pairs, n_pairs)

            for _ in range(pairs_to_compute):
                i = rng.choice(idx1)
                j = rng.choice(idx2)

                train1 = spike_trains[i, :]
                train2 = spike_trains[j, :]

                # Skip if no spikes
                if np.sum(train1) == 0 or np.sum(train2) == 0:
                    continue

                # Compute cross-correlation
                corr = signal.correlate(train1 - np.mean(train1),
                                        train2 - np.mean(train2),
                                        mode='same')

                # Normalize
                denom = np.sqrt(np.sum((train1 - np.mean(train1)) ** 2) *
                                np.sum((train2 - np.mean(train2)) ** 2))
                if denom > 0:
                    corr = corr / denom
                    all_corrs.append(corr)
        else:
            # All pairs
            for i in idx1:
                for j in idx2:
                    train1 = spike_trains[i, :]
                    train2 = spike_trains[j, :]

                    if np.sum(train1) == 0 or np.sum(train2) == 0:
                        continue

                    corr = signal.correlate(train1 - np.mean(train1),
                                            train2 - np.mean(train2),
                                            mode='same')

                    denom = np.sqrt(np.sum((train1 - np.mean(train1)) ** 2) *
                                    np.sum((train2 - np.mean(train2)) ** 2))
                    if denom > 0:
                        corr = corr / denom
                        all_corrs.append(corr)

        if len(all_corrs) == 0:
            print(f"    No valid pairs found")
            return None, None, None, None

        all_corrs = np.array(all_corrs)

        # Calculate lags
        n_bins = all_corrs.shape[1]
        center = n_bins // 2
        lags_bins = np.arange(n_bins) - center
        lags_ms = lags_bins * bin_size_ms

        # Keep only within max lag
        lag_mask = np.abs(lags_ms) <= max_lag_ms
        all_corrs = all_corrs[:, lag_mask]
        lags_ms = lags_ms[lag_mask]

        # Mean correlation
        mean_corr = np.mean(all_corrs, axis=0)

        # Find peak
        peak_idx = np.argmax(np.abs(mean_corr))
        peak_corr = mean_corr[peak_idx]
        peak_lag = lags_ms[peak_idx]

        # Statistics
        stats = {
            'peak_correlation': peak_corr,
            'peak_lag_ms': peak_lag,
            'n_pairs': len(all_corrs),
            'n_pairs_total': n_pairs,
            'mean_correlation': np.mean(np.abs(mean_corr)),
            'std_correlation': np.std(all_corrs.flatten())
        }

        print(f"    Peak: r={peak_corr:.4f} @ lag={peak_lag:.1f}ms ({stats['n_pairs']} pairs)")

        return mean_corr, lags_ms, all_corrs, stats

    def analyze_all_region_pairs(spike_trains, regions, save_folder, condition_label,
                                 bin_size_ms=1, max_lag_ms=100):
        """
        Compute cross-correlations between all region pairs
        """
        print('\n' + '=' * 60)
        print('CROSS-CORRELATION ANALYSIS')
        print('=' * 60)

        # Define region pairs to analyze
        region_pairs = [
            # Long-range diagonal pairs
            ('Q1_top_left', 'Q4_bottom_right'),
            ('Q2_top_right', 'Q3_bottom_left'),
            ('far_top_left', 'far_bottom_right'),
            ('far_top_right', 'far_bottom_left'),

            # Half vs half
            ('top_half_rows', 'bottom_half_rows'),
            ('left_half_cols', 'right_half_cols'),

            # Center vs edge
            ('center', 'edge'),

            # Adjacent quadrants (control)
            ('Q1_top_left', 'Q2_top_right'),
            ('Q1_top_left', 'Q3_bottom_left'),
            ('Q4_bottom_right', 'Q2_top_right'),
            ('Q4_bottom_right', 'Q3_bottom_left'),

            # Far vs near
            ('far_top_left', 'far_top_right'),
            ('far_bottom_left', 'far_bottom_right')
        ]

        results = {}

        # Create figure for all pairs
        n_pairs = len(region_pairs)
        n_cols = 4
        n_rows = int(np.ceil(n_pairs / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
        axes = axes.flatten()

        for idx, (r1, r2) in enumerate(region_pairs):
            if r1 not in regions or r2 not in regions:
                print(f"  Skipping {r1}↔{r2} - region not defined")
                continue

            mean_corr, lags_ms, all_corrs, stats = compute_region_cross_correlation(
                spike_trains, regions, r1, r2, max_lag_ms, bin_size_ms
            )

            if mean_corr is not None:
                results[f"{r1}_to_{r2}"] = {
                    'mean_correlation': mean_corr,
                    'lags_ms': lags_ms,
                    'all_correlations': all_corrs,
                    'stats': stats
                }

                # Plot
                ax = axes[idx]

                # Plot mean with confidence interval
                ax.plot(lags_ms, mean_corr, 'b-', linewidth=2, label='Mean')

                # Add 25-75 percentile band
                lower = np.percentile(all_corrs, 25, axis=0)
                upper = np.percentile(all_corrs, 75, axis=0)
                ax.fill_between(lags_ms, lower, upper, alpha=0.3, color='b')

                ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
                ax.axvline(x=0, color='k', linestyle='--', alpha=0.5)

                # Mark peak
                peak_idx = np.argmax(np.abs(mean_corr))
                ax.plot(lags_ms[peak_idx], mean_corr[peak_idx], 'ro', markersize=8)

                ax.set_xlabel('Lag (ms)')
                ax.set_ylabel('Correlation')
                ax.set_title(f'{r1} ↔ {r2}\nr={stats["peak_correlation"]:.3f} @ {stats["peak_lag_ms"]:.1f}ms')
                ax.grid(True, alpha=0.3)
                ax.set_xlim([-max_lag_ms, max_lag_ms])

        # Hide unused subplots
        for idx in range(len(results), len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle(f'Cross-Correlation Analysis - {condition_label}', fontsize=16, fontweight='bold')
        plt.tight_layout()

        # Save
        save_path = os.path.join(save_folder, f'cross_correlations_{condition_label}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        # Print summary table
        print('\n📊 Connectivity Summary:')
        print('-' * 80)
        print(f"{'Region Pair':<35} {'Peak Corr':<12} {'Peak Lag(ms)':<12} {'N Pairs':<10} {'Significant?'}")
        print('-' * 80)

        # Find threshold for significance (95th percentile of absolute correlations)
        all_peaks = [res['stats']['peak_correlation'] for res in results.values()]
        threshold = np.percentile(np.abs(all_peaks), 95)

        for pair_name, res in results.items():
            stats = res['stats']
            significant = '✓' if np.abs(stats['peak_correlation']) > threshold else ''
            print(
                f"{pair_name:<35} {stats['peak_correlation']:>10.4f}     {stats['peak_lag_ms']:>8.1f}      {stats['n_pairs']:<10} {significant:>5}")

        return results, threshold

    def create_connectivity_matrix(spike_trains, regions, save_folder, condition_label):
        """
        Create a connectivity matrix between all regions
        """
        print('\n' + '=' * 60)
        print('CONNECTIVITY MATRIX')
        print('=' * 60)

        region_names = ['Q1_top_left', 'Q2_top_right', 'Q3_bottom_left', 'Q4_bottom_right',
                        'top_half_rows', 'bottom_half_rows', 'left_half_cols', 'right_half_cols',
                        'center', 'edge']

        # Only include regions that exist
        valid_regions = [r for r in region_names if r in regions and len(regions[r]) > 0]
        n_regions = len(valid_regions)

        # Initialize connectivity matrix
        conn_matrix = np.zeros((n_regions, n_regions))
        lag_matrix = np.zeros((n_regions, n_regions))

        for i, r1 in enumerate(valid_regions):
            for j, r2 in enumerate(valid_regions):
                if i == j:
                    conn_matrix[i, j] = 1.0  # Self-correlation
                    lag_matrix[i, j] = 0
                else:
                    mean_corr, lags_ms, _, stats = compute_region_cross_correlation(
                        spike_trains, regions, r1, r2, max_lag_ms=100, bin_size_ms=1
                    )

                    if stats is not None:
                        conn_matrix[i, j] = stats['peak_correlation']
                        lag_matrix[i, j] = stats['peak_lag_ms']

        # Plot connectivity matrix
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Correlation matrix
        im1 = axes[0].imshow(conn_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        axes[0].set_xticks(np.arange(n_regions))
        axes[0].set_yticks(np.arange(n_regions))
        axes[0].set_xticklabels(valid_regions, rotation=45, ha='right')
        axes[0].set_yticklabels(valid_regions)
        axes[0].set_title('Peak Correlation Matrix')
        plt.colorbar(im1, ax=axes[0])

        # Add correlation values
        for i in range(n_regions):
            for j in range(n_regions):
                text = axes[0].text(j, i, f'{conn_matrix[i, j]:.2f}',
                                    ha="center", va="center",
                                    color="white" if np.abs(conn_matrix[i, j]) > 0.5 else "black")

        # Lag matrix
        im2 = axes[1].imshow(lag_matrix, cmap='coolwarm', aspect='auto')
        axes[1].set_xticks(np.arange(n_regions))
        axes[1].set_yticks(np.arange(n_regions))
        axes[1].set_xticklabels(valid_regions, rotation=45, ha='right')
        axes[1].set_yticklabels(valid_regions)
        axes[1].set_title('Peak Lag Matrix (ms)')
        plt.colorbar(im2, ax=axes[1])

        plt.suptitle(f'Regional Connectivity - {condition_label}', fontsize=14, fontweight='bold')
        plt.tight_layout()

        # Save
        save_path = os.path.join(save_folder, f'connectivity_matrix_{condition_label}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        return conn_matrix, lag_matrix, valid_regions

    # ===== NOW WE NEED SPIKE TIMES - This comes from your existing code =====
    # Your existing spike detection code will populate spike_times_all
    # Make sure it runs BEFORE these new functions

    # ... [your existing spike detection code] ...
    # At the end of your spike detection, you should have spike_times_all

    # ===== ADD THESE LINES AFTER YOUR SPIKE DETECTION =====
    # Check if we have spike times
    if 'spike_times_all' in locals() and len(spike_times_all) > 0:
        # 1. Create spike trains
        spike_trains, time_bins = create_spike_trains(
            spike_times_all, total_time_sec, fs, bin_size_ms=1
        )

        # 2. Analyze all region pairs
        connectivity_results, threshold = analyze_all_region_pairs(
            spike_trains, regions, results_folder, condition_label,
            bin_size_ms=1, max_lag_ms=100
        )

        # 3. Create connectivity matrix
        conn_matrix, lag_matrix, valid_regions = create_connectivity_matrix(
            spike_trains, regions, results_folder, condition_label
        )

        # 4. Save results
        connectivity_data = {
            'connectivity_results': connectivity_results,
            'conn_matrix': conn_matrix,
            'lag_matrix': lag_matrix,
            'valid_regions': valid_regions,
            'threshold': threshold,
            'spike_trains': spike_trains,
            'time_bins': time_bins
        }

        # Save to file
        conn_file = os.path.join(results_folder, f'connectivity_results_{condition_label}.npy')
        np.save(conn_file, connectivity_data, allow_pickle=True)
        print(f'\n✅ Connectivity results saved to: {conn_file}')
        # ===== CROSS-CORRELATION ANALYSIS FOR STANDARD PARAMETERS =====
        # Check if we have spike times from standard parameters
        if 'spike_times_all' in locals() and len(spike_times_all) > 0:
            print('\n' + '=' * 60)
            print('CROSS-CORRELATION ANALYSIS (STANDARD PARAMETERS)')
            print('=' * 60)

            # 1. Create spike trains
            spike_trains_std, time_bins_std = create_spike_trains(
                spike_times_all, total_time_sec, fs, bin_size_ms=1
            )

            # 2. Analyze all region pairs
            connectivity_results_std, threshold_std = analyze_all_region_pairs(
                spike_trains_std, regions, results_folder, f"{condition_label}_STD",
                bin_size_ms=1, max_lag_ms=100
            )

            # 3. Create connectivity matrix
            conn_matrix_std, lag_matrix_std, valid_regions_std = create_connectivity_matrix(
                spike_trains_std, regions, results_folder, f"{condition_label}_STD"
            )

            # 4. Save results
            connectivity_data_std = {
                'connectivity_results': connectivity_results_std,
                'conn_matrix': conn_matrix_std,
                'lag_matrix': lag_matrix_std,
                'valid_regions': valid_regions_std,
                'threshold': threshold_std,
                'spike_trains': spike_trains_std,
                'time_bins': time_bins_std,
                'parameters': {
                    'method': 'standard',
                    'description': 'Standard parameters (no filter, -4*std threshold)'
                }
            }

            # Save to file
            conn_file_std = os.path.join(results_folder, f'connectivity_results_{condition_label}_STD.npy')
            np.save(conn_file_std, connectivity_data_std, allow_pickle=True)
            print(f'\n✅ Standard connectivity results saved to: {conn_file_std}')

        # ===== CROSS-CORRELATION ANALYSIS FOR ORGANOID/MAD PARAMETERS =====
        # Check if we have spike times from organoid parameters
        if 'spike_times_all_org' in locals() and len(spike_times_all_org) > 0:
            print('\n' + '=' * 60)
            print('CROSS-CORRELATION ANALYSIS (ORGANOID/MAD PARAMETERS)')
            print('=' * 60)

            # 1. Create spike trains
            spike_trains_org, time_bins_org = create_spike_trains(
                spike_times_all_org, total_time_sec, fs, bin_size_ms=1
            )

            # 2. Analyze all region pairs
            connectivity_results_org, threshold_org = analyze_all_region_pairs(
                spike_trains_org, regions, results_folder, f"{condition_label}_ORG",
                bin_size_ms=1, max_lag_ms=100
            )

            # 3. Create connectivity matrix
            conn_matrix_org, lag_matrix_org, valid_regions_org = create_connectivity_matrix(
                spike_trains_org, regions, results_folder, f"{condition_label}_ORG"
            )

            # 4. Save results
            connectivity_data_org = {
                'connectivity_results': connectivity_results_org,
                'conn_matrix': conn_matrix_org,
                'lag_matrix': lag_matrix_org,
                'valid_regions': valid_regions_org,
                'threshold': threshold_org,
                'spike_trains': spike_trains_org,
                'time_bins': time_bins_org,
                'parameters': {
                    'method': 'organoid_MAD',
                    'bp_low': bp_low,
                    'bp_high': bp_high,
                    'threshold_method': threshold_method,
                    'mad_mult': mad_mult if threshold_method == 'mad' else std_mult,
                    'refractory_ms': refractory_ms,
                    'alignment': do_alignment if 'do_alignment' in locals() else False
                }
            }

            # Save to file
            conn_file_org = os.path.join(results_folder, f'connectivity_results_{condition_label}_ORG.npy')
            np.save(conn_file_org, connectivity_data_org, allow_pickle=True)
            print(f'\n✅ Organoid connectivity results saved to: {conn_file_org}')

        # ===== COMPARISON OF BOTH METHODS =====
        if ('spike_times_all' in locals() and len(spike_times_all) > 0 and
                'spike_times_all_org' in locals() and len(spike_times_all_org) > 0):

            print('\n' + '=' * 60)
            print('COMPARING STANDARD VS ORGANOID PARAMETERS')
            print('=' * 60)

            # Compare spike detection statistics
            spikes_per_ch_std = [len(st) for st in spike_times_all]
            spikes_per_ch_org = [len(st) for st in spike_times_all_org]

            fig, axes = plt.subplots(2, 3, figsize=(18, 10))

            # Plot 1: Spike count distribution comparison
            ax = axes[0, 0]
            ax.hist(spikes_per_ch_std, bins=50, alpha=0.7, label='Standard', color='blue', edgecolor='black')
            ax.hist(spikes_per_ch_org, bins=50, alpha=0.7, label='Organoid/MAD', color='green', edgecolor='black')
            ax.set_xlabel('Spikes per channel')
            ax.set_ylabel('Count')
            ax.set_title('Spike Count Distribution')
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Plot 2: Scatter plot of spike counts
            ax = axes[0, 1]
            ax.scatter(spikes_per_ch_std, spikes_per_ch_org, alpha=0.3, s=10, c='purple')
            ax.set_xlabel('Standard spikes/ch')
            ax.set_ylabel('Organoid spikes/ch')
            ax.set_title('Spike Count Correlation')
            ax.grid(True, alpha=0.3)

            # Add diagonal line
            max_val = max(max(spikes_per_ch_std), max(spikes_per_ch_org))
            ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='y=x')
            ax.legend()

            # Plot 3: Ratio distribution
            ax = axes[0, 2]
            ratio = np.array(spikes_per_ch_org) / (np.array(spikes_per_ch_std) + 1)
            ax.hist(ratio, bins=50, color='orange', edgecolor='black', alpha=0.7)
            ax.set_xlabel('Organoid/Standard ratio')
            ax.set_ylabel('Count')
            ax.set_title('Spike Count Ratio')
            ax.axvline(x=1, color='r', linestyle='--', alpha=0.5)
            ax.grid(True, alpha=0.3)

            # Plot 4: Active channels comparison
            ax = axes[1, 0]
            active_std = np.sum(np.array(spikes_per_ch_std) > 0)
            active_org = np.sum(np.array(spikes_per_ch_org) > 0)
            bars = ax.bar(['Standard', 'Organoid'], [active_std, active_org],
                          color=['blue', 'green'], alpha=0.7)
            ax.set_ylabel('Number of active channels')
            ax.set_title('Active Channels')
            ax.grid(True, alpha=0.3, axis='y')

            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                        f'{int(height)}', ha='center', va='bottom')

            # Plot 5: Total spikes comparison
            ax = axes[1, 1]
            total_std = np.sum(spikes_per_ch_std)
            total_org = np.sum(spikes_per_ch_org)
            bars = ax.bar(['Standard', 'Organoid'], [total_std, total_org],
                          color=['blue', 'green'], alpha=0.7)
            ax.set_ylabel('Total spikes')
            ax.set_title('Total Spikes Detected')
            ax.grid(True, alpha=0.3, axis='y')

            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                        f'{int(height):,}', ha='center', va='bottom')

            # Plot 6: Summary statistics
            ax = axes[1, 2]
            ax.axis('off')

            # Create summary text
            summary_text = (
                f"SUMMARY STATISTICS:\n"
                f"==================\n\n"
                f"STANDARD PARAMETERS:\n"
                f"  Active channels: {active_std}/{len(spikes_per_ch_std)}\n"
                f"  Total spikes: {total_std:,}\n"
                f"  Mean spikes/ch: {np.mean(spikes_per_ch_std):.1f}\n"
                f"  Median spikes/ch: {np.median(spikes_per_ch_std):.1f}\n\n"
                f"ORGANOID PARAMETERS:\n"
                f"  Active channels: {active_org}/{len(spikes_per_ch_org)}\n"
                f"  Total spikes: {total_org:,}\n"
                f"  Mean spikes/ch: {np.mean(spikes_per_ch_org):.1f}\n"
                f"  Median spikes/ch: {np.median(spikes_per_ch_org):.1f}\n\n"
                f"DIFFERENCES:\n"
                f"  Active channels Δ: {active_org - active_std}\n"
                f"  Total spikes Δ: {total_org - total_std:,}\n"
                f"  Mean ratio: {np.mean(ratio):.2f}"
            )

            ax.text(0.1, 0.95, summary_text, transform=ax.transAxes,
                    fontsize=10, verticalalignment='top',
                    fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

            plt.suptitle(f'Spike Detection Comparison: Standard vs Organoid Parameters - {condition_label}',
                         fontsize=14, fontweight='bold')
            plt.tight_layout()

            # Save comparison figure
            comp_file = os.path.join(results_folder, f'spike_detection_comparison_{condition_label}.png')
            plt.savefig(comp_file, dpi=300, bbox_inches='tight')
            plt.show()
            print(f'✅ Comparison figure saved to: {comp_file}')

            # Optional: Compare peak correlations for a key region pair
            if 'connectivity_results_std' in locals() and 'connectivity_results_org' in locals():
                print('\n📊 Cross-Correlation Comparison (Long-range pairs):')
                print('-' * 80)
                print(f"{'Region Pair':<35} {'STD r':<12} {'ORG r':<12} {'Difference':<12}")
                print('-' * 80)

                for pair in ['Q1_top_left_to_Q4_bottom_right', 'far_top_left_to_far_bottom_right']:
                    if pair in connectivity_results_std and pair in connectivity_results_org:
                        r_std = connectivity_results_std[pair]['stats']['peak_correlation']
                        r_org = connectivity_results_org[pair]['stats']['peak_correlation']
                        diff = r_org - r_std
                        print(f"{pair:<35} {r_std:>10.4f}     {r_org:>10.4f}     {diff:>+10.4f}")

        # Add to results dictionary (optional - you can include both or neither)
        results_dict = {
            # Spike data - you can include both
            'spike_times_all': spike_times_all,
            'spike_times_all_org': spike_times_all_org if 'spike_times_all_org' in locals() else None,

            # Burst data
            'burst_comparison_results': burst_comparison_results,

            # ISI data
            'all_ISIs_ms_clean': all_ISIs_ms_clean,
            'mean_ISI': mean_ISI,
            'median_ISI': median_ISI,
            'std_ISI': std_ISI,

            # Spectral data
            'Pxx_all_bp': Pxx_all_bp,
            'freqs_psd': freqs_psd,
            'theta_power_per_ch': theta_power_per_ch if 'theta_power_per_ch' in locals() else None,

            # Trace data
            'trace_uV': trace_uV,

            # Recording info
            'recording_duration': total_time_sec if 'total_time_sec' in locals() else 50.6,
            'sampling_rate': fs
        }
        # Add to results dictionary
        results_dict['connectivity'] = connectivity_data
    # Call the save function
    try:
        structured_results = save_structured_results(
            all_results=results_dict,
            condition_label=condition_label,
            results_folder=results_folder,
            experiment_name=experiment_name
        )
        print(f"\n{'=' * 60}")
        print(f"STRUCTURED RESULTS SAVED FOR {condition_label}")
        print(f"{'=' * 60}")

        return structured_results
    except Exception as e:
        print(f"Warning: Could not save structured results: {e}")
        return results_dict
    # ============================================
    # KEEP YOUR EXISTING if __name__ == "__main__": block
    # ============================================

    # Call the function to run everything
    if __name__ == "__main__":
        process_neuro_data()

