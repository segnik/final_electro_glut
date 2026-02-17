# electrostats.py - UPDATED VERSION with spike-time burst analysis
import numpy as np
import scipy.stats as stats
import h5py
import matplotlib.pyplot as plt
from scipy import signal
import warnings
import os
import pickle
import seaborn as sns

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def compare_average_spike_shapes(avg_spike_file_iso, avg_spike_file_c9, label1='ISO_Glut', label2='C9_Glut'):
    """
    Compare average spike shapes from saved average spike data
    """
    print('\n' + '=' * 60)
    print('COMPARING AVERAGE SPIKE SHAPES')
    print('=' * 60)

    # Load saved average spike data - handle multiple formats
    def load_spike_data(file_path):
        """Helper function to load spike data from various formats"""
        if file_path.endswith('.h5') or file_path.endswith('.hdf5'):
            return load_h5_data(file_path)
        elif file_path.endswith('.npz'):
            # For NPZ files (numpy compressed)
            data = np.load(file_path, allow_pickle=True)
            # Convert to dictionary for consistent access
            return {key: data[key] for key in data.files}
        elif file_path.endswith('.pkl'):
            # For pickle files
            import pickle
            with open(file_path, 'rb') as f:
                return pickle.load(f)
        elif file_path.endswith('.npy'):
            # For single numpy object files
            return np.load(file_path, allow_pickle=True).item()
        else:
            print(f"⚠️ Unknown file format: {file_path}")
            return None

    # Load both files
    iso_avg_data = load_spike_data(avg_spike_file_iso)
    c9_avg_data = load_spike_data(avg_spike_file_c9)

    if iso_avg_data is None or c9_avg_data is None:
        print("❌ Failed to load one or both spike data files")
        return None

    # FIXED: Extract data with proper None checking (no 'or' with arrays)
    # For ISO data
    iso_avg_waveform = iso_avg_data.get('average_spike_waveform')
    if iso_avg_waveform is None:
        iso_avg_waveform = iso_avg_data.get('average_waveform')

    iso_sem = iso_avg_data.get('sem_spike_waveform')
    if iso_sem is None:
        iso_sem = iso_avg_data.get('waveform_sem')

    iso_time = iso_avg_data.get('spike_waveform_time')
    if iso_time is None:
        iso_time = iso_avg_data.get('waveform_time')

    # For C9 data
    c9_avg_waveform = c9_avg_data.get('average_spike_waveform')
    if c9_avg_waveform is None:
        c9_avg_waveform = c9_avg_data.get('average_waveform')

    c9_sem = c9_avg_data.get('sem_spike_waveform')
    if c9_sem is None:
        c9_sem = c9_avg_data.get('waveform_sem')

    c9_time = c9_avg_data.get('spike_waveform_time')
    if c9_time is None:
        c9_time = c9_avg_data.get('waveform_time')

    # Check if we have the required data
    if iso_avg_waveform is None or c9_avg_waveform is None:
        print("⚠️ Could not find average spike waveforms in saved data")
        print(f"ISO data keys: {list(iso_avg_data.keys())}")
        print(f"C9 data keys: {list(c9_avg_data.keys())}")
        return None

    # Ensure time arrays match
    if iso_time is None:
        iso_time = np.arange(len(iso_avg_waveform))
    if c9_time is None:
        c9_time = np.arange(len(c9_avg_waveform))

    # Make time in milliseconds (assuming 20 kHz sampling)
    iso_time_ms = iso_time * 1000 / 20000  # Convert to ms
    c9_time_ms = c9_time * 1000 / 20000

    # Center around 0
    iso_time_ms = iso_time_ms - iso_time_ms[len(iso_time_ms) // 2]
    c9_time_ms = c9_time_ms - c9_time_ms[len(c9_time_ms) // 2]

    # Calculate additional statistics
    iso_peak = np.min(iso_avg_waveform)  # Most negative point
    c9_peak = np.min(c9_avg_waveform)

    iso_peak_time = iso_time_ms[np.argmin(iso_avg_waveform)]
    c9_peak_time = c9_time_ms[np.argmin(c9_avg_waveform)]

    # Calculate spike width at half amplitude
    iso_half_amp = iso_peak / 2
    c9_half_amp = c9_peak / 2

    # Find width crossing points (simplified)
    iso_crossings = np.where(iso_avg_waveform <= iso_half_amp)[0]
    c9_crossings = np.where(c9_avg_waveform <= c9_half_amp)[0]

    if len(iso_crossings) >= 2:
        iso_width = iso_time_ms[iso_crossings[-1]] - iso_time_ms[iso_crossings[0]]
    else:
        iso_width = np.nan

    if len(c9_crossings) >= 2:
        c9_width = c9_time_ms[c9_crossings[-1]] - c9_time_ms[c9_crossings[0]]
    else:
        c9_width = np.nan

    # Print statistics
    print(f"\n{label1} Spike Shape Statistics:")
    print(f"  Peak amplitude: {iso_peak:.2f} µV at {iso_peak_time:.2f} ms")
    print(f"  Width at half amplitude: {iso_width:.2f} ms" if not np.isnan(
        iso_width) else "  Width at half amplitude: N/A")
    print(f"  Waveform duration: {iso_time_ms[-1] - iso_time_ms[0]:.2f} ms")

    print(f"\n{label2} Spike Shape Statistics:")
    print(f"  Peak amplitude: {c9_peak:.2f} µV at {c9_peak_time:.2f} ms")
    print(
        f"  Width at half amplitude: {c9_width:.2f} ms" if not np.isnan(c9_width) else "  Width at half amplitude: N/A")
    print(f"  Waveform duration: {c9_time_ms[-1] - c9_time_ms[0]:.2f} ms")

    # Percentage difference
    if not np.isnan(iso_peak) and not np.isnan(c9_peak) and iso_peak != 0:
        pct_diff = ((c9_peak - iso_peak) / abs(iso_peak)) * 100
        print(f"\nPeak amplitude difference: {pct_diff:.1f}%")
        if pct_diff > 0:
            print(f"  {label2} spikes are {pct_diff:.1f}% larger than {label1}")
        else:
            print(f"  {label2} spikes are {abs(pct_diff):.1f}% smaller than {label1}")

    # Create comprehensive plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Overlayed waveforms
    axes[0, 0].plot(iso_time_ms, iso_avg_waveform, 'b-', linewidth=3, label=label1)
    if iso_sem is not None:
        axes[0, 0].fill_between(iso_time_ms,
                                iso_avg_waveform - iso_sem,
                                iso_avg_waveform + iso_sem,
                                color='blue', alpha=0.2)

    axes[0, 0].plot(c9_time_ms, c9_avg_waveform, 'r-', linewidth=3, label=label2)
    if c9_sem is not None:
        axes[0, 0].fill_between(c9_time_ms,
                                c9_avg_waveform - c9_sem,
                                c9_avg_waveform + c9_sem,
                                color='red', alpha=0.2)

    axes[0, 0].set_xlabel('Time (ms)', fontsize=12)
    axes[0, 0].set_ylabel('Voltage (µV)', fontsize=12)
    axes[0, 0].set_title('Average Spike Waveform Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=12)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[0, 0].set_xlim([-2, 2])

    # Mark peaks
    axes[0, 0].plot(iso_peak_time, iso_peak, 'bo', markersize=8, label=f'{label1} peak')
    axes[0, 0].plot(c9_peak_time, c9_peak, 'ro', markersize=8, label=f'{label2} peak')

    # 2. Difference plot
    axes[0, 1].plot(iso_time_ms, iso_avg_waveform - c9_avg_waveform, 'g-', linewidth=2)
    axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[0, 1].fill_between(iso_time_ms, 0, iso_avg_waveform - c9_avg_waveform,
                            where=(iso_avg_waveform - c9_avg_waveform) > 0,
                            color='blue', alpha=0.3, label=f'{label1} > {label2}')
    axes[0, 1].fill_between(iso_time_ms, 0, iso_avg_waveform - c9_avg_waveform,
                            where=(iso_avg_waveform - c9_avg_waveform) < 0,
                            color='red', alpha=0.3, label=f'{label2} > {label1}')

    axes[0, 1].set_xlabel('Time (ms)', fontsize=12)
    axes[0, 1].set_ylabel('Voltage Difference (µV)', fontsize=12)
    axes[0, 1].set_title('Spike Waveform Difference', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_xlim([-2, 2])

    # 3. Peak comparison bar plot
    axes[1, 0].bar([0, 1], [abs(iso_peak), abs(c9_peak)], color=['blue', 'red'], alpha=0.7)
    axes[1, 0].set_xticks([0, 1])
    axes[1, 0].set_xticklabels([label1, label2])
    axes[1, 0].set_ylabel('Peak Amplitude (µV, absolute)', fontsize=12)
    axes[1, 0].set_title('Peak Amplitude Comparison', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # Add values on bars
    for i, val in enumerate([abs(iso_peak), abs(c9_peak)]):
        axes[1, 0].text(i, val, f'{val:.2f}', ha='center', va='bottom', fontweight='bold')

    # 4. Statistics summary
    axes[1, 1].axis('off')
    stats_text = f"Spike Shape Statistics:\n\n"
    stats_text += f"{label1}:\n"
    stats_text += f"  Peak: {iso_peak:.2f} µV\n"
    if not np.isnan(iso_width):
        stats_text += f"  Width: {iso_width:.2f} ms\n"
    stats_text += f"\n{label2}:\n"
    stats_text += f"  Peak: {c9_peak:.2f} µV\n"
    if not np.isnan(c9_width):
        stats_text += f"  Width: {c9_width:.2f} ms\n"

    if not np.isnan(iso_peak) and not np.isnan(c9_peak) and iso_peak != 0:
        pct_diff = ((c9_peak - iso_peak) / abs(iso_peak)) * 100
        stats_text += f"\nPeak Difference:\n"
        stats_text += f"  Absolute: {c9_peak - iso_peak:.2f} µV\n"
        stats_text += f"  Relative: {pct_diff:.1f}%\n"
        if pct_diff > 0:
            stats_text += f"  {label2} spikes are larger"
        else:
            stats_text += f"  {label1} spikes are larger"

    axes[1, 1].text(0.1, 0.5, stats_text, transform=axes[1, 1].transAxes,
                    fontsize=11, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.suptitle(f'Average Spike Shape Comparison\n{label1} vs {label2}',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    # Save plot
    results_folder = 'figures_and_results/STATISTICAL_COMPARISON'
    plot_file = os.path.join(results_folder, f'average_spike_shape_comparison_{label1}_{label2}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"✓ Average spike shape comparison plot saved to: {plot_file}")
    plt.show()

    return {
        'iso_waveform': iso_avg_waveform,
        'iso_time': iso_time_ms,
        'iso_sem': iso_sem,
        'iso_peak': iso_peak,
        'iso_peak_time': iso_peak_time,
        'iso_width': iso_width,
        'c9_waveform': c9_avg_waveform,
        'c9_time': c9_time_ms,
        'c9_sem': c9_sem,
        'c9_peak': c9_peak,
        'c9_peak_time': c9_peak_time,
        'c9_width': c9_width,
        'peak_difference': c9_peak - iso_peak if not np.isnan(c9_peak) and not np.isnan(iso_peak) else np.nan,
        'peak_percentage_difference': pct_diff if not np.isnan(iso_peak) and not np.isnan(
            c9_peak) and iso_peak != 0 else np.nan
    }

def detect_bursts_from_spike_times(spike_times_ms, max_isi=150, min_isi_around=200, min_spikes_in_burst=3):
    """
    Detect bursts from spike times (in milliseconds)
    This replicates the organoid burst detection algorithm
    """
    if len(spike_times_ms) < min_spikes_in_burst:
        return [], [], []

    spike_times_ms = np.sort(spike_times_ms)

    bursts = []
    burst_start_times = []
    burst_end_times = []

    i = 0
    while i < len(spike_times_ms) - min_spikes_in_burst + 1:
        # Check if we have a burst starting at spike i
        j = i + 1
        while j < len(spike_times_ms) and spike_times_ms[j] - spike_times_ms[j - 1] <= max_isi:
            j += 1

        # Check if we have enough spikes for a burst
        if j - i >= min_spikes_in_burst:
            # Check ISI before and after burst
            is_valid_burst = True

            # Check ISI before burst (if not first spike)
            if i > 0:
                isi_before = spike_times_ms[i] - spike_times_ms[i - 1]
                if isi_before < min_isi_around:
                    is_valid_burst = False

            # Check ISI after burst (if not last spike)
            if j < len(spike_times_ms):
                isi_after = spike_times_ms[j] - spike_times_ms[j - 1]
                if isi_after < min_isi_around:
                    is_valid_burst = False

            if is_valid_burst:
                bursts.append(spike_times_ms[i:j])
                burst_start_times.append(spike_times_ms[i])
                burst_end_times.append(spike_times_ms[j - 1])
                i = j  # Skip to after this burst
            else:
                i += 1
        else:
            i += 1

    return bursts, burst_start_times, burst_end_times


def analyze_bursts_from_spike_times(data_dict, max_isi=150, min_isi_around=200, min_spikes_in_burst=3):
    """
    Analyze bursts from spike times stored in HDF5 data
    """
    # Find all spike time channels
    spike_time_keys = [key for key in data_dict.keys() if 'spike_times_ms' in key]

    if not spike_time_keys:
        print("No spike times found in data")
        return None

    all_burst_rates = []
    all_spikes_per_burst = []
    all_burst_durations = []

    total_channels = len(spike_time_keys)
    channels_with_bursts = 0

    for key in spike_time_keys:
        try:
            spike_times_ms = data_dict[key]

            if len(spike_times_ms) > 0:
                # Detect bursts
                bursts, burst_starts, burst_ends = detect_bursts_from_spike_times(
                    spike_times_ms, max_isi, min_isi_around, min_spikes_in_burst
                )

                if bursts:
                    channels_with_bursts += 1

                    # Calculate burst rate (assumes 5 minutes = 300 seconds)
                    recording_duration_sec = 300  # 5 minutes
                    burst_rate = len(bursts) / recording_duration_sec
                    all_burst_rates.append(burst_rate)

                    # Calculate spikes per burst for this channel
                    for burst in bursts:
                        all_spikes_per_burst.append(len(burst))

                    # Calculate burst durations
                    for start, end in zip(burst_starts, burst_ends):
                        duration = end - start
                        all_burst_durations.append(duration)

        except Exception as e:
            print(f"Error analyzing bursts from {key}: {e}")
            continue

    print(f"Analyzed {channels_with_bursts}/{total_channels} channels with bursts")

    return {
        'burst_rates_organoid': np.array(all_burst_rates),
        'spikes_per_burst_organoid': np.array(all_spikes_per_burst),
        'burst_durations_organoid': np.array(all_burst_durations),
        'channels_with_bursts': channels_with_bursts,
        'total_channels_analyzed': total_channels
    }


def load_h5_data(h5_file):
    """
    Load data from HDF5 file
    """
    data = {}
    with h5py.File(h5_file, 'r') as f:
        # Load all datasets
        def load_datasets(name, obj):
            if isinstance(obj, h5py.Dataset):
                # Convert to numpy array
                try:
                    data[name] = obj[()]
                except:
                    # Try to load as scalar
                    data[name] = obj[()]

        f.visititems(load_datasets)

    # Also check for attributes at root level
    with h5py.File(h5_file, 'r') as f:
        for key in f.attrs:
            data[key] = f.attrs[key]

    return data


def compare_peak_spike_voltage_ttest(iso_file, c9_file, label1='ISO_Glut', label2='C9_Glut'):
    """
    Perform Welch's t-test for peak spike voltage between two conditions
    This is the specific function you need for your 49 vs 51 µV comparison
    """

    print('\n' + '=' * 60)
    print('PEAK SPIKE VOLTAGE T-TEST COMPARISON')
    print('=' * 60)

    # Load data from files
    iso_data = load_h5_data(iso_file)
    c9_data = load_h5_data(c9_file)

    # Extract peak spike voltage data - look in different possible locations
    iso_peak = None
    iso_std = None
    iso_n = None

    c9_peak = None
    c9_std = None
    c9_n = None

    # Look in average_spike_data if available
    if 'average_spike_data' in iso_data:
        if isinstance(iso_data['average_spike_data'], np.ndarray):
            iso_spike_data = iso_data['average_spike_data'].item()
            iso_peak = iso_spike_data.get('peak_mean_spike_voltage', np.nan)
            iso_std = iso_spike_data.get('std_spike_amplitude', np.nan)
            iso_n = iso_spike_data.get('n_spikes_analyzed', 0)

    if 'average_spike_data' in c9_data:
        if isinstance(c9_data['average_spike_data'], np.ndarray):
            c9_spike_data = c9_data['average_spike_data'].item()
            c9_peak = c9_spike_data.get('peak_mean_spike_voltage', np.nan)
            c9_std = c9_spike_data.get('std_spike_amplitude', np.nan)
            c9_n = c9_spike_data.get('n_spikes_analyzed', 0)

    # If not found in average_spike_data, look for summary data
    if iso_peak is None or (isinstance(iso_peak, float) and np.isnan(iso_peak)):
        summary_keys = ['peak_mean_spike_voltage', 'mean_spike_amplitude', 'peak_spike_voltage']
        for key in summary_keys:
            if key in iso_data:
                iso_peak = iso_data[key]
                break

    if c9_peak is None or (isinstance(c9_peak, float) and np.isnan(c9_peak)):
        summary_keys = ['peak_mean_spike_voltage', 'mean_spike_amplitude', 'peak_spike_voltage']
        for key in summary_keys:
            if key in c9_data:
                c9_peak = c9_data[key]
                break

        # If still not found, look for average_spike_data files (correct source)
        if (iso_peak is None or (isinstance(iso_peak, float) and np.isnan(iso_peak))) or \
                (c9_peak is None or (isinstance(c9_peak, float) and np.isnan(c9_peak))):
            print("Looking for average spike data files...")

            iso_dir = os.path.dirname(iso_file)
            c9_dir = os.path.dirname(c9_file)

            iso_spike_file = os.path.join(iso_dir, f'average_spike_data_{label1}.npy')
            c9_spike_file = os.path.join(c9_dir, f'average_spike_data_{label2}.npy')

            if os.path.exists(iso_spike_file):
                iso_spike_data = np.load(iso_spike_file, allow_pickle=True).item()
                iso_peak = iso_spike_data.get('peak_mean_spike_voltage', None)
                iso_std = iso_spike_data.get('std_spike_amplitude', None)
                iso_n = iso_spike_data.get('n_spikes_analyzed', 0)

            if os.path.exists(c9_spike_file):
                c9_spike_data = np.load(c9_spike_file, allow_pickle=True).item()
                c9_peak = c9_spike_data.get('peak_mean_spike_voltage', None)
                c9_std = c9_spike_data.get('std_spike_amplitude', None)
                c9_n = c9_spike_data.get('n_spikes_analyzed', 0)

        # Check if we have all required values
        if (iso_peak is None or (isinstance(iso_peak, float) and np.isnan(iso_peak))) or \
                (c9_peak is None or (isinstance(c9_peak, float) and np.isnan(c9_peak))):
            print("⚠️  Could not extract peak spike voltage from files")
            print(f"  ISO peak: {iso_peak}, C9 peak: {c9_peak}")
            print("  Make sure electrofunction has run and saved average_spike_data files.")
            return None

    print(f"\n{label1}:")
    print(f"  Peak spike voltage: {iso_peak:.2f} µV")
    print(f"  Standard deviation: {iso_std:.2f} µV")
    print(f"  Sample size: n = {iso_n}")

    print(f"\n{label2}:")
    print(f"  Peak spike voltage: {c9_peak:.2f} µV")
    print(f"  Standard deviation: {c9_std:.2f} µV")
    print(f"  Sample size: n = {c9_n}")

    # Calculate standard errors
    se_iso = iso_std / np.sqrt(iso_n)
    se_c9 = c9_std / np.sqrt(c9_n)

    print(f"\nStandard errors:")
    print(f"  {label1}: {se_iso:.4f} µV")
    print(f"  {label2}: {se_c9:.4f} µV")

    # Calculate t-statistic (Welch's t-test for unequal variances)
    t_stat = (iso_peak - c9_peak) / np.sqrt(se_iso ** 2 + se_c9 ** 2)

    # Calculate degrees of freedom (Welch-Satterthwaite equation)
    df_numerator = (se_iso ** 2 + se_c9 ** 2) ** 2
    df_denominator = (se_iso ** 4 / (iso_n - 1)) + (se_c9 ** 4 / (c9_n - 1))
    df = df_numerator / df_denominator

    # Calculate p-value (two-tailed)
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df))

    print(f"\nT-TEST RESULTS (Welch's t-test):")
    print(f"  t({df:.1f}) = {t_stat:.3f}")
    print(f"  p = {p_value:.6f}")

    # Calculate effect size (Cohen's d)
    pooled_std = np.sqrt(((iso_n - 1) * iso_std ** 2 + (c9_n - 1) * c9_std ** 2) / (iso_n + c9_n - 2))
    cohens_d = (iso_peak - c9_peak) / pooled_std

    print(f"  Cohen's d = {cohens_d:.3f}")

    # Calculate mean difference and confidence interval
    mean_diff = iso_peak - c9_peak
    se_diff = np.sqrt(se_iso ** 2 + se_c9 ** 2)
    ci_95 = stats.t.ppf(0.975, df) * se_diff

    print(f"\nEFFECT SIZE AND CONFIDENCE INTERVAL:")
    print(f"  Mean difference ({label1} - {label2}): {mean_diff:.3f} µV")
    print(f"  95% CI: [{mean_diff - ci_95:.3f}, {mean_diff + ci_95:.3f}] µV")
    print(f"  Percentage difference: {abs(mean_diff) / abs(c9_peak) * 100:.1f}%")

    # Interpretation
    alpha = 0.05
    print(f"\nINTERPRETATION (alpha = {alpha}):")

    if p_value < alpha:
        print(f"✅ SIGNIFICANT DIFFERENCE (p < {alpha})")
        if mean_diff > 0:
            print(f"  {label1} spike potentials are SIGNIFICANTLY LARGER than {label2}")
        else:
            print(f"  {label2} spike potentials are SIGNIFICANTLY LARGER than {label1}")
    else:
        print(f"❌ NO SIGNIFICANT DIFFERENCE (p ≥ {alpha})")
        print(f"  The difference of {abs(mean_diff):.2f} µV is not statistically significant")

    # Effect size interpretation
    print(f"\nEFFECT SIZE INTERPRETATION (Cohen's d = {cohens_d:.3f}):")
    if abs(cohens_d) < 0.2:
        print("  Very small effect")
    elif abs(cohens_d) < 0.5:
        print("  Small effect")
    elif abs(cohens_d) < 0.8:
        print("  Medium effect")
    else:
        print("  Large effect")

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Bar plot with error bars
    conditions = [label1, label2]
    means = [iso_peak, c9_peak]
    stds = [iso_std, iso_std]
    ns = [iso_n, c9_n]

    # Calculate standard error for error bars
    ses = [std / np.sqrt(n) for std, n in zip(stds, ns)]

    bars = axes[0].bar(conditions, means, yerr=ses, capsize=10,
                       color=['blue', 'orange'], alpha=0.7)
    axes[0].set_ylabel('Peak Spike Voltage (µV)', fontsize=12)
    axes[0].set_title('Peak Spike Voltage Comparison', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')

    # Add values on top of bars
    for i, (mean, se) in enumerate(zip(means, ses)):
        axes[0].text(i, mean + se + 0.5, f'{mean:.1f} µV',
                     ha='center', va='bottom', fontweight='bold')
        axes[0].text(i, axes[0].get_ylim()[0] - 2, f'n={ns[i]}',
                     ha='center', va='top', fontsize=9)

    # Add significance marker if significant
    if p_value < 0.05:
        y_max = max(means) + max(ses) + 2
        axes[0].plot([0, 0, 1, 1], [y_max - 1, y_max, y_max, y_max - 1],
                     color='black', lw=1.5)

        if p_value < 0.001:
            stars = '***'
        elif p_value < 0.01:
            stars = '**'
        else:
            stars = '*'

        axes[0].text(0.5, y_max + 0.5, stars, ha='center', va='bottom',
                     fontsize=14, fontweight='bold')

    # Plot 2: Text summary
    axes[1].axis('off')

    summary_text = f"T-TEST RESULTS:\n\n"
    summary_text += f"t({df:.1f}) = {t_stat:.3f}\n"
    summary_text += f"p = {p_value:.6f}\n\n"

    if p_value < 0.05:
        summary_text += f"✅ SIGNIFICANT (p < 0.05)\n\n"
    else:
        summary_text += f"❌ NOT significant (p ≥ 0.05)\n\n"

    summary_text += f"Mean difference:\n"
    summary_text += f"{mean_diff:.2f} µV\n"
    summary_text += f"({abs(mean_diff) / abs(c9_peak) * 100:.1f}%)\n\n"

    summary_text += f"Effect size (Cohen's d):\n"
    summary_text += f"{cohens_d:.3f}\n\n"

    summary_text += f"95% Confidence Interval:\n"
    summary_text += f"[{mean_diff - ci_95:.2f}, "
    summary_text += f"{mean_diff + ci_95:.2f}] µV"

    axes[1].text(0.1, 0.5, summary_text, transform=axes[1].transAxes,
                 fontsize=11, verticalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.suptitle(f'Peak Spike Voltage: {label1} vs {label2}',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    # Save plot
    results_folder = 'figures_and_results/STATISTICAL_COMPARISON'
    plot_file = os.path.join(results_folder, f'peak_spike_voltage_ttest_{label1}_{label2}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved to: {plot_file}")
    plt.show()

    # Save results
    results = {
        't_statistic': t_stat,
        'degrees_of_freedom': df,
        'p_value': p_value,
        'significant': p_value < 0.05,
        f'{label1}_mean': iso_peak,
        f'{label1}_std': iso_std,
        f'{label1}_n': iso_n,
        f'{label2}_mean': c9_peak,
        f'{label2}_std': c9_std,
        f'{label2}_n': c9_n,
        'mean_difference': mean_diff,
        'cohens_d': cohens_d,
        'confidence_interval': [mean_diff - ci_95, mean_diff + ci_95]
    }

    return results


def plot_spike_overlay_simple(avg_spike_file_iso, avg_spike_file_c9, label1='Isogenic', label2='C9'):
    """
    Create a simple overlay plot of average spike shapes (like the attached image)
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    print('\n' + '=' * 60)
    print('CREATING SPIKE OVERLAY PLOT')
    print('=' + '=' * 60)

    # Load spike data
    def load_spike_data(file_path):
        if file_path.endswith('.h5') or file_path.endswith('.hdf5'):
            return load_h5_data(file_path)
        elif file_path.endswith('.npz'):
            data = np.load(file_path, allow_pickle=True)
            return {key: data[key] for key in data.files}
        elif file_path.endswith('.pkl'):
            import pickle
            with open(file_path, 'rb') as f:
                return pickle.load(f)
        elif file_path.endswith('.npy'):
            return np.load(file_path, allow_pickle=True).item()
        else:
            print(f"⚠️ Unknown file format: {file_path}")
            return None

    # Load both files
    iso_data = load_spike_data(avg_spike_file_iso)
    c9_data = load_spike_data(avg_spike_file_c9)

    if iso_data is None or c9_data is None:
        print("❌ Failed to load one or both spike data files")
        return None

    # Extract waveforms and time
    def extract_waveform_and_time(data):
        # Try different possible key names
        waveform = data.get('average_spike_waveform')
        if waveform is None:
            waveform = data.get('average_waveform')

        time = data.get('spike_waveform_time')
        if time is None:
            time = data.get('waveform_time')

        # If still no time, create default
        if time is None and waveform is not None:
            time = np.arange(len(waveform))

        return waveform, time

    iso_waveform, iso_time = extract_waveform_and_time(iso_data)
    c9_waveform, c9_time = extract_waveform_and_time(c9_data)

    if iso_waveform is None or c9_waveform is None:
        print("⚠️ Could not find average spike waveforms")
        return None

    # Convert to milliseconds (assuming 20 kHz sampling)
    if iso_time is not None:
        iso_time_ms = iso_time * 1000 / 20000
        # Center around 0
        iso_time_ms = iso_time_ms - iso_time_ms[len(iso_time_ms) // 2]
    else:
        iso_time_ms = np.arange(len(iso_waveform)) * 1000 / 20000
        iso_time_ms = iso_time_ms - iso_time_ms[len(iso_time_ms) // 2]

    if c9_time is not None:
        c9_time_ms = c9_time * 1000 / 20000
        c9_time_ms = c9_time_ms - c9_time_ms[len(c9_time_ms) // 2]
    else:
        c9_time_ms = np.arange(len(c9_waveform)) * 1000 / 20000
        c9_time_ms = c9_time_ms - c9_time_ms[len(c9_time_ms) // 2]

    # Create the simple overlay plot (like the attached image)
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot both waveforms with nice colors
    ax.plot(iso_time_ms, iso_waveform, color='#1f77b4', linewidth=2.5, label=label1)  # Blue
    ax.plot(c9_time_ms, c9_waveform, color='#d62728', linewidth=2.5, label=label2)  # Red

    # Add horizontal line at y=0
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

    # Set labels and title
    ax.set_xlabel('Time (ms)', fontsize=12)
    ax.set_ylabel('Voltage (μV)', fontsize=12)
    ax.set_title('Average Spike Waveforms', fontsize=14, fontweight='bold')

    # Set x-axis limits to match your image (approx -2 to 2 ms)
    ax.set_xlim([-2, 2])

    # Add legend
    ax.legend(fontsize=11, frameon=True, fancybox=True, shadow=True)

    # Add grid for better readability (optional, remove if you want cleaner look like image)
    ax.grid(True, alpha=0.3, linestyle='--')

    # Adjust layout
    plt.tight_layout()

    # Save the plot
    results_folder = 'figures_and_results'
    os.makedirs(results_folder, exist_ok=True)
    plot_file = os.path.join(results_folder, f'spike_overlay_{label1}_{label2}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"✓ Overlay plot saved to: {plot_file}")

    # Display the plot
    plt.show()

    return fig



# plot_spike_overlay_simple('path/to/iso/file', 'path/to/c9/file', 'Isogenic', 'C9')
def load_comparison_data(iso_file, c9_file):
    """
    Load comparison data from saved files - UPDATED VERSION
    """
    print(f"Loading ISO data from: {iso_file}")

    if iso_file.endswith('.h5') or iso_file.endswith('.hdf5'):
        iso_data = load_h5_data(iso_file)
    elif iso_file.endswith('.npy'):
        iso_data = np.load(iso_file, allow_pickle=True).item()
    else:
        raise ValueError(f"Unknown file format: {iso_file}")

    print(f"Loading C9 data from: {c9_file}")
    if c9_file.endswith('.h5') or c9_file.endswith('.hdf5'):
        c9_data = load_h5_data(c9_file)
    elif c9_file.endswith('.npy'):
        c9_data = np.load(c9_file, allow_pickle=True).item()
    else:
        raise ValueError(f"Unknown file format: {c9_file}")

    # Debug: Print what keys are actually in the data
    print(f"ISO data keys (first 20): {list(iso_data.keys())[:20]}")
    print(f"C9 data keys (first 20): {list(c9_data.keys())[:20]}")

    # Count spike time channels
    iso_spike_keys = [k for k in iso_data.keys() if 'spike_times_ms' in k]
    c9_spike_keys = [k for k in c9_data.keys() if 'spike_times_ms' in k]
    print(f"ISO has {len(iso_spike_keys)} spike time channels")
    print(f"C9 has {len(c9_spike_keys)} spike time channels")

    print(f"✓ Loaded {os.path.basename(iso_file)} and {os.path.basename(c9_file)}")
    return iso_data, c9_data


def compare_burst_rates(burst_rates_1, burst_rates_2, label1='ISO_Glut', label2='C9_Glut'):
    """
    Compare burst rates between two conditions - WITH P-VALUES
    """
    # Remove NaNs
    data1 = burst_rates_1.flatten()
    data2 = burst_rates_2.flatten()
    data1 = data1[~np.isnan(data1)]
    data2 = data2[~np.isnan(data2)]

    if len(data1) == 0 or len(data2) == 0:
        print(f"⚠️  Not enough data for {label1} vs {label2}: {len(data1)} vs {len(data2)} samples")
        return None

    # Filter out zeros (channels with no bursts)
    data1 = data1[data1 > 0]
    data2 = data2[data2 > 0]

    if len(data1) == 0 or len(data2) == 0:
        print(f"⚠️  No valid bursts for {label1} vs {label2}")
        return None

    # Welch's t-test (unequal variances)
    t_stat, p_value = stats.ttest_ind(data1, data2, equal_var=False)

    # Calculate means and stds
    mean1, mean2 = np.mean(data1), np.mean(data2)
    std1, std2 = np.std(data1, ddof=1), np.std(data2, ddof=1)
    n1, n2 = len(data1), len(data2)

    # Display results
    print('\n' + '=' * 60)
    print(f'BURST RATE COMPARISON: {label1} vs {label2}')
    print('=' * 60)
    print(f'{label1}: {mean1:.4f} ± {std1:.4f} bursts/sec (n = {n1})')
    print(f'{label2}: {mean2:.4f} ± {std2:.4f} bursts/sec (n = {n2})')
    print(f"Welch's t-test: t = {t_stat:.3f}, p = {p_value:.6f}")

    if p_value < 0.05:
        print('✅ SIGNIFICANT difference (p < 0.05)')
        if mean1 > mean2:
            print(f'  {label1} > {label2}')
        else:
            print(f'  {label2} > {label1}')
    else:
        print('❌ NO significant difference (p ≥ 0.05)')

    # Create plot
    fig, ax = plt.subplots(figsize=(8, 6))

    # Box plot
    positions = [1, 2]
    bp = ax.boxplot([data1, data2], positions=positions,
                    widths=0.6, patch_artist=True)

    # Customize box plot colors
    colors = ['#1f77b4', '#ff7f0e']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    # Add individual data points
    for i, data in enumerate([data1, data2]):
        x = np.random.normal(positions[i], 0.04, size=len(data))
        ax.scatter(x, data, alpha=0.6, color=colors[i], s=30, edgecolor='white', linewidth=0.5)

    # Add significance marker if significant
    if p_value < 0.05:
        y_max = max(np.max(data1), np.max(data2))
        y_pos = y_max * 1.1
        ax.plot([1, 1, 2, 2], [y_pos * 0.95, y_pos, y_pos, y_pos * 0.95], color='black', lw=1.5)

        # Add stars based on p-value
        if p_value < 0.001:
            stars = '***'
        elif p_value < 0.01:
            stars = '**'
        else:
            stars = '*'

        ax.text(1.5, y_pos * 1.02, stars, ha='center', va='bottom', fontsize=14, fontweight='bold')

    ax.set_xticklabels([label1, label2], fontsize=12)
    ax.set_ylabel('Burst Rate (Hz)', fontsize=12)
    ax.set_title(f'Burst Rate Comparison\np = {p_value:.4f}', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Add sample sizes below x-axis
    for i, n in enumerate([n1, n2]):
        ax.text(positions[i], ax.get_ylim()[0] * 1.02, f'n={n}',
                ha='center', va='top', fontsize=10)

    plt.tight_layout()

    # Save plot
    results_folder = 'figures_and_results/STATISTICAL_COMPARISON'
    os.makedirs(results_folder, exist_ok=True)
    plot_file = os.path.join(results_folder, f'burst_rate_comparison_{label1}_{label2}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"✓ Plot saved to: {plot_file}")
    plt.show()

    return {
        't_stat': t_stat,
        'p_value': p_value,
        'mean_1': mean1, 'mean_2': mean2,
        'std_1': std1, 'std_2': std2,
        'n_1': n1, 'n_2': n2,
        'data_1': data1, 'data_2': data2
    }


def compare_spikes_per_burst(spikes_per_burst_1, spikes_per_burst_2,
                             label1='ISO_Glut', label2='C9_Glut'):
    """
    Compare spikes per burst between two conditions
    """
    # Flatten and remove NaNs
    data1 = np.array(spikes_per_burst_1).flatten()
    data2 = np.array(spikes_per_burst_2).flatten()
    data1 = data1[~np.isnan(data1)]
    data2 = data2[~np.isnan(data2)]

    if len(data1) == 0 or len(data2) == 0:
        print(f"⚠️  Not enough data for spikes per burst comparison")
        return None

    # Welch's t-test
    t_stat, p_value_t = stats.ttest_ind(data1, data2, equal_var=False)

    # Mann-Whitney U test
    u_stat, p_value_mw = stats.mannwhitneyu(data1, data2, alternative='two-sided')

    n1, n2 = len(data1), len(data2)
    mean1, mean2 = np.mean(data1), np.mean(data2)
    std1, std2 = np.std(data1, ddof=1), np.std(data2, ddof=1)

    print('\n' + '=' * 60)
    print(f'SPIKES PER BURST COMPARISON: {label1} vs {label2}')
    print('=' * 60)
    print(f'{label1}: {mean1:.2f} ± {std1:.2f} (n = {n1} bursts)')
    print(f'{label2}: {mean2:.2f} ± {std2:.2f} (n = {n2} bursts)')
    print(f"Welch's t-test: t = {t_stat:.3f}, p = {p_value_t:.6f}")
    print(f"Mann-Whitney U: U = {u_stat:.0f}, p = {p_value_mw:.6f}")

    # Create plot
    fig, ax = plt.subplots(figsize=(8, 6))

    # Violin plot
    vp = ax.violinplot([data1, data2], showmeans=True, showmedians=True)

    # Customize violin plot colors
    colors = ['#1f77b4', '#ff7f0e']
    for i, pc in enumerate(vp['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.6)
        pc.set_edgecolor('black')

    # Add individual data points
    for i, data in enumerate([data1, data2]):
        x = np.random.normal(i + 1, 0.04, size=len(data))
        ax.scatter(x, data, alpha=0.5, color=colors[i], s=20)

    ax.set_xticks([1, 2])
    ax.set_xticklabels([label1, label2], fontsize=12)
    ax.set_ylabel('Spikes per Burst', fontsize=12)
    ax.set_title(f'Spikes per Burst Comparison\np = {p_value_t:.4f}', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    results_folder = 'figures_and_results/STATISTICAL_COMPARISON'
    plot_file = os.path.join(results_folder, f'spikes_per_burst_{label1}_{label2}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"✓ Plot saved to: {plot_file}")
    plt.show()

    return {
        't_test': {'t_stat': t_stat, 'p_value': p_value_t},
        'mann_whitney': {'u_stat': u_stat, 'p_value': p_value_mw},
        'mean_1': mean1, 'mean_2': mean2,
        'std_1': std1, 'std_2': std2,
        'n_1': n1, 'n_2': n2
    }


def compare_burst_durations(durations_1, durations_2,
                            label1='ISO_Glut', label2='C9_Glut'):
    """
    Compare burst durations between two conditions
    """
    # Flatten and remove NaNs
    data1 = np.array(durations_1).flatten()
    data2 = np.array(durations_2).flatten()
    data1 = data1[~np.isnan(data1)]
    data2 = data2[~np.isnan(data2)]

    if len(data1) == 0 or len(data2) == 0:
        print(f"⚠️  Not enough data for burst duration comparison")
        return None

    # Welch's t-test
    t_stat, p_value_t = stats.ttest_ind(data1, data2, equal_var=False)

    # Mann-Whitney U test
    u_stat, p_value_mw = stats.mannwhitneyu(data1, data2, alternative='two-sided')

    n1, n2 = len(data1), len(data2)
    mean1, mean2 = np.mean(data1), np.mean(data2)
    std1, std2 = np.std(data1, ddof=1), np.std(data2, ddof=1)

    print('\n' + '=' * 60)
    print(f'BURST DURATION COMPARISON: {label1} vs {label2}')
    print('=' * 60)
    print(f'{label1}: {mean1:.1f} ± {std1:.1f} ms (n = {n1} bursts)')
    print(f'{label2}: {mean2:.1f} ± {std2:.1f} ms (n = {n2} bursts)')
    print(f"Welch's t-test: t = {t_stat:.3f}, p = {p_value_t:.6f}")
    print(f"Mann-Whitney U: U = {u_stat:.0f}, p = {p_value_mw:.6f}")

    # Create plot
    fig, ax = plt.subplots(figsize=(8, 6))

    # Swarm plot style
    positions = [1, 2]
    for i, data in enumerate([data1, data2]):
        color = '#1f77b4' if i == 0 else '#ff7f0e'
        # Add jitter for x positions
        x = np.random.normal(positions[i], 0.05, size=len(data))
        ax.scatter(x, data, alpha=0.6, color=color, s=40, edgecolor='white', linewidth=0.5)

        # Add mean line
        ax.hlines(mean1 if i == 0 else mean2,
                  positions[i] - 0.3, positions[i] + 0.3,
                  color='black', linewidth=2, alpha=0.8)

    ax.set_xticks(positions)
    ax.set_xticklabels([label1, label2], fontsize=12)
    ax.set_ylabel('Burst Duration (ms)', fontsize=12)
    ax.set_title(f'Burst Duration Comparison\np = {p_value_t:.4f}', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save plot
    results_folder = 'figures_and_results/STATISTICAL_COMPARISON'
    plot_file = os.path.join(results_folder, f'burst_duration_{label1}_{label2}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"✓ Plot saved to: {plot_file}")
    plt.show()

    return {
        't_test': {'t_stat': t_stat, 'p_value': p_value_t},
        'mann_whitney': {'u_stat': u_stat, 'p_value': p_value_mw},
        'mean_1': mean1, 'mean_2': mean2,
        'std_1': std1, 'std_2': std2,
        'n_1': n1, 'n_2': n2
    }


def compare_isi_distributions_enhanced(isi_stats_1, isi_stats_2, label1='ISO_Glut', label2='C9_Glut'):
    """
    Compare enhanced ISI distributions between two conditions
    """
    print('\n' + '=' * 60)
    print(f'ENHANCED ISI DISTRIBUTION COMPARISON: {label1} vs {label2}')
    print('=' * 60)

    # Extract ISI arrays
    if 'isi_array' in isi_stats_1 and 'isi_array' in isi_stats_2:
        isi_data1 = isi_stats_1['isi_array']
        isi_data2 = isi_stats_2['isi_array']
    else:
        print("⚠️  ISI arrays not found in statistics data")
        return None

    # Filter reasonable range (1-2000 ms)
    isi_data1 = isi_data1[(isi_data1 >= 1) & (isi_data1 <= 2000)]
    isi_data2 = isi_data2[(isi_data2 >= 1) & (isi_data2 <= 2000)]

    if len(isi_data1) == 0 or len(isi_data2) == 0:
        print(f"⚠️  Not enough ISI data for comparison")
        return None

    # Calculate all statistics
    stats_comparison = {}

    # Means comparison
    mean1, mean2 = np.mean(isi_data1), np.mean(isi_data2)
    t_mean, p_mean = stats.ttest_ind(isi_data1, isi_data2, equal_var=False)

    # Medians comparison (Mann-Whitney)
    median1, median2 = np.median(isi_data1), np.median(isi_data2)
    u_median, p_median = stats.mannwhitneyu(isi_data1, isi_data2, alternative='two-sided')

    # Coefficient of Variation comparison
    cv1 = np.std(isi_data1) / mean1 if mean1 > 0 else np.nan
    cv2 = np.std(isi_data2) / mean2 if mean2 > 0 else np.nan

    # CV2 (local variability) comparison
    cv2_values1 = 2 * np.abs(np.diff(isi_data1)) / (isi_data1[:-1] + isi_data1[1:])
    cv2_values2 = 2 * np.abs(np.diff(isi_data2)) / (isi_data2[:-1] + isi_data2[1:])
    cv2_mean1, cv2_mean2 = np.mean(cv2_values1), np.mean(cv2_values2)
    t_cv2, p_cv2 = stats.ttest_ind(cv2_values1, cv2_values2, equal_var=False)

    # Distribution comparison (Kolmogorov-Smirnov)
    ks_stat, ks_p = stats.ks_2samp(isi_data1, isi_data2)

    # Burst fraction comparison
    burst_threshold = 150  # ms
    burst_frac1 = np.sum(isi_data1 < burst_threshold) / len(isi_data1)
    burst_frac2 = np.sum(isi_data2 < burst_threshold) / len(isi_data2)

    # Print results
    print(f"\n{label1} ISI Statistics:")
    print(f"  Mean: {mean1:.1f} ms, Median: {median1:.1f} ms")
    print(f"  CV: {cv1:.3f}, CV2: {cv2_mean1:.3f}")
    print(f"  Burst fraction (<{burst_threshold}ms): {burst_frac1:.3f}")
    print(f"  n = {len(isi_data1)} ISIs")

    print(f"\n{label2} ISI Statistics:")
    print(f"  Mean: {mean2:.1f} ms, Median: {median2:.1f} ms")
    print(f"  CV: {cv2:.3f}, CV2: {cv2_mean2:.3f}")
    print(f"  Burst fraction (<{burst_threshold}ms): {burst_frac2:.3f}")
    print(f"  n = {len(isi_data2)} ISIs")

    print(f"\nStatistical Comparisons:")
    print(f"  Means (Welch's t-test): t = {t_mean:.3f}, p = {p_mean:.6f}")
    print(f"  Medians (Mann-Whitney U): U = {u_median:.0f}, p = {p_median:.6f}")
    print(f"  CV2 (local variability): t = {t_cv2:.3f}, p = {p_cv2:.6f}")
    print(f"  Distributions (Kolmogorov-Smirnov): D = {ks_stat:.4f}, p = {ks_p:.6f}")

    # Create comprehensive plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. ISI histograms
    bins = np.logspace(np.log10(1), np.log10(2000), 50)
    axes[0, 0].hist(isi_data1, bins=bins, alpha=0.6, color='blue', density=True, label=label1)
    axes[0, 0].hist(isi_data2, bins=bins, alpha=0.6, color='orange', density=True, label=label2)
    axes[0, 0].set_xscale('log')
    axes[0, 0].set_xlabel('ISI (ms, log scale)')
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].set_title('ISI Distribution Histogram')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Cumulative distributions
    sorted1 = np.sort(isi_data1)
    sorted2 = np.sort(isi_data2)
    cum1 = np.arange(1, len(sorted1) + 1) / len(sorted1)
    cum2 = np.arange(1, len(sorted2) + 1) / len(sorted2)

    axes[0, 1].plot(sorted1, cum1, 'b-', linewidth=2, label=label1)
    axes[0, 1].plot(sorted2, cum2, 'r-', linewidth=2, label=label2)
    axes[0, 1].set_xscale('log')
    axes[0, 1].set_xlabel('ISI (ms, log scale)')
    axes[0, 1].set_ylabel('Cumulative Probability')
    axes[0, 1].set_title('Cumulative Distribution Functions')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Burst fraction comparison
    thresholds = np.arange(10, 300, 10)
    frac1 = [np.sum(isi_data1 < t) / len(isi_data1) for t in thresholds]
    frac2 = [np.sum(isi_data2 < t) / len(isi_data2) for t in thresholds]

    axes[0, 2].plot(thresholds, frac1, 'b-', linewidth=2, label=label1)
    axes[0, 2].plot(thresholds, frac2, 'r-', linewidth=2, label=label2)
    axes[0, 2].axvline(x=burst_threshold, color='gray', linestyle='--', alpha=0.5,
                       label=f'{burst_threshold} ms threshold')
    axes[0, 2].set_xlabel('ISI Threshold (ms)')
    axes[0, 2].set_ylabel('Fraction of ISIs')
    axes[0, 2].set_title('Fraction of ISIs Below Threshold')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # 4. CV2 scatter plot
    if len(isi_data1) > 1000 and len(isi_data2) > 1000:
        sample_idx1 = np.random.choice(len(isi_data1) - 1, 500, replace=False)
        sample_idx2 = np.random.choice(len(isi_data2) - 1, 500, replace=False)

        isi_n1 = isi_data1[sample_idx1]
        isi_n1_plus = isi_data1[sample_idx1 + 1]
        cv2_vals1 = 2 * np.abs(isi_n1_plus - isi_n1) / (isi_n1 + isi_n1_plus)

        isi_n2 = isi_data2[sample_idx2]
        isi_n2_plus = isi_data2[sample_idx2 + 1]
        cv2_vals2 = 2 * np.abs(isi_n2_plus - isi_n2) / (isi_n2 + isi_n2_plus)

        axes[1, 0].scatter(isi_n1, cv2_vals1, alpha=0.5, s=10, color='blue', label= label1)
        axes[1, 0].scatter(isi_n2, cv2_vals2, alpha=0.5, s=10, color='orange', label=label2)
        axes[1, 0].axhline(y=1, color='gray', linestyle='--', alpha=0.5, label='CV2 = 1')
        axes[1, 0].set_xlabel('ISI_n (ms)')
        axes[1, 0].set_ylabel('CV2')
        axes[1, 0].set_title('Local ISI Variability (CV2)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_xlim([0, 1000])

    # 5. Box plot comparison of key metrics
    metrics_data = [
        [mean1, mean2],
        [median1, median2]
    ]

    metric_labels = ['Isogenic', 'C9']
    x_positions = np.arange(len(metric_labels))
    width = 0.35

    for i, (data1, data2) in enumerate(zip(metrics_data[0], metrics_data[1])):
        axes[1, 1].bar(x_positions[i] - width / 2, data1, width, color='blue', alpha=0.7)
        axes[1, 1].bar(x_positions[i] + width / 2, data2, width, color='orange', alpha=0.7)

    axes[1, 1].set_xticks(x_positions)
    axes[1, 1].set_xticklabels(metric_labels, rotation=45)
    axes[1, 1].set_ylabel('Value')
    axes[1, 1].set_title('Key Metric Comparison')
    axes[1, 1].legend(['Mean', 'Median'])
    axes[1, 1].grid(True, alpha=0.3)

    # 6. Significance summary
    axes[1, 2].axis('off')
    sig_text = f"Statistical Summary:\n\n"
    sig_text += f"Mean ISI:\n  t = {t_mean:.3f}, p = {p_mean:.4f}\n"
    sig_text += f"  {'SIGNIFICANT' if p_mean < 0.05 else 'Not significant'}\n\n"
    sig_text += f"Median ISI:\n  U = {u_median:.0f}, p = {p_median:.4f}\n"
    sig_text += f"  {'SIGNIFICANT' if p_median < 0.05 else 'Not significant'}\n\n"
    sig_text += f"ISI Distribution:\n  D = {ks_stat:.4f}, p = {ks_p:.4f}\n"
    sig_text += f"  {'SIGNIFICANT' if ks_p < 0.05 else 'Not significant'}\n\n"
    sig_text += f"Burst Fraction Difference:\n  {abs(burst_frac1 - burst_frac2):.3f}"

    axes[1, 2].text(0.1, 0.5, sig_text, transform=axes[1, 2].transAxes,
                    fontsize=10, verticalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.suptitle(f'Enhanced ISI Distribution Comparison\n{label1} vs {label2}',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    # Save plot
    results_folder = 'figures_and_results/STATISTICAL_COMPARISON'
    plot_file = os.path.join(results_folder, f'enhanced_isi_comparison_{label1}_{label2}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Enhanced ISI comparison plot saved to: {plot_file}")
    plt.show()

    # Return comparison results
    return {
        'mean_comparison': {'stat': t_mean, 'p_value': p_mean, 'mean_1': mean1, 'mean_2': mean2},
        'median_comparison': {'stat': u_median, 'p_value': p_median, 'median_1': median1, 'median_2': median2},
        'cv_comparison': {'cv_1': cv1, 'cv_2': cv2},
        'cv2_comparison': {'stat': t_cv2, 'p_value': p_cv2, 'cv2_1': cv2_mean1, 'cv2_2': cv2_mean2},
        'distribution_comparison': {'stat': ks_stat, 'p_value': ks_p},
        'burst_fraction': {'frac_1': burst_frac1, 'frac_2': burst_frac2, 'difference': abs(burst_frac1 - burst_frac2)},
        'sample_sizes': {'n_1': len(isi_data1), 'n_2': len(isi_data2)}
    }


def compare_peak_spike_voltages(spike_data_1, spike_data_2, label1='ISO_Glut', label2='C9_Glut'):
    """
    Compare peak spike voltages between two conditions
    """
    print('\n' + '=' * 60)
    print(f'PEAK SPIKE VOLTAGE COMPARISON: {label1} vs {label2}')
    print('=' * 60)

    # Extract peak voltages
    peak1 = spike_data_1.get('peak_mean_spike_voltage', np.nan)
    peak2 = spike_data_2.get('peak_mean_spike_voltage', np.nan)

    # Extract amplitude distributions if available
    amp_mean1 = spike_data_1.get('mean_spike_amplitude', np.nan)
    amp_mean2 = spike_data_2.get('mean_spike_amplitude', np.nan)
    amp_std1 = spike_data_1.get('std_spike_amplitude', np.nan)
    amp_std2 = spike_data_2.get('std_spike_amplitude', np.nan)

    n_spikes1 = spike_data_1.get('n_spikes_analyzed', 0)
    n_spikes2 = spike_data_2.get('n_spikes_analyzed', 0)

    if np.isnan(peak1) or np.isnan(peak2):
        print("⚠️  Peak spike voltage data not available")
        return None

    print(f"{label1}:")
    print(f"  Peak mean spike voltage: {peak1:.2f} µV")
    print(f"  Mean spike amplitude: {amp_mean1:.2f} ± {amp_std1:.2f} µV")
    print(f"  Spikes analyzed: {n_spikes1}")

    print(f"\n{label2}:")
    print(f"  Peak mean spike voltage: {peak2:.2f} µV")
    print(f"  Mean spike amplitude: {amp_mean2:.2f} ± {amp_std2:.2f} µV")
    print(f"  Spikes analyzed: {n_spikes2}")

    # Calculate percentage difference
    pct_diff = abs((peak1 - peak2) / ((peak1 + peak2) / 2)) * 100
    print(f"\nPercentage difference: {pct_diff:.1f}%")

    # Create comparison plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. Peak voltage bar plot
    axes[0].bar([0, 1], [peak1, peak2], color=['blue', 'orange'], alpha=0.7)
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels([label1, label2])
    axes[0].set_ylabel('Peak Mean Spike Voltage (µV)')
    axes[0].set_title('Peak Mean Spike Voltage Comparison')
    axes[0].grid(True, alpha=0.3)

    # Add values on top of bars
    for i, val in enumerate([peak1, peak2]):
        axes[0].text(i, val, f'{val:.2f}', ha='center', va='bottom', fontweight='bold')

    # 2. Amplitude comparison
    if not np.isnan(amp_mean1) and not np.isnan(amp_mean2):
        axes[1].bar([0, 1], [amp_mean1, amp_mean2],
                    yerr=[amp_std1, amp_std2],
                    capsize=10, color=['blue', 'orange'], alpha=0.7)
        axes[1].set_xticks([0, 1])
        axes[1].set_xticklabels([label1, label2])
        axes[1].set_ylabel('Mean Spike Amplitude (µV)')
        axes[1].set_title('Spike Amplitude Comparison (±SD)')
        axes[1].grid(True, alpha=0.3)

    # 3. Sample sizes
    axes[2].bar([0, 1], [n_spikes1, n_spikes2], color=['blue', 'orange'], alpha=0.7)
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels([label1, label2])
    axes[2].set_ylabel('Number of Spikes Analyzed')
    axes[2].set_title('Sample Size Comparison')
    axes[2].grid(True, alpha=0.3)

    # Add values on top of bars
    for i, val in enumerate([n_spikes1, n_spikes2]):
        axes[2].text(i, val, f'{val:,}', ha='center', va='bottom', fontweight='bold')

    plt.suptitle(f'Spike Voltage Characteristics Comparison\n{label1} vs {label2}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    # Save plot
    results_folder = 'figures_and_results/STATISTICAL_COMPARISON'
    plot_file = os.path.join(results_folder, f'peak_spike_voltage_comparison_{label1}_{label2}.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Peak spike voltage comparison plot saved to: {plot_file}")
    plt.show()

    return {
        'peak_voltages': {'peak_1': peak1, 'peak_2': peak2, 'pct_difference': pct_diff},
        'amplitudes': {'mean_1': amp_mean1, 'mean_2': amp_mean2,
                       'std_1': amp_std1, 'std_2': amp_std2},
        'sample_sizes': {'n_1': n_spikes1, 'n_2': n_spikes2}
    }


# Add these functions to your electro_stats.py file

def create_enhanced_isi_stats(condition_folder, condition_label):
    """
    Create enhanced ISI statistics file by extracting data from HDF5 file
    """
    print(f"\nCreating enhanced ISI statistics for {condition_label}...")

    # Paths
    h5_file = os.path.join(condition_folder, f'{condition_label}_full_results.h5')
    output_file = os.path.join(condition_folder, f'enhanced_isi_stats_{condition_label}.npy')

    if not os.path.exists(h5_file):
        print(f"❌ HDF5 file not found: {h5_file}")
        return None

    try:
        with h5py.File(h5_file, 'r') as f:
            # Try to find ISI data in different possible locations
            isi_data = None

            # Option 1: Check isi_analysis group
            if 'isi_analysis' in f:
                isi_group = f['isi_analysis']
                if 'isi_ms' in isi_group:
                    isi_data = isi_group['isi_ms'][()]
                    print(f"  Found {len(isi_data)} ISI values in 'isi_ms'")
                elif 'isi_values' in isi_group:
                    isi_data = isi_group['isi_values'][()]
                    print(f"  Found {len(isi_data)} ISI values in 'isi_values'")

            # Option 2: Check root level
            if isi_data is None and 'isi_values' in f:
                isi_data = f['isi_values'][()]
                print(f"  Found {len(isi_data)} ISI values in root 'isi_values'")

            # Option 3: Check for all_ISIs_ms_clean
            if isi_data is None and 'all_ISIs_ms_clean' in f:
                isi_data = f['all_ISIs_ms_clean'][()]
                print(f"  Found {len(isi_data)} ISI values in 'all_ISIs_ms_clean'")

            # Option 4: Check spike_analysis for spike times to calculate ISIs
            if isi_data is None and 'spike_analysis' in f:
                print("  Calculating ISIs from spike times...")
                all_spike_times = []
                spike_group = f['spike_analysis']

                for key in spike_group.keys():
                    if 'spike_times_ms' in key:
                        spike_times = spike_group[key][()]
                        if len(spike_times) > 1:
                            # Sort spike times
                            spike_times = np.sort(spike_times)
                            # Calculate ISIs
                            channel_is_is = np.diff(spike_times)
                            all_spike_times.extend(channel_is_is)

                if len(all_spike_times) > 0:
                    isi_data = np.array(all_spike_times)
                    print(f"  Calculated {len(isi_data)} ISIs from spike times")

            if isi_data is None or len(isi_data) == 0:
                print(f"❌ No ISI data found for {condition_label}")
                return None

            # Filter reasonable range (1-2000 ms)
            isi_data = isi_data[(isi_data >= 1) & (isi_data <= 2000)]

            if len(isi_data) == 0:
                print(f"❌ No valid ISI data after filtering for {condition_label}")
                return None

            print(f"  Using {len(isi_data)} ISI values (1-2000 ms)")

            # Calculate enhanced statistics
            enhanced_stats = {
                'isi_array': isi_data,
                'mean': float(np.mean(isi_data)),
                'median': float(np.median(isi_data)),
                'std': float(np.std(isi_data)),
                'cv': float(np.std(isi_data) / np.mean(isi_data)) if np.mean(isi_data) > 0 else 0.0,
                'n_values': len(isi_data)
            }

            # Calculate CV2 (local variability) if we have enough data
            if len(isi_data) > 1:
                cv2_values = 2 * np.abs(np.diff(isi_data)) / (isi_data[:-1] + isi_data[1:])
                enhanced_stats['cv2_mean'] = float(np.mean(cv2_values))
                enhanced_stats['cv2_std'] = float(np.std(cv2_values))

            # Calculate burst fractions at different thresholds
            thresholds = [50, 100, 150, 200]
            for thresh in thresholds:
                key = f'fraction_below_{thresh}ms'
                enhanced_stats[key] = float(np.sum(isi_data < thresh) / len(isi_data))

            # Percentiles
            percentiles = [5, 25, 50, 75, 95]
            perc_values = np.percentile(isi_data, percentiles)
            for p, v in zip(percentiles, perc_values):
                enhanced_stats[f'percentile_{p}'] = float(v)

            # Mode estimation
            hist, bin_edges = np.histogram(isi_data, bins=100)
            mode_idx = np.argmax(hist)
            enhanced_stats['mode'] = float((bin_edges[mode_idx] + bin_edges[mode_idx + 1]) / 2)

            # Save the enhanced statistics
            np.save(output_file, enhanced_stats, allow_pickle=True)
            print(f"✓ Enhanced ISI statistics saved to: {output_file}")
            print(f"  Mean: {enhanced_stats['mean']:.1f} ms, Median: {enhanced_stats['median']:.1f} ms")
            print(f"  n = {enhanced_stats['n_values']:,} ISIs")

            return enhanced_stats

    except Exception as e:
        print(f"❌ Error creating enhanced ISI statistics: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_fixed_enhanced_isi_comparison(iso_folder, c9_folder, comparison_folder):
    """
    Run enhanced ISI comparison with fixed data extraction
    """
    print("\n" + "=" * 60)
    print("RUNNING FIXED ENHANCED ISI COMPARISON")
    print("=" * 60)

    # Create enhanced ISI statistics if they don't exist
    iso_enhanced = create_enhanced_isi_stats(iso_folder, 'ISO_Glut')
    c9_enhanced = create_enhanced_isi_stats(c9_folder, 'C9_Glut')

    if iso_enhanced is None or c9_enhanced is None:
        print("❌ Could not create enhanced ISI statistics")
        return None

    try:
        # Check if compare_isi_distributions_enhanced exists
        if not hasattr(__import__(__name__), 'compare_isi_distributions_enhanced'):
            print("❌ compare_isi_distributions_enhanced not found")
            return run_simple_isi_comparison(iso_enhanced, c9_enhanced, comparison_folder)

        print(f"\nComparing ISI distributions:")
        print(f"  ISO: {iso_enhanced['n_values']:,} ISIs, mean = {iso_enhanced['mean']:.1f} ms")
        print(f"  C9:  {c9_enhanced['n_values']:,} ISIs, mean = {c9_enhanced['mean']:.1f} ms")

        # Run the enhanced comparison
        isi_results = compare_isi_distributions_enhanced(
            isi_stats_1=iso_enhanced,
            isi_stats_2=c9_enhanced,
            label1='ISO_Glut',
            label2='C9_Glut'
        )

        if isi_results:
            # Save results
            results_file = os.path.join(comparison_folder, 'enhanced_isi_comparison_results.pkl')
            with open(results_file, 'wb') as f:
                pickle.dump(isi_results, f)
            print(f"✓ Enhanced ISI comparison results saved to: {results_file}")

            return isi_results
        else:
            print("❌ Enhanced ISI comparison returned no results")
            return run_simple_isi_comparison(iso_enhanced, c9_enhanced, comparison_folder)

    except Exception as e:
        print(f"❌ Error in enhanced ISI comparison: {e}")
        import traceback
        traceback.print_exc()
        return run_simple_isi_comparison(iso_enhanced, c9_enhanced, comparison_folder)


def run_simple_isi_comparison(iso_stats, c9_stats, comparison_folder):
    """
    Simple ISI comparison as fallback
    """
    print("\nRunning simple ISI comparison as fallback...")

    iso_isi = iso_stats.get('isi_array', np.array([]))
    c9_isi = c9_stats.get('isi_array', np.array([]))

    if len(iso_isi) == 0 or len(c9_isi) == 0:
        print("❌ No ISI data available for comparison")
        return None

    # Basic statistics
    results = {
        'iso_stats': {
            'mean': float(np.mean(iso_isi)),
            'median': float(np.median(iso_isi)),
            'std': float(np.std(iso_isi)),
            'n': len(iso_isi)
        },
        'c9_stats': {
            'mean': float(np.mean(c9_isi)),
            'median': float(np.median(c9_isi)),
            'std': float(np.std(c9_isi)),
            'n': len(c9_isi)
        },
        'comparison': {
            'mean_diff': float(np.mean(iso_isi) - np.mean(c9_isi)),
            'median_diff': float(np.median(iso_isi) - np.median(c9_isi))
        }
    }

    # Statistical tests
    if len(iso_isi) > 1 and len(c9_isi) > 1:
        # Welch's t-test
        t_stat, p_value = stats.ttest_ind(iso_isi, c9_isi, equal_var=False)
        results['comparison']['t_test'] = {
            't_stat': float(t_stat),
            'p_value': float(p_value)
        }

        # Mann-Whitney U test
        u_stat, p_mw = stats.mannwhitneyu(iso_isi, c9_isi, alternative='two-sided')
        results['comparison']['mann_whitney'] = {
            'u_stat': float(u_stat),
            'p_value': float(p_mw)
        }

        # KS test
        ks_stat, ks_p = stats.ks_2samp(iso_isi, c9_isi)
        results['comparison']['ks_test'] = {
            'd_stat': float(ks_stat),
            'p_value': float(ks_p)
        }

    # Save results
    results_file = os.path.join(comparison_folder, 'simple_isi_comparison_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)

    print(f"✓ Simple ISI comparison saved to: {results_file}")
    print(f"  ISO: mean = {results['iso_stats']['mean']:.1f} ms, n = {results['iso_stats']['n']:,}")
    print(f"  C9:  mean = {results['c9_stats']['mean']:.1f} ms, n = {results['c9_stats']['n']:,}")

    if 't_test' in results['comparison']:
        print(f"  Welch's t-test: p = {results['comparison']['t_test']['p_value']:.6f}")

    return results


def create_fixed_summary_table(all_results, results_folder):
    """
    Create a summary table with fixed error handling
    """
    print('\n' + '=' * 60)
    print('FIXED STATISTICAL SUMMARY TABLE')
    print('=' * 60)

    summary_lines = []
    summary_lines.append("=" * 100)
    summary_lines.append("STATISTICAL COMPARISON SUMMARY: ISO_Glut vs C9_Glut")
    summary_lines.append("=" * 100)
    summary_lines.append("")

    # Helper function to safely get values
    def safe_get(dict_obj, keys, default="N/A"):
        """Safely get nested dictionary values"""
        current = dict_obj
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        return current

    # 1. Burst rates
    if 'burst_rates' in all_results and all_results['burst_rates'] is not None:
        br = all_results['burst_rates']
        summary_lines.append("BURST RATES (Standard Parameters):")
        summary_lines.append(
            f"  ISO_Glut: {safe_get(br, ['mean_1'], 0):.4f} ± {safe_get(br, ['std_1'], 0):.4f} (n={safe_get(br, ['n_1'], 0)})")
        summary_lines.append(
            f"  C9_Glut:  {safe_get(br, ['mean_2'], 0):.4f} ± {safe_get(br, ['std_2'], 0):.4f} (n={safe_get(br, ['n_2'], 0)})")
        summary_lines.append(
            f"  Welch's t-test: t = {safe_get(br, ['t_stat'], 0):.3f}, p = {safe_get(br, ['p_value'], 1):.6f}")
        p_val = safe_get(br, ['p_value'], 1)
        if isinstance(p_val, (int, float)) and p_val < 0.05:
            summary_lines.append(f"  → SIGNIFICANT (p < 0.05)")
        else:
            summary_lines.append(f"  → NOT significant (p ≥ 0.05)")
        summary_lines.append("")

    # 2. Enhanced ISI distributions - FIXED with safe access
    if 'enhanced_isi_distributions' in all_results and all_results['enhanced_isi_distributions'] is not None:
        isi = all_results['enhanced_isi_distributions']
        summary_lines.append("ENHANCED ISI DISTRIBUTIONS:")

        # Safely get mean comparison
        mean_comp = safe_get(isi, ['mean_comparison'], {})
        if mean_comp != "N/A":
            summary_lines.append(
                f"  Mean ISI - ISO: {safe_get(mean_comp, ['mean_1'], 0):.1f} ms, C9: {safe_get(mean_comp, ['mean_2'], 0):.1f} ms")
            summary_lines.append(f"  Mean ISI comparison: p = {safe_get(mean_comp, ['p_value'], 1):.6f}")

        # Safely get median comparison
        median_comp = safe_get(isi, ['median_comparison'], {})
        if median_comp != "N/A":
            summary_lines.append(f"  Median ISI comparison: p = {safe_get(median_comp, ['p_value'], 1):.6f}")

        # Safely get distribution comparison
        dist_comp = safe_get(isi, ['distribution_comparison'], {})
        if dist_comp != "N/A":
            summary_lines.append(f"  Distribution comparison (KS test): p = {safe_get(dist_comp, ['p_value'], 1):.6f}")

        # Safely get burst fraction
        burst_frac = safe_get(isi, ['burst_fraction'], {})
        if burst_frac != "N/A":
            summary_lines.append(
                f"  Burst fraction (<150ms) - ISO: {safe_get(burst_frac, ['frac_1'], 0):.3f}, C9: {safe_get(burst_frac, ['frac_2'], 0):.3f}")

        # Check significance
        if mean_comp != "N/A" and isinstance(safe_get(mean_comp, ['p_value'], 1), (int, float)):
            if safe_get(mean_comp, ['p_value'], 1) < 0.05:
                summary_lines.append(f"  → SIGNIFICANT difference in mean ISI (p < 0.05)")

        if dist_comp != "N/A" and isinstance(safe_get(dist_comp, ['p_value'], 1), (int, float)):
            if safe_get(dist_comp, ['p_value'], 1) < 0.05:
                summary_lines.append(f"  → SIGNIFICANT difference in ISI distributions (p < 0.05)")

        summary_lines.append("")

    # 3. Spike voltage comparison (if available)
    if 'peak_spike_voltage' in all_results and all_results['peak_spike_voltage'] is not None:
        psv = all_results['peak_spike_voltage']
        summary_lines.append("PEAK SPIKE VOLTAGE:")
        summary_lines.append(
            f"  ISO: {safe_get(psv, ['ISO_Glut_mean'], 0):.2f} ± {safe_get(psv, ['ISO_Glut_std'], 0):.2f} µV (n={safe_get(psv, ['ISO_Glut_n'], 0)})")
        summary_lines.append(
            f"  C9:  {safe_get(psv, ['C9_Glut_mean'], 0):.2f} ± {safe_get(psv, ['C9_Glut_std'], 0):.2f} µV (n={safe_get(psv, ['C9_Glut_n'], 0)})")
        summary_lines.append(
            f"  Welch's t-test: t({safe_get(psv, ['degrees_of_freedom'], 0):.1f}) = {safe_get(psv, ['t_statistic'], 0):.3f}, p = {safe_get(psv, ['p_value'], 1):.6f}")

        if safe_get(psv, ['significant'], False):
            summary_lines.append(f"  → SIGNIFICANT (p < 0.05)")
            summary_lines.append(f"  Mean difference: {safe_get(psv, ['mean_difference'], 0):.2f} µV")
            summary_lines.append(f"  Effect size (Cohen's d): {safe_get(psv, ['cohens_d'], 0):.3f}")
        else:
            summary_lines.append(f"  → NOT significant (p ≥ 0.05)")
        summary_lines.append("")

    # 4. Spikes per burst
    if 'spikes_per_burst' in all_results and all_results['spikes_per_burst'] is not None:
        spb = all_results['spikes_per_burst']
        summary_lines.append("SPIKES PER BURST:")
        summary_lines.append(
            f"  ISO_Glut: {safe_get(spb, ['mean_1'], 0):.2f} ± {safe_get(spb, ['std_1'], 0):.2f} (n={safe_get(spb, ['n_1'], 0)})")
        summary_lines.append(
            f"  C9_Glut:  {safe_get(spb, ['mean_2'], 0):.2f} ± {safe_get(spb, ['std_2'], 0):.2f} (n={safe_get(spb, ['n_2'], 0)})")

        t_test = safe_get(spb, ['t_test'], {})
        if t_test != "N/A":
            summary_lines.append(f"  Welch's t-test: p = {safe_get(t_test, ['p_value'], 1):.6f}")

        mw_test = safe_get(spb, ['mann_whitney'], {})
        if mw_test != "N/A":
            summary_lines.append(f"  Mann-Whitney U: p = {safe_get(mw_test, ['p_value'], 1):.6f}")

        summary_lines.append("")

    # 5. Burst durations
    if 'burst_durations' in all_results and all_results['burst_durations'] is not None:
        bd = all_results['burst_durations']
        summary_lines.append("BURST DURATIONS (ms):")
        summary_lines.append(
            f"  ISO_Glut: {safe_get(bd, ['mean_1'], 0):.1f} ± {safe_get(bd, ['std_1'], 0):.1f} (n={safe_get(bd, ['n_1'], 0)})")
        summary_lines.append(
            f"  C9_Glut:  {safe_get(bd, ['mean_2'], 0):.1f} ± {safe_get(bd, ['std_2'], 0):.1f} (n={safe_get(bd, ['n_2'], 0)})")

        t_test = safe_get(bd, ['t_test'], {})
        if t_test != "N/A":
            summary_lines.append(f"  Welch's t-test: p = {safe_get(t_test, ['p_value'], 1):.6f}")

        mw_test = safe_get(bd, ['mann_whitney'], {})
        if mw_test != "N/A":
            summary_lines.append(f"  Mann-Whitney U: p = {safe_get(mw_test, ['p_value'], 1):.6f}")

        summary_lines.append("")

    summary_lines.append("=" * 100)

    # Print to console
    for line in summary_lines:
        print(line)

    # Save to file
    summary_file = os.path.join(results_folder, 'fixed_statistical_summary.txt')
    with open(summary_file, 'w') as f:
        f.write('\n'.join(summary_lines))

    print(f"✓ Fixed summary saved to: {summary_file}")

    # Also create CSV
    csv_file = os.path.join(results_folder, 'fixed_statistical_summary.csv')
    with open(csv_file, 'w') as f:
        f.write("Comparison,Metric,ISO_Value,C9_Value,p_value,Significant\n")

        # Burst rates
        if 'burst_rates' in all_results and all_results['burst_rates']:
            br = all_results['burst_rates']
            p_val = safe_get(br, ['p_value'], 1)
            sig = "YES" if isinstance(p_val, (int, float)) and p_val < 0.05 else "NO"
            f.write(
                f"Burst_Rates,Mean,{safe_get(br, ['mean_1'], 0):.4f},{safe_get(br, ['mean_2'], 0):.4f},{p_val:.6f},{sig}\n")

        # Peak spike voltage
        if 'peak_spike_voltage' in all_results and all_results['peak_spike_voltage']:
            psv = all_results['peak_spike_voltage']
            p_val = safe_get(psv, ['p_value'], 1)
            sig = "YES" if isinstance(p_val, (int, float)) and p_val < 0.05 else "NO"
            f.write(
                f"Peak_Spike_Voltage,Mean,{safe_get(psv, ['ISO_Glut_mean'], 0):.2f},{safe_get(psv, ['C9_Glut_mean'], 0):.2f},{p_val:.6f},{sig}\n")

    print(f"✓ CSV summary saved to: {csv_file}")
def run_full_statistical_comparison_with_files(iso_file, c9_file, results_folder, run_spike_shape=True):
    """
    Main function to run complete statistical comparison - UPDATED VERSION
    """
    print('\n' + '=' * 70)
    print('FULL STATISTICAL COMPARISON WORKFLOW')
    print('=' * 70)

    # Create results folder
    os.makedirs(results_folder, exist_ok=True)

    # Load data - check file type and load appropriately
    print(f"\nLoading ISO data from: {iso_file}")
    if iso_file.endswith('.h5') or iso_file.endswith('.hdf5'):
        iso_data = load_h5_data(iso_file)
    elif iso_file.endswith('.npy'):
        iso_data = np.load(iso_file, allow_pickle=True).item()
    else:
        raise ValueError(f"Unknown file format: {iso_file}")

    print(f"Loading C9 data from: {c9_file}")
    if c9_file.endswith('.h5') or c9_file.endswith('.hdf5'):
        c9_data = load_h5_data(c9_file)
    elif c9_file.endswith('.npy'):
        c9_data = np.load(c9_file, allow_pickle=True).item()
    else:
        raise ValueError(f"Unknown file format: {c9_file}")

    print(f"ISO data has {len(iso_data)} keys")
    print(f"C9 data has {len(c9_data)} keys")

    all_results = {}

    # Check if burst analysis data exists
    burst_keys = ['burst_rates_organoid', 'burst_rates_standard', 'burst_rates']
    has_burst_data = any(key in iso_data for key in burst_keys) and any(key in c9_data for key in burst_keys)

    if has_burst_data:
        print("Found existing burst analysis data")
        # Use existing burst data
        burst_data_iso = []
        burst_data_c9 = []

        for key in burst_keys:
            if key in iso_data:
                burst_data_iso = iso_data[key]
                break

        for key in burst_keys:
            if key in c9_data:
                burst_data_c9 = c9_data[key]
                break
    else:
        print("No burst analysis data found. Analyzing bursts from spike times...")
        print("This may take a few minutes...")

        # Analyze bursts from spike times
        iso_burst_results = analyze_bursts_from_spike_times(iso_data)
        c9_burst_results = analyze_bursts_from_spike_times(c9_data)

        if iso_burst_results and c9_burst_results:
            print(f"✓ Analyzed bursts from spike times:")
            print(
                f"  ISO: {iso_burst_results['channels_with_bursts']}/{iso_burst_results['total_channels_analyzed']} channels with bursts")
            print(
                f"  C9: {c9_burst_results['channels_with_bursts']}/{c9_burst_results['total_channels_analyzed']} channels with bursts")

            burst_data_iso = iso_burst_results['burst_rates_organoid']
            burst_data_c9 = c9_burst_results['burst_rates_organoid']
            spikes_per_burst_iso = iso_burst_results['spikes_per_burst_organoid']
            spikes_per_burst_c9 = c9_burst_results['spikes_per_burst_organoid']
            burst_durations_iso = iso_burst_results['burst_durations_organoid']
            burst_durations_c9 = c9_burst_results['burst_durations_organoid']
        else:
            print("❌ Could not analyze bursts from spike times")
            return None

    # 1. Compare BURST RATES
    print('\n1. Comparing burst rates...')
    if len(burst_data_iso) > 0 and len(burst_data_c9) > 0:
        burst_rate_results = compare_burst_rates(
            np.array(burst_data_iso),
            np.array(burst_data_c9),
            'ISO_Glut', 'C9_Glut'
        )
        all_results['burst_rates'] = burst_rate_results
    else:
        print("⚠️  Burst rate data not found or insufficient")
        print(f"  ISO burst data: {len(burst_data_iso)} samples")
        print(f"  C9 burst data: {len(burst_data_c9)} samples")

    # 2. Compare SPIKES PER BURST
    print('\n2. Comparing spikes per burst...')
    if len(spikes_per_burst_iso) > 0 and len(spikes_per_burst_c9) > 0:
        spikes_per_burst_results = compare_spikes_per_burst(
            np.array(spikes_per_burst_iso),
            np.array(spikes_per_burst_c9),
            'ISO_Glut', 'C9_Glut'
        )
        all_results['spikes_per_burst'] = spikes_per_burst_results
    else:
        print("⚠️  Spikes per burst data not found or insufficient")

    # 3. Compare BURST DURATIONS
    print('\n3. Comparing burst durations...')
    if len(burst_durations_iso) > 0 and len(burst_durations_c9) > 0:
        burst_duration_results = compare_burst_durations(
            np.array(burst_durations_iso),
            np.array(burst_durations_c9),
            'ISO_Glut', 'C9_Glut'
        )
        all_results['burst_durations'] = burst_duration_results
    else:
        print("⚠️  Burst duration data not found or insufficient")

    # Save all results
    results_file = os.path.join(results_folder, 'statistical_comparison_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(all_results, f)

    print(f'\n✅ All comparison results saved to: {results_file}')
    # 4. Compare Enhanced ISI Distributions
    print('\n4. Comparing enhanced ISI distributions...')
    # Look for enhanced ISI statistics files
    iso_isi_stats_file = iso_file.replace('full_results.h5', 'enhanced_isi_stats_ISO_Glut.npy')
    c9_isi_stats_file = c9_file.replace('full_results.h5', 'enhanced_isi_stats_C9_Glut.npy')

    # Also try alternative paths
    if not os.path.exists(iso_isi_stats_file):
        iso_isi_stats_file = iso_file.replace('.h5', '_enhanced_isi_stats.npy').replace('full_results',
                                                                                        'enhanced_isi_stats')
    if not os.path.exists(c9_isi_stats_file):
        c9_isi_stats_file = c9_file.replace('.h5', '_enhanced_isi_stats.npy').replace('full_results',
                                                                                      'enhanced_isi_stats')

    # Also check in the same directory as the main file
    if not os.path.exists(iso_isi_stats_file):
        iso_base_dir = os.path.dirname(iso_file)
        iso_isi_stats_file = os.path.join(iso_base_dir, 'enhanced_isi_stats_ISO_Glut.npy')
    if not os.path.exists(c9_isi_stats_file):
        c9_base_dir = os.path.dirname(c9_file)
        c9_isi_stats_file = os.path.join(c9_base_dir, 'enhanced_isi_stats_C9_Glut.npy')

    # Finally, look for any .npy file with 'enhanced_isi' in the name
    if not os.path.exists(iso_isi_stats_file):
        iso_dir = os.path.dirname(iso_file)
        for f in os.listdir(iso_dir):
            if f.endswith('.npy') and 'enhanced_isi' in f.lower():
                iso_isi_stats_file = os.path.join(iso_dir, f)
                break

    if not os.path.exists(c9_isi_stats_file):
        c9_dir = os.path.dirname(c9_file)
        for f in os.listdir(c9_dir):
            if f.endswith('.npy') and 'enhanced_isi' in f.lower():
                c9_isi_stats_file = os.path.join(c9_dir, f)
                break

    if os.path.exists(iso_isi_stats_file) and os.path.exists(c9_isi_stats_file):
        try:
            iso_isi_stats = np.load(iso_isi_stats_file, allow_pickle=True).item()
            c9_isi_stats = np.load(c9_isi_stats_file, allow_pickle=True).item()

            isi_results = compare_isi_distributions_enhanced(
                iso_isi_stats,
                c9_isi_stats,
                'ISO_Glut', 'C9_Glut'
            )
            all_results['enhanced_isi_distributions'] = isi_results
        except Exception as e:
            print(f"⚠️  Error comparing enhanced ISI distributions: {e}")
    else:
        print("⚠️  Enhanced ISI statistics files not found")
        print(f"  ISO ISI file: {iso_isi_stats_file}")
        print(f"  C9 ISI file: {c9_isi_stats_file}")

    # 5. Compare Peak Spike Voltages
    print('\n5. Comparing peak spike voltages...')
    # Look for average spike data files
    iso_spike_file = iso_file.replace('full_results.h5', 'average_spike_data_ISO_Glut.npy')
    c9_spike_file = c9_file.replace('full_results.h5', 'average_spike_data_C9_Glut.npy')

    # Alternative paths
    if not os.path.exists(iso_spike_file):
        iso_spike_file = iso_file.replace('.h5', '_average_spike_data.npy')
    if not os.path.exists(c9_spike_file):
        c9_spike_file = c9_file.replace('.h5', '_average_spike_data.npy')

    # Check in same directory
    if not os.path.exists(iso_spike_file):
        iso_base_dir = os.path.dirname(iso_file)
        iso_spike_file = os.path.join(iso_base_dir, 'average_spike_data_ISO_Glut.npy')
    if not os.path.exists(c9_spike_file):
        c9_base_dir = os.path.dirname(c9_file)
        c9_spike_file = os.path.join(c9_base_dir, 'average_spike_data_C9_Glut.npy')

    # Look for any .npy file with 'average_spike' in the name
    if not os.path.exists(iso_spike_file):
        iso_dir = os.path.dirname(iso_file)
        for f in os.listdir(iso_dir):
            if f.endswith('.npy') and ('average_spike' in f.lower() or 'spike_waveform' in f.lower()):
                iso_spike_file = os.path.join(iso_dir, f)
                break

    if not os.path.exists(c9_spike_file):
        c9_dir = os.path.dirname(c9_file)
        for f in os.listdir(c9_dir):
            if f.endswith('.npy') and ('average_spike' in f.lower() or 'spike_waveform' in f.lower()):
                c9_spike_file = os.path.join(c9_dir, f)
                break

    if os.path.exists(iso_spike_file) and os.path.exists(c9_spike_file):
        try:
            iso_spike_data = np.load(iso_spike_file, allow_pickle=True).item()
            c9_spike_data = np.load(c9_spike_file, allow_pickle=True).item()

            spike_voltage_results = compare_peak_spike_voltages(
                iso_spike_data,
                c9_spike_data,
                'ISO_Glut', 'C9_Glut'
            )
            all_results['peak_spike_voltages'] = spike_voltage_results

            # Also compare average spike shapes if waveforms exist
            if 'average_spike_waveform' in iso_spike_data and 'average_spike_waveform' in c9_spike_data:
                if len(iso_spike_data['average_spike_waveform']) > 0 and len(
                        c9_spike_data['average_spike_waveform']) > 0:
                    spike_shape_results = compare_average_spike_shapes(
                        iso_spike_file, c9_spike_file
                    )
                    all_results['spike_shapes'] = spike_shape_results

        except Exception as e:
            print(f"⚠️  Error comparing peak spike voltages: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("⚠️  Average spike data files not found")
        print(f"  ISO spike file: {iso_spike_file}")
        print(f"  C9 spike file: {c9_spike_file}")

    # 6. Organoid Burst Rate Statistics (if available in loaded data)
    print('\n6. Checking for organoid burst rate statistics...')

    # First, check if we already have organoid burst rates from earlier analysis
    if 'burst_rates_organoid' in iso_data and 'burst_rates_organoid' in c9_data:
        burst_data_iso = iso_data['burst_rates_organoid']
        burst_data_c9 = c9_data['burst_rates_organoid']

        # Filter out zeros and NaNs
        burst_data_iso = burst_data_iso[~np.isnan(burst_data_iso)]
        burst_data_c9 = burst_data_c9[~np.isnan(burst_data_c9)]
        burst_data_iso = burst_data_iso[burst_data_iso > 0]
        burst_data_c9 = burst_data_c9[burst_data_c9 > 0]

        if len(burst_data_iso) > 0 and len(burst_data_c9) > 0:
            print(f"  Organoid burst rates: ISO n={len(burst_data_iso)}, C9 n={len(burst_data_c9)}")
            print(f"  ISO mean: {np.mean(burst_data_iso):.4f} bursts/sec")
            print(f"  C9 mean: {np.mean(burst_data_c9):.4f} bursts/sec")

            # Statistical test
            t_stat, p_value = stats.ttest_ind(burst_data_iso, burst_data_c9, equal_var=False)
            print(f"  Welch's t-test: t = {t_stat:.3f}, p = {p_value:.6f}")

            # Add to results
            all_results['organoid_burst_rates'] = {
                'mean_iso': np.mean(burst_data_iso),
                'mean_c9': np.mean(burst_data_c9),
                'std_iso': np.std(burst_data_iso, ddof=1),
                'std_c9': np.std(burst_data_c9, ddof=1),
                'n_iso': len(burst_data_iso),
                'n_c9': len(burst_data_c9),
                't_stat': t_stat,
                'p_value': p_value
            }

            # Create comparison plot specifically for organoid parameters
            fig, ax = plt.subplots(figsize=(10, 6))

            # Box plot
            positions = [1, 2]
            bp = ax.boxplot([burst_data_iso, burst_data_c9], positions=positions,
                            widths=0.6, patch_artist=True)

            colors = ['#1f77b4', '#ff7f0e']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.6)

            # Add individual data points
            for i, data in enumerate([burst_data_iso, burst_data_c9]):
                x = np.random.normal(positions[i], 0.04, size=len(data))
                ax.scatter(x, data, alpha=0.6, color=colors[i], s=30, edgecolor='white', linewidth=0.5)

            # Significance marker
            if p_value < 0.05:
                y_max = max(np.max(burst_data_iso), np.max(burst_data_c9))
                y_pos = y_max * 1.1
                ax.plot([1, 1, 2, 2], [y_pos * 0.95, y_pos, y_pos, y_pos * 0.95], color='black', lw=1.5)

                if p_value < 0.001:
                    stars = '***'
                elif p_value < 0.01:
                    stars = '**'
                else:
                    stars = '*'

                ax.text(1.5, y_pos * 1.02, stars, ha='center', va='bottom', fontsize=14, fontweight='bold')

            ax.set_xticklabels(['ISO_Glut (Organoid)', 'C9_Glut (Organoid)'], fontsize=12)
            ax.set_ylabel('Burst Rate (Hz)', fontsize=12)
            ax.set_title(f'Organoid Burst Rate Comparison\np = {p_value:.4f}', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)

            # Add sample sizes
            ax.text(1, ax.get_ylim()[0] * 1.02, f'n={len(burst_data_iso)}',
                    ha='center', va='top', fontsize=10)
            ax.text(2, ax.get_ylim()[0] * 1.02, f'n={len(burst_data_c9)}',
                    ha='center', va='top', fontsize=10)

            plt.tight_layout()

            # Save plot
            plot_file = os.path.join(results_folder, 'organoid_burst_rate_comparison.png')
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            print(f"✓ Organoid burst rate plot saved to: {plot_file}")
            plt.show()
        else:
            print("⚠️  No valid organoid burst rate data found in loaded files")
    else:
        print("⚠️  Organoid burst rate data not found in HDF5 files")
        print("  Looking for alternative burst analysis files...")

        # Try to find burst comparison results files
        iso_burst_file = iso_file.replace('full_results.h5', 'burst_comparison_results_ISO_Glut.npy')
        c9_burst_file = c9_file.replace('full_results.h5', 'burst_comparison_results_C9_Glut.npy')

        if os.path.exists(iso_burst_file) and os.path.exists(c9_burst_file):
            try:
                iso_burst_data = np.load(iso_burst_file, allow_pickle=True).item()
                c9_burst_data = np.load(c9_burst_file, allow_pickle=True).item()

                # Extract organoid burst rates
                if 'organoid_params' in iso_burst_data and 'organoid_params' in c9_burst_data:
                    iso_org_rates = iso_burst_data['organoid_params'].get('burst_rates', [])
                    c9_org_rates = c9_burst_data['organoid_params'].get('burst_rates', [])

                    if len(iso_org_rates) > 0 and len(c9_org_rates) > 0:
                        iso_org_rates = np.array(iso_org_rates).flatten()
                        c9_org_rates = np.array(c9_org_rates).flatten()

                        # Filter out zeros and NaNs
                        iso_org_rates = iso_org_rates[~np.isnan(iso_org_rates)]
                        c9_org_rates = c9_org_rates[~np.isnan(c9_org_rates)]
                        iso_org_rates = iso_org_rates[iso_org_rates > 0]
                        c9_org_rates = c9_org_rates[c9_org_rates > 0]

                        if len(iso_org_rates) > 0 and len(c9_org_rates) > 0:
                            print(f"  Found organoid burst rates in comparison files")
                            print(f"  ISO n={len(iso_org_rates)}, C9 n={len(c9_org_rates)}")

                            # Statistical test
                            t_stat, p_value = stats.ttest_ind(iso_org_rates, c9_org_rates, equal_var=False)

                            all_results['organoid_burst_rates'] = {
                                'mean_iso': np.mean(iso_org_rates),
                                'mean_c9': np.mean(c9_org_rates),
                                'std_iso': np.std(iso_org_rates, ddof=1),
                                'std_c9': np.std(c9_org_rates, ddof=1),
                                'n_iso': len(iso_org_rates),
                                'n_c9': len(c9_org_rates),
                                't_stat': t_stat,
                                'p_value': p_value
                            }
            except Exception as e:
                print(f"  Error loading burst comparison files: {e}")
    # 7. Perform Peak Spike Voltage T-Test (specific for your 49 vs 51 comparison)
    print('\n7. Performing peak spike voltage t-test...')
    try:
        peak_ttest_results = compare_peak_spike_voltage_ttest(
            iso_file=iso_file,
            c9_file=c9_file,
            label1='ISO_Glut',
            label2='C9_Glut'
        )
        all_results['peak_spike_voltage_ttest'] = peak_ttest_results
    except Exception as e:
        print(f"⚠️  Error performing peak spike voltage t-test: {e}")
    # 7. Create comprehensive summary table with all new statistics
    print('\n' + '=' * 60)
    print('CREATING COMPREHENSIVE STATISTICAL SUMMARY')
    print('=' * 60)

    # Update create_summary_table to include new statistics
    def create_summary_table(all_results, results_folder):
        """
        Create a summary table of statistical results including new metrics
        """
        print('\n' + '=' * 60)
        print('STATISTICAL SUMMARY')
        print('=' * 60)

        summary_lines = []
        summary_lines.append("=" * 80)
        summary_lines.append("COMPREHENSIVE STATISTICAL COMPARISON SUMMARY: ISO_Glut vs C9_Glut")
        summary_lines.append("=" * 80)
        summary_lines.append("")

        # Burst rates
        if 'burst_rates' in all_results and all_results['burst_rates']:
            br = all_results['burst_rates']
            summary_lines.append("BURST RATES (Standard Parameters):")
            summary_lines.append(f"  ISO_Glut: {br['mean_1']:.4f} ± {br['std_1']:.4f} (n={br['n_1']})")
            summary_lines.append(f"  C9_Glut:  {br['mean_2']:.4f} ± {br['std_2']:.4f} (n={br['n_2']})")
            summary_lines.append(f"  Welch's t-test: t = {br['t_stat']:.3f}, p = {br['p_value']:.6f}")
            if br['p_value'] < 0.05:
                summary_lines.append(f"  → SIGNIFICANT (p < 0.05)")
            else:
                summary_lines.append(f"  → NOT significant (p ≥ 0.05)")
            summary_lines.append("")

        # Organoid burst rates
        if 'organoid_burst_rates' in all_results and all_results['organoid_burst_rates']:
            obr = all_results['organoid_burst_rates']
            summary_lines.append("ORGANOID BURST RATES:")
            summary_lines.append(f"  ISO_Glut: {obr['mean_iso']:.4f} ± {obr['std_iso']:.4f} (n={obr['n_iso']})")
            summary_lines.append(f"  C9_Glut:  {obr['mean_c9']:.4f} ± {obr['std_c9']:.4f} (n={obr['n_c9']})")
            summary_lines.append(f"  Welch's t-test: t = {obr['t_stat']:.3f}, p = {obr['p_value']:.6f}")
            if obr['p_value'] < 0.05:
                summary_lines.append(f"  → SIGNIFICANT (p < 0.05)")
            else:
                summary_lines.append(f"  → NOT significant (p ≥ 0.05)")
            summary_lines.append("")

        # Spikes per burst
        if 'spikes_per_burst' in all_results and all_results['spikes_per_burst']:
            spb = all_results['spikes_per_burst']
            summary_lines.append("SPIKES PER BURST:")
            summary_lines.append(f"  ISO_Glut: {spb['mean_1']:.2f} ± {spb['std_1']:.2f} (n={spb['n_1']})")
            summary_lines.append(f"  C9_Glut:  {spb['mean_2']:.2f} ± {spb['std_2']:.2f} (n={spb['n_2']})")
            summary_lines.append(f"  Welch's t-test: p = {spb['t_test']['p_value']:.6f}")
            summary_lines.append(f"  Mann-Whitney U: p = {spb['mann_whitney']['p_value']:.6f}")
            if spb['t_test']['p_value'] < 0.05:
                summary_lines.append(f"  → SIGNIFICANT (t-test p < 0.05)")
            elif spb['mann_whitney']['p_value'] < 0.05:
                summary_lines.append(f"  → SIGNIFICANT (Mann-Whitney p < 0.05)")
            else:
                summary_lines.append(f"  → NOT significant")
            summary_lines.append("")

        # Burst durations
        if 'burst_durations' in all_results and all_results['burst_durations']:
            bd = all_results['burst_durations']
            summary_lines.append("BURST DURATIONS (ms):")
            summary_lines.append(f"  ISO_Glut: {bd['mean_1']:.1f} ± {bd['std_1']:.1f} (n={bd['n_1']})")
            summary_lines.append(f"  C9_Glut:  {bd['mean_2']:.1f} ± {bd['std_2']:.1f} (n={bd['n_2']})")
            summary_lines.append(f"  Welch's t-test: p = {bd['t_test']['p_value']:.6f}")
            summary_lines.append(f"  Mann-Whitney U: p = {bd['mann_whitney']['p_value']:.6f}")
            if bd['t_test']['p_value'] < 0.05:
                summary_lines.append(f"  → SIGNIFICANT (t-test p < 0.05)")
            elif bd['mann_whitney']['p_value'] < 0.05:
                summary_lines.append(f"  → SIGNIFICANT (Mann-Whitney p < 0.05)")
            else:
                summary_lines.append(f"  → NOT significant")
            summary_lines.append("")

        # Enhanced ISI distributions
        if 'enhanced_isi_distributions' in all_results and all_results['enhanced_isi_distributions']:
            isi = all_results['enhanced_isi_distributions']
            summary_lines.append("ENHANCED ISI DISTRIBUTIONS:")
            summary_lines.append(
                f"  Mean ISI - ISO: {isi['mean_comparison']['mean_1']:.1f} ms, C9: {isi['mean_comparison']['mean_2']:.1f} ms")
            summary_lines.append(
                f"  Median ISI - ISO: {isi['median_comparison']['median_1']:.1f} ms, C9: {isi['median_comparison']['median_2']:.1f} ms")
            summary_lines.append(f"  Mean ISI comparison: p = {isi['mean_comparison']['p_value']:.6f}")
            summary_lines.append(f"  Median ISI comparison: p = {isi['median_comparison']['p_value']:.6f}")
            summary_lines.append(
                f"  Distribution comparison (KS test): p = {isi['distribution_comparison']['p_value']:.6f}")
            summary_lines.append(
                f"  Burst fraction (<150ms) - ISO: {isi['burst_fraction']['frac_1']:.3f}, C9: {isi['burst_fraction']['frac_2']:.3f}")
            if isi['mean_comparison']['p_value'] < 0.05:
                summary_lines.append(f"  → SIGNIFICANT difference in mean ISI (p < 0.05)")
            if isi['distribution_comparison']['p_value'] < 0.05:
                summary_lines.append(f"  → SIGNIFICANT difference in ISI distributions (p < 0.05)")
            summary_lines.append("")

        # Peak spike voltages
        if 'peak_spike_voltages' in all_results and all_results['peak_spike_voltages']:
            psv = all_results['peak_spike_voltages']
            summary_lines.append("PEAK SPIKE VOLTAGES:")
            summary_lines.append(
                f"  Peak mean spike voltage - ISO: {psv['peak_voltages']['peak_1']:.2f} µV, C9: {psv['peak_voltages']['peak_2']:.2f} µV")
            summary_lines.append(
                f"  Difference: {abs(psv['peak_voltages']['peak_1'] - psv['peak_voltages']['peak_2']):.2f} µV ({psv['peak_voltages']['pct_difference']:.1f}%)")
            summary_lines.append(
                f"  Mean spike amplitude - ISO: {psv['amplitudes']['mean_1']:.2f} ± {psv['amplitudes']['std_1']:.2f} µV")
            summary_lines.append(
                f"  Mean spike amplitude - C9: {psv['amplitudes']['mean_2']:.2f} ± {psv['amplitudes']['std_2']:.2f} µV")
            summary_lines.append(
                f"  Spikes analyzed - ISO: {psv['sample_sizes']['n_1']:,}, C9: {psv['sample_sizes']['n_2']:,}")
            summary_lines.append("")

        # Spike shapes
        if 'spike_shapes' in all_results and all_results['spike_shapes']:
            summary_lines.append("SPIKE SHAPES:")
            summary_lines.append(f"  ✓ Average spike shapes compared (see plot)")
            summary_lines.append("")

        summary_lines.append("=" * 80)

        # Print to console
        for line in summary_lines:
            print(line)

        # Save to file
        summary_file = os.path.join(results_folder, 'comprehensive_statistical_summary.txt')
        with open(summary_file, 'w') as f:
            f.write('\n'.join(summary_lines))

        print(f"✓ Comprehensive summary saved to: {summary_file}")

        # Also create a CSV summary for easier data import
        csv_file = os.path.join(results_folder, 'statistical_summary.csv')
        with open(csv_file, 'w') as f:
            f.write("Metric,ISO_Value,ISO_SD,ISO_n,C9_Value,C9_SD,C9_n,p_value,Significant\n")

            # Add each metric
            if 'organoid_burst_rates' in all_results:
                obr = all_results['organoid_burst_rates']
                sig = "YES" if obr['p_value'] < 0.05 else "NO"
                f.write(
                    f"Organoid_Burst_Rate,{obr['mean_iso']},{obr['std_iso']},{obr['n_iso']},{obr['mean_c9']},{obr['std_c9']},{obr['n_c9']},{obr['p_value']},{sig}\n")

            if 'enhanced_isi_distributions' in all_results:
                isi = all_results['enhanced_isi_distributions']
                sig = "YES" if isi['mean_comparison']['p_value'] < 0.05 else "NO"
                f.write(
                    f"Mean_ISI,{isi['mean_comparison']['mean_1']},,,{isi['mean_comparison']['mean_2']},,,{isi['mean_comparison']['p_value']},{sig}\n")

                sig = "YES" if isi['median_comparison']['p_value'] < 0.05 else "NO"
                f.write(
                    f"Median_ISI,{isi['median_comparison']['median_1']},,,{isi['median_comparison']['median_2']},,,{isi['median_comparison']['p_value']},{sig}\n")

                sig = "YES" if isi['distribution_comparison']['p_value'] < 0.05 else "NO"
                f.write(
                    f"ISI_Distribution_KS,{isi['distribution_comparison']['stat']},,,{isi['distribution_comparison']['p_value']},,,,{sig}\n")

            if 'peak_spike_voltages' in all_results:
                psv = all_results['peak_spike_voltages']
                f.write(f"Peak_Spike_Voltage,{psv['peak_voltages']['peak_1']},,,{psv['peak_voltages']['peak_2']},,,,\n")
                f.write(
                    f"Mean_Spike_Amplitude,{psv['amplitudes']['mean_1']},{psv['amplitudes']['std_1']},{psv['sample_sizes']['n_1']},{psv['amplitudes']['mean_2']},{psv['amplitudes']['std_2']},{psv['sample_sizes']['n_2']},,\n")
            # Peak Spike Voltage T-Test
            if 'peak_spike_voltage_ttest' in all_results and all_results['peak_spike_voltage_ttest']:
                pst = all_results['peak_spike_voltage_ttest']
                summary_lines.append("PEAK SPIKE VOLTAGE T-TEST:")
                summary_lines.append(
                    f"  ISO_Glut: {pst['ISO_Glut_mean']:.2f} ± {pst['ISO_Glut_std']:.2f} µV (n={pst['ISO_Glut_n']})")
                summary_lines.append(
                    f"  C9_Glut:  {pst['C9_Glut_mean']:.2f} ± {pst['C9_Glut_std']:.2f} µV (n={pst['C9_Glut_n']})")
                summary_lines.append(
                    f"  Welch's t-test: t({pst['degrees_of_freedom']:.1f}) = {pst['t_statistic']:.3f}, p = {pst['p_value']:.6f}")
                if pst['significant']:
                    summary_lines.append(f"  → SIGNIFICANT (p < 0.05)")
                    summary_lines.append(f"  Mean difference: {pst['mean_difference']:.2f} µV")
                    summary_lines.append(f"  Cohen's d: {pst['cohens_d']:.3f}")
                else:
                    summary_lines.append(f"  → NOT significant (p ≥ 0.05)")
                summary_lines.append("")
        print(f"✓ CSV summary saved to: {csv_file}")

    # Call the updated summary function
    create_summary_table(all_results, results_folder)

    # Save all results
    results_file = os.path.join(results_folder, 'comprehensive_statistical_comparison_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(all_results, f)

    print(f'\n✅ All comparison results saved to: {results_file}')
    print(f'\n📊 Total statistical comparisons performed: {len(all_results)}')

    return all_results

    # Create summary table
    create_summary_table(all_results, results_folder)

    return all_results


def create_summary_table(all_results, results_folder):
    """
    Create a summary table of statistical results
    """
    print('\n' + '=' * 60)
    print('STATISTICAL SUMMARY')
    print('=' * 60)

    summary_lines = []
    summary_lines.append("=" * 80)
    summary_lines.append("STATISTICAL COMPARISON SUMMARY: ISO_Glut vs C9_Glut")
    summary_lines.append("=" * 80)
    summary_lines.append("")

    # Burst rates
    if 'burst_rates' in all_results and all_results['burst_rates']:
        br = all_results['burst_rates']
        summary_lines.append("BURST RATES (Hz):")
        summary_lines.append(f"  ISO_Glut: {br['mean_1']:.4f} ± {br['std_1']:.4f} (n={br['n_1']})")
        summary_lines.append(f"  C9_Glut:  {br['mean_2']:.4f} ± {br['std_2']:.4f} (n={br['n_2']})")
        summary_lines.append(f"  Welch's t-test: t = {br['t_stat']:.3f}, p = {br['p_value']:.6f}")
        if br['p_value'] < 0.05:
            summary_lines.append(f"  → SIGNIFICANT (p < 0.05)")
        else:
            summary_lines.append(f"  → NOT significant (p ≥ 0.05)")
        summary_lines.append("")

    # Spikes per burst
    if 'spikes_per_burst' in all_results and all_results['spikes_per_burst']:
        spb = all_results['spikes_per_burst']
        summary_lines.append("SPIKES PER BURST:")
        summary_lines.append(f"  ISO_Glut: {spb['mean_1']:.2f} ± {spb['std_1']:.2f} (n={spb['n_1']})")
        summary_lines.append(f"  C9_Glut:  {spb['mean_2']:.2f} ± {spb['std_2']:.2f} (n={spb['n_2']})")
        summary_lines.append(f"  Welch's t-test: p = {spb['t_test']['p_value']:.6f}")
        summary_lines.append(f"  Mann-Whitney U: p = {spb['mann_whitney']['p_value']:.6f}")
        if spb['t_test']['p_value'] < 0.05:
            summary_lines.append(f"  → SIGNIFICANT (t-test p < 0.05)")
        elif spb['mann_whitney']['p_value'] < 0.05:
            summary_lines.append(f"  → SIGNIFICANT (Mann-Whitney p < 0.05)")
        else:
            summary_lines.append(f"  → NOT significant")
        summary_lines.append("")

    # Burst durations
    if 'burst_durations' in all_results and all_results['burst_durations']:
        bd = all_results['burst_durations']
        summary_lines.append("BURST DURATIONS (ms):")
        summary_lines.append(f"  ISO_Glut: {bd['mean_1']:.1f} ± {bd['std_1']:.1f} (n={bd['n_1']})")
        summary_lines.append(f"  C9_Glut:  {bd['mean_2']:.1f} ± {bd['std_2']:.1f} (n={bd['n_2']})")
        summary_lines.append(f"  Welch's t-test: p = {bd['t_test']['p_value']:.6f}")
        summary_lines.append(f"  Mann-Whitney U: p = {bd['mann_whitney']['p_value']:.6f}")
        if bd['t_test']['p_value'] < 0.05:
            summary_lines.append(f"  → SIGNIFICANT (t-test p < 0.05)")
        elif bd['mann_whitney']['p_value'] < 0.05:
            summary_lines.append(f"  → SIGNIFICANT (Mann-Whitney p < 0.05)")
        else:
            summary_lines.append(f"  → NOT significant")
        summary_lines.append("")

    summary_lines.append("=" * 80)

    # Print to console
    for line in summary_lines:
        print(line)

    # Save to file
    summary_file = os.path.join(results_folder, 'statistical_summary.txt')
    with open(summary_file, 'w') as f:
        f.write('\n'.join(summary_lines))

    print(f"✓ Summary saved to: {summary_file}")


# Main execution function
if __name__ == "__main__":
    # Define paths based on your server structure
    RESULTS_BASE = '/home/s.tesema1/figures_and_results'

    # CORRECTED FILE PATHS - use the actual HDF5 files
    iso_file = os.path.join(RESULTS_BASE, 'ISO_Glut/ISO_Glut_full_results.h5')
    c9_file = os.path.join(RESULTS_BASE, 'C9_Glut/C9_Glut_full_results.h5')
    results_folder = os.path.join(RESULTS_BASE, 'STATISTICAL_COMPARISON')

    print("=" * 70)
    print("RUNNING STATISTICAL COMPARISON")
    print("=" * 70)
    print(f"ISO file: {iso_file}")
    print(f"C9 file: {c9_file}")
    print(f"Results folder: {results_folder}")

    # Verify files exist
    if not os.path.exists(iso_file):
        print(f"❌ ISO file not found: {iso_file}")
        # Try alternative paths
        alt_iso_file = os.path.join(RESULTS_BASE, 'ISO_Glut_full_results.h5')
        if os.path.exists(alt_iso_file):
            iso_file = alt_iso_file
            print(f"Using alternative path: {iso_file}")
        else:
            print("Check if your analysis saved files with correct names")
            exit(1)

    if not os.path.exists(c9_file):
        print(f"❌ C9 file not found: {c9_file}")
        # Try alternative paths
        alt_c9_file = os.path.join(RESULTS_BASE, 'C9_Glut_full_results.h5')
        if os.path.exists(alt_c9_file):
            c9_file = alt_c9_file
            print(f"Using alternative path: {c9_file}")
        else:
            print("Check if your analysis saved files with correct names")
            exit(1)

    # Run the comparison
    results = run_full_statistical_comparison_with_files(
        iso_file=iso_file,
        c9_file=c9_file,
        results_folder=results_folder,
        run_spike_shape=True
    )

    print(f"\n✅ Statistical comparison complete!")
    print(f"📊 Results saved in: {results_folder}")