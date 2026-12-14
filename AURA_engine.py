import numpy as np
import pandas as pd
import neurokit2 as nk
import vitaldb
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

def extract_patient_features(case_id=1, sampling_rate=100):
    """
    Downloads raw surgical tracks for a patient case from VitalDB,
    establishes a 3-minute pre-op baseline, and extracts 60s sliding window deltas.
    """
    print(f"Loading VitalDB Case ID: {case_id}...")
    track_names = ['SNUADC/ECG_II', 'SNUADC/PLETH', 'Solar 8000/HR', 'Solar 8000/ART_MBP']
    
    try:
        vf = vitaldb.VitalFile(case_id, track_names)
        df = vf.to_pandas(track_names, interval=1/sampling_rate)
        df.columns = ['ECG', 'PPG', 'HR', 'MAP']
        df = df.dropna().reset_index(drop=True)
    except Exception as e:
        print(f"Error loading case {case_id}: {e}")
        return None

    # Step 1: Establish 3-Minute Pre-Op Baseline (0 to 180 seconds)
    baseline_samples = 3 * 60 * sampling_rate
    baseline_df = df.iloc[:baseline_samples]
    
    # Process Baseline ECG for HRV
    _, rpeaks_base = nk.ecg_peaks(baseline_df['ECG'].values, sampling_rate=sampling_rate)
    hrv_base = nk.hrv_time(rpeaks_base, sampling_rate=sampling_rate)
    
    base_rmssd = hrv_base['HRV_RMSSD'].values[0] if 'HRV_RMSSD' in hrv_base else 50.0
    base_ppg_amp = np.ptp(baseline_df['PPG'].values)
    base_hr = baseline_df['HR'].mean()
    base_map = baseline_df['MAP'].mean()

    # Step 2: Extract 60s Sliding Windows (10s Step Size)
    window_sec = 60
    step_sec = 10
    window_samples = window_sec * sampling_rate
    step_samples = step_sec * sampling_rate
    
    records = []
    
    for start in range(baseline_samples, len(df) - window_samples - (60 * sampling_rate), step_samples):
        win = df.iloc[start : start + window_samples]
        future_win = df.iloc[start + window_samples : start + window_samples + (60 * sampling_rate)]
        
        # Target Labeling: HR or MAP rise >= 20% in the next 60 seconds
        future_hr_max = future_win['HR'].max()
        future_map_max = future_win['MAP'].max()
        target = 1 if (future_hr_max >= base_hr * 1.20) or (future_map_max >= base_map * 1.20) else 0
        
        # Calculate Window HRV & Waveform Features
        try:
            _, rpeaks = nk.ecg_peaks(win['ECG'].values, sampling_rate=sampling_rate)
            hrv_win = nk.hrv_time(rpeaks, sampling_rate=sampling_rate)
            win_rmssd = hrv_win['HRV_RMSSD'].values[0] if 'HRV_RMSSD' in hrv_win else base_rmssd
        except:
            win_rmssd = base_rmssd
            
        win_ppg_amp = np.ptp(win['PPG'].values)
        win_hr = win['HR'].mean()
        win_map = win['MAP'].mean()
        
        # Calculate Patient-Anchored Baseline Deltas (Δ)
        delta_rmssd = (win_rmssd - base_rmssd) / (base_rmssd + 1e-5)
        delta_ppg_amp = (win_ppg_amp - base_ppg_amp) / (base_ppg_amp + 1e-5)
        delta_hr = (win_hr - base_hr) / (base_hr + 1e-5)
        delta_map = (win_map - base_map) / (base_map + 1e-5)
        
        records.append({
            'case_id': case_id,
            'timestamp_sec': start / sampling_rate,
            'delta_rmssd': delta_rmssd,
            'delta_ppg_amp': delta_ppg_amp,
            'delta_hr': delta_hr,
            'delta_map': delta_map,
            'target': target
        })
        
    return pd.DataFrame(records)

# Model Training Script with Patient-Wise GroupKFold Validation
def train_aura_model(case_ids=[1, 2, 3, 4, 5]):
    dataset_list = []
    for cid in case_ids:
        df_case = extract_patient_features(case_id=cid)
        if df_case is not None and not df_case.empty:
            dataset_list.append(df_case)
            
    if not dataset_list:
        print("No valid cases loaded.")
        return None
        
    full_df = pd.concat(dataset_list, ignore_index=True)
    
    features = ['delta_rmssd', 'delta_ppg_amp', 'delta_hr', 'delta_map']
    X = full_df[features]
    y = full_df['target']
    groups = full_df['case_id']
    
    # GroupKFold by Patient ID to avoid data leakage
    gkf = GroupKFold(n_splits=3)
    auroc_scores = []
    
    for train_idx, test_idx in gkf.split(X, y, groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        model = lgb.LGBMClassifier(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42)
        model.fit(X_train, y_train)
        
        preds = model.predict_proba(X_test)[:, 1]
        score = roc_auc_score(y_test, preds)
        auroc_scores.append(score)
        
    print(f"\n✅ GroupKFold Patient-Wise AUROC: {np.mean(auroc_scores):.4f}")
    
    # Final Fit on Full Dataset for Live Ingestion
    final_model = lgb.LGBMClassifier(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42)
    final_model.fit(X, y)
    return final_model

if __name__ == "__main__":
    trained_model = train_aura_model(case_ids=[1, 2, 3])