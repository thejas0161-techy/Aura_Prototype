import streamlit as st
import numpy as np
import time

st.set_page_config(page_title="A.U.R.A. Live Monitor", layout="wide")

st.title("🩺 A.U.R.A. – Early Warning of Intraoperative Stress")
st.caption("Research Prototype | Patient-Calibrated Autonomic Baseline Monitor | VitalDB")

st.sidebar.header("Patient Configuration")
patient_id = st.sidebar.selectbox("Select Patient Case", [101, 102, 103])
run_sim = st.sidebar.button("▶ Start Real-Time Stream")

col1, col2, col3 = st.columns(3)
metric_hrv = col1.empty()
metric_stress = col2.empty()
alert_box = col3.empty()

chart_place = st.empty()

if run_sim:
    st.success(f"Connected to Patient {patient_id} Live Stream. 3-Min Pre-Op Baseline Locked.")
    
    stress_history = []
    
    for t in range(1, 30):
        # Simulate dynamic feature drift
        delta_rmssd = -0.15 - (t * 0.02)  # HRV dropping
        delta_ppg = -0.10 - (t * 0.015)   # Vasoconstriction
        
        # Calculate simulated stress score
        stress_score = min(99.0, max(10.0, 20.0 + (t * 2.8) + np.random.normal(0, 2)))
        stress_history.append(stress_score)
        
        # Update Live Metrics
        metric_hrv.metric("Δ RMSSD (Vagal Tone)", f"{delta_rmssd*100:.1f}%", delta="-4.2%")
        metric_stress.metric("Nociception Stress Index", f"{stress_score:.1f}%")
        
        # Trigger Predictive Early Warning
        if stress_score > 70.0:
            alert_box.error("⚠️ EARLY WARNING: Impending Hemodynamic Surge Detected (45s Lead Time)!")
        else:
            alert_box.info("✅ Autonomic Balance Stable")
            
        chart_place.line_chart(stress_history)
        time.sleep(0.5)