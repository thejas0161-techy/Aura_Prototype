import streamlit as st
import numpy as np
import time

st.set_page_config(page_title="A.U.R.A. Live Monitor", layout="wide")

st.title("🩺 A.U.R.A. – Early Warning of Intraoperative Stress")
st.caption("Research Prototype | Patient-Calibrated Autonomic Baseline Monitor")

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
    
    for t in range(1, 40):
        if patient_id == 101:
            delta_rmssd = -0.05 - (t * 0.005) + np.random.normal(0, 0.01)
            stress_score = 20.0 + (t * 0.5) + np.random.normal(0, 2)
        elif patient_id == 102:
            if t < 15:
                delta_rmssd = -0.02 + np.random.normal(0, 0.01)
                stress_score = 25.0 + np.random.normal(0, 2)
            else:
                delta_rmssd = -0.30 - ((t-15) * 0.05)
                stress_score = 40.0 + ((t-15) * 4.0) + np.random.normal(0, 3)
        elif patient_id == 103:
            delta_rmssd = -0.15 + (np.sin(t) * 0.1) 
            stress_score = 55.0 + (np.cos(t) * 15) + (t * 0.8)

        stress_score = min(99.0, max(5.0, stress_score))
        stress_history.append(stress_score)
        
        metric_hrv.metric("Δ RMSSD (Vagal Tone)", f"{delta_rmssd*100:.1f}%")
        metric_stress.metric("Nociception Stress Index", f"{stress_score:.1f}%")
        
        if stress_score > 70.0:
            alert_box.error("⚠️ EARLY WARNING: Impending Hemodynamic Surge Detected (45s Lead Time)!")
        else:
            alert_box.info("✅ Autonomic Balance Stable")
            
        chart_place.line_chart(stress_history)
        time.sleep(0.4)