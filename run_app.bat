@echo off
D:
cd \seizure

call app_env\Scripts\activate

streamlit run app.py

pause