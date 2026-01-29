import os
import pandas as pd
from datetime import datetime

ATTENDANCE_DIR = "attendance"
ATTENDANCE_FILE = os.path.join(ATTENDANCE_DIR, "attendance.csv")

def init_attendance_file():
    if not os.path.exists(ATTENDANCE_DIR):
        os.makedirs(ATTENDANCE_DIR)

    # If file does not exist OR is empty → create with headers
    if not os.path.exists(ATTENDANCE_FILE) or os.stat(ATTENDANCE_FILE).st_size == 0:
        df = pd.DataFrame(columns=["Name", "Date", "Punch_In", "Punch_Out"])
        df.to_csv(ATTENDANCE_FILE, index=False)

def punch_in(name):
    init_attendance_file()

    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")

    df = pd.read_csv(ATTENDANCE_FILE)

    # Check if already punched in today
    record = df[(df["Name"] == name) & (df["Date"] == today)]

    if not record.empty:
        print(f"[INFO] {name} has already punched in today.")
        return

    new_entry = {
        "Name": name,
        "Date": today,
        "Punch_In": current_time,
        "Punch_Out": ""
    }

    df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
    df.to_csv(ATTENDANCE_FILE, index=False)

    print(f"[SUCCESS] Punch-in recorded for {name} at {current_time}")

def punch_out(name):
    init_attendance_file()

    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")

    df = pd.read_csv(ATTENDANCE_FILE)

    mask = (df["Name"] == name) & (df["Date"] == today)

    if not mask.any():
        print(f"[INFO] No punch-in found for {name} today.")
        return

    if df.loc[mask, "Punch_Out"].values[0] != "":
        print(f"[INFO] {name} has already punched out today.")
        return

    df.loc[mask, "Punch_Out"] = current_time
    df.to_csv(ATTENDANCE_FILE, index=False)

    print(f"[SUCCESS] Punch-out recorded for {name} at {current_time}")
