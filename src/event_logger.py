
import csv
import os
from datetime import datetime

LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "security_events.csv")

def log_event(filename, detection_type, anomaly_score, alert_status):
    os.makedirs(LOG_DIR, exist_ok=True)

    file_exists = os.path.isfile(LOG_FILE)

    with open(LOG_FILE, "a", newline="") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "Timestamp",
                "Filename",
                "Detection Type",
                "Anomaly Score",
                "Alert Status"
            ])

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            filename,
            detection_type,
            anomaly_score,
            alert_status
        ])

    print("Security event logged successfully!")


if __name__ == "__main__":
    log_event(
        "test_01.wav",
        "Suspicious",
        0.85,
        "Alert Generated"
    )
