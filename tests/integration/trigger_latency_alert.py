import requests


def trigger_latency_alert():
    for i in range(100):
        try:
            payload = [
                {
                    "Date": "16/12/2006", "Time": "17:22:00",
                    "Global_active_power": 4.0, "Voltage": 234.0, "Global_reactive_power": 0.1,
                    "Global_intensity": 18.0, "Sub_metering_1": 0.0, "Sub_metering_2": 1.0, "Sub_metering_3": 17.0
                },
                {
                    "Date": "16/12/2006", "Time": "17:23:00",
                    "Global_active_power": 5.0, "Voltage": 234.5, "Global_reactive_power": 0.1,
                    "Global_intensity": 18.0, "Sub_metering_1": 0.0, "Sub_metering_2": 1.0, "Sub_metering_3": 17.0
                },
                {
                    "Date": "16/12/2006", "Time": "17:24:00",
                    "Global_active_power": 6.0, "Voltage": 234.0, "Global_reactive_power": 0.1,
                    "Global_intensity": 18.0, "Sub_metering_1": 0.0, "Sub_metering_2": 1.0, "Sub_metering_3": 17.0
                }
            ]
            requests.post("http://localhost:8000/predict", json=payload)
        except requests.RequestException as e:
            pass


if __name__ == "__main__":
    trigger_latency_alert()
