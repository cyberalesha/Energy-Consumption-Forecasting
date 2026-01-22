import requests


def trigger_error_alert():
    for i in range(100):
        try:
            requests.post("http://localhost:8000/predict", json=[{}])
        except requests.RequestException:
            pass


if __name__ == "__main__":
    trigger_error_alert()
