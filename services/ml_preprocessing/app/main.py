import time
from app.worker import run_worker


def main() -> None:
    print("ml-preprocessing worker ready", flush=True)

    while True:
        print("ml-preprocessing heartbeat", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    run_worker()
