import time
from app.worker import run_worker


def main() -> None:
    print("data-pipeline worker ready", flush=True)

    while True:
        print("data-pipeline heartbeat", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    run_worker()
