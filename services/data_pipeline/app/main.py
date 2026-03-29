import time


def main() -> None:
    print("data-pipeline worker ready", flush=True)

    while True:
        print("data-pipeline heartbeat", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
