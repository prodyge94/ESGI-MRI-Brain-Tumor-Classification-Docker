import time


def main() -> None:
    print("model-training worker ready", flush=True)

    while True:
        print("model-training heartbeat", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
