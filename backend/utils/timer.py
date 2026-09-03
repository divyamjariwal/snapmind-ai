import time


class Timer:

    def __init__(self):
        self.start = None

    def start_timer(self):
        self.start = time.perf_counter()

    def stop_timer(self):
        return round(time.perf_counter() - self.start, 3)