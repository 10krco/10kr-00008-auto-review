import time
from retry import delay


def reschedule(task):
    time.sleep(delay(task.attempt))
    task.enqueue()
