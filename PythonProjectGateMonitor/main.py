# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.


import subprocess
import time

def sound_alert():
    subprocess.Popen(["afplay", "alert_sound.mp3"])

for _ in range (5):
    sound_alert()
    time.sleep(8)
