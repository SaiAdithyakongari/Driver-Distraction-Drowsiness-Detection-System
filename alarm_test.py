from utils.alarm_manager import AlarmManager
import time

print("Starting alarm test...")

alarm = AlarmManager()

print("Siren should start now...")
alarm.start_alarm()

time.sleep(5)

print("Stopping siren...")
alarm.stop_alarm()

print("Alarm test completed.")