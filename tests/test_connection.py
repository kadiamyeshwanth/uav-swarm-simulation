import sys
import asyncio

# Fix for Windows Python 3.8+
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import airsim

print("1. Connecting to AirSim on 127.0.0.1:41451...")
client = airsim.MultirotorClient(ip="127.0.0.1")

print("2. Pinging AirSim server (If this hangs, your Unreal Engine window is NOT the active window, or it is paused!)")
client.ping()

print("3. SUCCESS! Connection confirmed!")
