# OBS shot list (record after training ends and the project session allows Unreal)

Save as MP4 in `presentation/clips/` then run `scripts/build_deck.py` again; slides 12-14 embed them.
Optional poster frames: `presentation/shots/clip_<n>*.png`.

| Clip | File name | What to record | Length |
|---|---|---|---|
| 1 | `demo_video.mp4` | Window capture of Unreal (left) + dashboard `--live` (right), full mission until 3 victims confirmed | 60-90 s |
| 2 | `clip_2_cameras.mp4` | Dashboard "Drone cameras" tab while a victim is confirmed | 30-45 s |
| 3 | `clip_3_fastenv.mp4` | Dashboard "FastEnv live" tab, Play at 4x on one tuning seed to the final line | 45-60 s |

OBS: Scene with two Window Capture sources (Unreal, dashboard); 1280x720, 30 fps, MP4 (Settings > Output > Recording Format).
Clip 3 needs no Unreal and can be recorded now (training uses RAM: wait until memory is free).
