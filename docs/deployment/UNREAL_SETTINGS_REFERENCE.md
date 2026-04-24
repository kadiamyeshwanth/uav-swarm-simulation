# 🎮 UNREAL ENGINE SETTINGS — EXACT VALUES TO COPY

**Use this as a reference to verify your Unreal Project Settings match exactly.**

---

## 📍 Where to Find These Settings

```
Unreal Editor Menu
  └─ Edit → Project Settings
     └─ Search: "Physics"
```

---

## ✅ EXACT SETTINGS TO CONFIGURE

### 1️⃣ **Enable Physics Substepping** (CRITICAL)

**Search:** `Enable Physics Substepping`  
**Location:** Engine → Physics

| Setting | Current | **Change To** | Status |
|---------|---------|---|--------|
| Enable Physics Substepping | (varies) | ✅ **TRUE** | 🔴 DO THIS |

---

### 2️⃣ **Max Substep Delta Time** (CRITICAL)

**Search:** `Max Substep Delta Time`  
**Location:** Engine → Physics

| Setting | Current | **Change To** | Unit |
|---------|---------|---|------|
| Max Substep Delta Time | (default) | **0.008** | seconds |

**Why:** 0.008 seconds = 8 milliseconds per physics substep  
Smaller substeps = smoother, more accurate physics

---

### 3️⃣ **Max Substeps** (CRITICAL)

**Search:** `Max Substeps`  
**Location:** Engine → Physics

| Setting | Current | **Change To** | Notes |
|---------|---------|---|-------|
| Max Substeps | (default) | **6** | Must not exceed 6 |

**Why:** 6 substeps per frame = good balance between accuracy and performance

---

### 4️⃣ **Physics Simulation Speed**

**Search:** `Physics Simulation Speed Factor`  
**Location:** Engine → Physics → General

| Setting | Current | **Change To** |
|---------|---------|---|
| Physics Simulation Speed Factor | (default) | **1.0** |

---

### 5️⃣ **Default Gravity**

**Search:** `Default Gravity Z`  
**Location:** Engine → Physics → World

| Setting | Current | **Change To** | Unit |
|---------|---------|---|------|
| Default Gravity Z | (varies) | **-9.81** | m/s² |

**Why:** Standard Earth gravity = realistic drone physics

---

### 6️⃣ **Collision Detection** (Recommended)

**Search:** `Enable CCD`  
**Location:** Engine → Physics → Collision

| Setting | Current | **Change To** |
|---------|---------|---|
| Enable CCD by Default | (varies) | ✅ **TRUE** |

**Why:** Prevents drones from clipping through objects

---

### 7️⃣ **Body Friction Settings** (Optional but Recommended)

**Search:** `Character Movement`  
**Location:** Engine → Campaign (if using SimpleFlight)

| Setting | Current | **Change To** |
|---------|---------|---|
| Friction Scale | (default) | **0.5** |
| Falling Lateral Friction | (default) | **0.5** |

---

## 📸 VISUAL CHECKLIST

When you open Project Settings → Physics, you should see:

```
☑ Enable Physics Substepping .................... ✅ CHECKED
├─ Max Substep Delta Time ...................... 0.008
├─ Max Substeps ............................... 6
└─ Enable Framerate Locked Substeps ........... ☐ UNCHECKED

Physics Simulation Speed Factor ............... 1.0

Default Gravity Z ............................. -9.81

Collision Settings:
├─ Enable CCD by Default ...................... ✅ CHECKED
└─ Accurate Collision with Rotated Box ....... ✅ CHECKED
```

---

## 🔄 AFTER CHANGING SETTINGS

**IMPORTANT:** You must do this after changing settings:

### **Step 1: Save**
```
File → Save Project Settings (or Ctrl+S)
```

### **Step 2: Close Unreal**
```
Completely exit Unreal Editor
```

### **Step 3: Clear Cache**
```
Delete the cache folder:
  Windows: YourProject/Intermediate/DerivedDataCache/
  
This forces Unreal to recalculate physics with new settings
```

### **Step 4: Reopen**
```
Reopen Unreal Editor / AirSim
Physics changes will now be active
```

---

## 🆚 BEFORE vs AFTER

### **Physics Settings BEFORE (Default)**
```
❌ Enable Physics Substepping: FALSE
❌ Max Substeps: 1 (no substepping)
❌ Max Substep Delta Time: 0.033 (one frame, ~30Hz)
❌ Default Gravity Z: -980 (in cm/s², not m/s²)
Result: Unstable, jittery drone motion
```

### **Physics Settings AFTER (Tuned)**
```
✅ Enable Physics Substepping: TRUE
✅ Max Substeps: 6
✅ Max Substep Delta Time: 0.008 (8ms substeps)
✅ Default Gravity Z: -9.81 (m/s²)
Result: Smooth, stable drone motion
```

---

## 🐛 TROUBLESHOOTING: VERIFY SETTINGS TOOK EFFECT

### **Check 1: Did settings save?**
```
Unreal Editor → Edit → Project Settings
Search: "Max Substeps"
Should show: 6
```

### **Check 2: Did you restart Unreal?**
```
Completely close and reopen Unreal Editor
(Not just reloading the level, full restart)
```

### **Check 3: Did you clear cache?**
```
Delete: YourProject/Intermediate/DerivedDataCache/
Then restart Unreal
```

### **Check 4: Check AirSim settings.json**
```
Documents/AirSim/settings.json should exist
Should contain:
  "linear_damping": 0.2
  "angular_damping": 0.7
```

---

## 📋 COMPLETE SETTINGS.JSON VALUES

Here are the values in your `AirSim_settings.json` that work with these Unreal settings:

```json
{
  "PhysicsEngine": "FastPhysicsEngine",
  "Vehicles": {
    "Drone1": {
      "SimpleFlight": {
        "PhysicsConfig": {
          "linear_damping": 0.2,
          "angular_damping": 0.7
        },
        "PositionController": {
          "P": 0.08,
          "I": 0.02,
          "D": 0.08
        },
        "AngleLevelController": {
          "P": 3.8,
          "I": 0.1,
          "D": 0.12
        },
        "VelocityController": {
          "P": 0.15,
          "I": 0.015,
          "D": 0.05
        }
      }
    }
  }
}
```

**These PID values are optimized to work with Unreal physics substepping.**

---

## ✨ WHAT HAPPENS WHEN EVERYTHING IS CONFIGURED CORRECTLY

| Behavior | Before | After |
|----------|--------|-------|
| **Drone Hover** | Oscillates, wobbles | Stable, smooth |
| **Movement** | Jittery, flickering | Fluid, continuous |
| **Acceleration** | Abrupt, jerky | Smooth ramp-up |
| **Rotation** | Snappy, overshoot | Smooth, damped |
| **Approach Victim** | Unstable heading | Precise alignment |
| **Overall Feel** | Amateur physics | Professional, smooth |

---

## 🎯 ONE-LINE SUMMARY

**Enable Physics Substepping with 6 max substeps of 0.008s each** → Smooth drone movement guaranteed ✅

---

## ❓ FAQ

**Q: Do I need to configure Every Single setting?**  
A: Only the 3 marked **CRITICAL** are absolutely necessary:
- Enable Physics Substepping = TRUE
- Max Substep Delta Time = 0.008
- Max Substeps = 6

The others help but are optional.

**Q: What if I can't find these settings?**  
A: Make sure you're searching in "Project Settings" not "Editor Preferences"
- Edit → **Project Settings** ← This one
- Edit → Editor Preferences ← Not this

**Q: Will changing physics settings affect my training?**  
A: Yes, but for the BETTER. Training will converge faster with stable physics.

**Q: Do I need to retrain after these changes?**  
A: You can continue with existing model. It will adapt to the new stable physics.

**Q: How do I know if physics substepping is working?**  
A: If drone movement is smooth (not flickering) in AirSim viewport.

---

## ✅ YOU'RE READY!

Once you've made these settings changes:

1. Restart Unreal completely
2. Copy `AirSim_settings.json` to `Documents/AirSim/`
3. Restart AirSim simulator
4. Run: `python training/train_mha.py`

**Expected result:** Zero flickering, smooth drone movement throughout simulation ✅

