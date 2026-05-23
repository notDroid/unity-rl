# Floor Is Lava — Unity RL Environment Guide

> **Handoff document** — keep this file updated as the working memory for this project. Future Claude sessions should read this first. All current state, decisions, and next steps live here.
>
> **Instructions for future Claude sessions**: Read this entire file before doing anything. Check `Current Status` and `Next Steps` sections first. The binary is at `/Users/ssongirk/Projects/unity-rl/FloorIsLavaBinary.app`. All Python-side files are already in the repo. The Unity project is separate (not in this repo).

---

## Current Status (last updated: 2026-05-23)

- Unity scene: **built and tested** — heuristic (WASD) confirmed working
- Binary: **built** at `/Users/ssongirk/Projects/unity-rl/FloorIsLavaBinary.app`
- Python side: **fully set up** — env wrapper, curriculum transform, configs all in place
- `rlkit` installed in `mlagents` conda env via `pip install -e rlkit`
- **Blocker resolved**: binary was built with `Behavior Type = Heuristic Only` — needs to be `Default` for Python training. User is rebuilding.

## Next Steps

1. In Unity: set `Behavior Parameters > Behavior Type = Default`, rebuild binary (overwrite existing)
2. Verify obs dimension:
   ```bash
   conda activate mlagents
   conda run -n mlagents python -c "
   from rlkit.envs import UnityEnv
   env = UnityEnv('FloorIsLava', path='/Users/ssongirk/Projects/unity-rl/FloorIsLavaBinary.app', graphics=False)
   print(env.observation_spec)
   env.close()
   "
   ```
3. Update `dim:` in `configs/env/floorlava_curriculum.yaml` if it differs from 58
4. Start training:
   ```bash
   conda activate mlagents
   python run_experiment.py -cn floorlava_ppo \
     run_name=run1 \
     env.params.path=/Users/ssongirk/Projects/unity-rl/FloorIsLavaBinary.app
   ```

---

## Key Decisions & Notes

- **`moveSpeed = 2f`** (was 5f — too fast); agent cannot adjust velocity mid-air (ground-only force)
- **Lateral variance**: `Random.Range(-gapRange * 0.8f, gapRange * 0.8f)` — was 0.3f, too narrow
- **Z variance**: `t = (i+1) * stepDist + Random.Range(-stepDist * 0.3f, stepDist * 0.3f)` — platforms vary along path too
- **Curriculum**: automatic via `EnvironmentParametersChannel` — `difficulty` (0→1) sent from Python to Unity each episode. Ramps up when rolling avg reward > threshold. Unity reads it via `Academy.Instance.EnvironmentParameters.GetWithDefault("difficulty", difficulty)` in `PlatformArea.ResetArea()`
- **DecisionRequester**: must be added to Agent — without it Heuristic/OnActionReceived never fire
- **Behavior Type**: must be `Default` in built binary, `Heuristic Only` only for manual testing in editor
- **`rb.velocity`** not `rb.linearVelocity` — project uses Unity 2022.3 LTS (linearVelocity is 2023.2+ only)
- **`rlkit`** must be installed: `conda run -n mlagents pip install -e rlkit` from repo root

---

A step-by-step guide to building the Unity "Floor Is Lava" game and training a model using this repository.

**Goal**: Train an agent to jump across randomized middle platforms from a fixed start to a fixed end platform, avoiding lava.

---

## Unity Version Notes

| Version | Status | Recommendation |
|---------|--------|----------------|
| **2022.3 LTS** | Long-Term Support (actively maintained) | Best for stability and production use |
| **2023.2** | Non-LTS feature release | Fine for new projects; more up to date but no LTS guarantee |
| Unity 6 (6000.x) | Current major release | Requires ML-Agents 3.0+ — incompatible with this repo's `mlagents==1.1.0` |

**Use Unity 2022.3 LTS or 2023.2** with this repo. Unity 6 requires upgrading the Python ML-Agents stack beyond what this repo currently supports.

### Unity 2023.2 — Key Differences from 2022.3

- `Rigidbody.linearVelocity` is the preferred API (replaces `Rigidbody.velocity`, which is deprecated in 2023.2+). The scripts below already use `linearVelocity`.
- `Rigidbody.maxLinearVelocity` is a new property for capping physics speed — useful for agents that learn extreme forces.
- No breaking changes to the ML-Agents C# API between 2022.3 and 2023.2.

---

## Prerequisites

- [Unity Hub](https://unity.com/download)
- **Unity Editor 2022.3 LTS** or **2023.2** (install via Unity Hub — include your platform's Build Support module)
- This repo set up per `install.sh` (`conda activate mlagents`)

---

## Unity Setup

### 1. Create the Project

Unity Hub → **New Project** → **3D Core** → name it `FloorIsLava`

### 2. Add ML-Agents Package

**Window → Package Manager → + → Add package by name:**

```
com.unity.ml-agents
```

Use version **1.1.0** — this must match the Python `mlagents==1.1.0` package in this repo. The Unity and Python package versions must always match.

> **Do not use com.unity.ml-agents 2.x, 3.x, or 4.x** — these require newer Python mlagents versions and ml-agents 3.0+ switched the inference backend from Barracuda to Sentis, which would require significant changes to this repo.

---

## Scene Layout

Build this hierarchy in the Unity **Hierarchy** panel:

```
FloorIsLavaArea               <- Empty GameObject, holds PlatformArea.cs
├── Lava                      (Plane,   scale 20x1x20,  y=0,    red material)
├── Platform_Start            (Cube,    scale 3x0.5x3,  y=0.25, grey) [tag: Platform]
├── Platform_End              (Cube,    scale 3x0.5x3,  y=0.25, grey) [tag: Platform]
│   └── GoalZone              (Cube,    scale 2x2x2,    isTrigger, invisible)
├── Platform_1                (Cube,    scale 2x0.5x2,  y=0.25, grey) [tag: Platform]
├── Platform_2                (Cube,    scale 2x0.5x2,  y=0.25, grey) [tag: Platform]
├── Platform_3                (Cube,    scale 2x0.5x2,  y=0.25, grey) [tag: Platform]
└── Agent                     (Capsule, y=2)
```

**Setup notes:**

- Place `Platform_Start` and `Platform_End` on opposite sides of the lava (e.g. z=-7 and z=+7).
- Middle platforms start anywhere — `PlatformArea` will reposition them each episode.
- Tag all platforms as `Platform` and the lava as `Lava` (Unity Tag system).
- Create a `Ground` layer and assign it to all platform cubes.
- Add a **Rigidbody** to the Agent capsule — freeze X and Z rotation.
- `GoalZone`: child of `Platform_End`, box collider with **Is Trigger** checked, scale it to sit just above the platform surface. Make it invisible by disabling its Mesh Renderer.

**Physics constraint reminder** — based on `jumpForce=7` and `moveSpeed=5`, Unity default gravity:

```
max air time  = 2 * 7 / 9.81 ≈ 1.43s
max horizontal reach ≈ 5 * 1.43 ≈ 7.1 units   → safe max gap: ~4.5 units
max vertical rise   = 7² / (2 * 9.81) ≈ 2.5u  → safe height variance: ±1.5 units
```

---

## C# Scripts

Create four scripts in `Assets/Scripts/`.

---

### `PlatformArea.cs`

Owns platform references and randomizes middle platforms each episode along the start→end axis.

```csharp
using UnityEngine;

public class PlatformArea : MonoBehaviour
{
    [Header("Fixed Platforms")]
    public Transform startPlatform;
    public Transform endPlatform;
    public Transform[] middlePlatforms;

    [Header("Physics Layer")]
    public LayerMask groundLayer;

    [Header("Generation Constraints")]
    [Range(0f, 1f)] public float difficulty = 0f;  // ramp up between training phases
    public float minGap = 2f;
    public float maxGap = 4.5f;
    public float maxHeightVariance = 1.5f;
    public float baselineY = 0.25f;

    public void ResetArea()
    {
        float gapRange    = Mathf.Lerp(minGap, maxGap, difficulty);
        float heightRange = Mathf.Lerp(0f, maxHeightVariance, difficulty);

        Vector3 start = startPlatform.localPosition;
        Vector3 end   = endPlatform.localPosition;
        Vector3 dir   = (end - start).normalized;
        float totalDist = Vector3.Distance(start, end);
        float stepDist  = totalDist / (middlePlatforms.Length + 1);

        for (int i = 0; i < middlePlatforms.Length; i++)
        {
            float t             = (i + 1) * stepDist + Random.Range(-stepDist * 0.3f, stepDist * 0.3f);
            float lateralOffset = Random.Range(-gapRange * 0.8f, gapRange * 0.8f);
            float heightOffset  = Random.Range(-heightRange, heightRange);

            Vector3 basePos = start + dir * t;
            Vector3 lateral = Vector3.Cross(dir, Vector3.up) * lateralOffset;

            middlePlatforms[i].localPosition = new Vector3(
                basePos.x + lateral.x,
                Mathf.Clamp(baselineY + heightOffset, baselineY - maxHeightVariance, baselineY + maxHeightVariance),
                basePos.z + lateral.z
            );
        }
    }
}
```

---

### `FloorIsLavaAgent.cs`

The main ML-Agents agent. Observes goal direction, velocity, and grounded state. Uses progress-based reward shaping toward the end platform.

```csharp
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;

public class FloorIsLavaAgent : Agent
{
    [Header("Movement")]
    public float moveSpeed = 5f;
    public float jumpForce = 7f;

    [Header("References")]
    public PlatformArea area;

    private Rigidbody rb;
    private bool isGrounded;
    private bool hasJumped;
    private float prevDistToGoal;

    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();
    }

    public override void OnEpisodeBegin()
    {
        area.ResetArea();

        Transform start = area.startPlatform;
        transform.localPosition = new Vector3(
            start.localPosition.x,
            start.localPosition.y + 1.5f,
            start.localPosition.z
        );
        // linearVelocity is the preferred API in Unity 2023.2+
        // (replaces the deprecated Rigidbody.velocity)
        rb.linearVelocity  = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        hasJumped = false;
        prevDistToGoal = Vector3.Distance(transform.localPosition, area.endPlatform.localPosition);
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        Transform end  = area.endPlatform;
        Transform next = GetNextPlatform();

        // Agent state (7)
        sensor.AddObservation(transform.localPosition);  // position (3)
        sensor.AddObservation(rb.linearVelocity);        // velocity (3)
        sensor.AddObservation(isGrounded ? 1f : 0f);    // grounded (1)

        // Goal info (7)
        Vector3 toEnd = end.localPosition - transform.localPosition;
        sensor.AddObservation(toEnd.normalized);                               // direction to goal (3)
        sensor.AddObservation(toEnd.magnitude);                                // distance to goal (1)
        sensor.AddObservation(next.localPosition - transform.localPosition);   // next platform rel pos (3)

        // Total manual observations: 14
        // Ray Perception Sensor 3D component adds raycast observations on top of this
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        float moveX = actions.ContinuousActions[0];
        float moveZ = actions.ContinuousActions[1];
        float jump  = actions.ContinuousActions[2];

        rb.AddForce(new Vector3(moveX, 0, moveZ) * moveSpeed, ForceMode.VelocityChange);

        if (jump > 0.5f && isGrounded && !hasJumped)
        {
            rb.AddForce(Vector3.up * jumpForce, ForceMode.Impulse);
            hasJumped = true;
        }

        // Progress shaping: reward for closing distance to goal each step
        float currDist = Vector3.Distance(transform.localPosition, area.endPlatform.localPosition);
        AddReward((prevDistToGoal - currDist) * 0.5f);
        prevDistToGoal = currDist;

        // Tiny survival bonus to discourage suiciding
        AddReward(0.001f);
    }

    // Called by LavaTile
    public void TouchedLava()
    {
        AddReward(-1f);
        EndEpisode();
    }

    // Called by EndPlatformTrigger
    public void ReachedGoal()
    {
        AddReward(5f);
        EndEpisode();
    }

    // Manual control for testing before training
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var actions = actionsOut.ContinuousActions;
        actions[0] = Input.GetAxis("Horizontal");
        actions[1] = Input.GetAxis("Vertical");
        actions[2] = Input.GetKey(KeyCode.Space) ? 1f : 0f;
    }

    private void FixedUpdate()
    {
        isGrounded = Physics.Raycast(transform.position, Vector3.down, 1.1f, area.groundLayer);
        if (isGrounded) hasJumped = false;

        if (transform.localPosition.y < -5f)
        {
            AddReward(-1f);
            EndEpisode();
        }
    }

    // Returns the nearest middle platform that is still ahead of the agent along the
    // start->end axis. Falls back to the end platform if all are behind the agent.
    private Transform GetNextPlatform()
    {
        Transform start  = area.startPlatform;
        Transform end    = area.endPlatform;
        Vector3   dir    = (end.localPosition - start.localPosition).normalized;
        float agentProg  = Vector3.Dot(transform.localPosition - start.localPosition, dir);

        Transform best    = end;
        float     bestDist = float.MaxValue;

        foreach (var p in area.middlePlatforms)
        {
            float pProg = Vector3.Dot(p.localPosition - start.localPosition, dir);
            if (pProg > agentProg)
            {
                float dist = Vector3.Distance(transform.localPosition, p.position);
                if (dist < bestDist)
                {
                    bestDist = dist;
                    best     = p;
                }
            }
        }

        return best;
    }
}
```

---

### `LavaTile.cs`

Ends the episode when the agent touches the lava.

```csharp
using UnityEngine;

public class LavaTile : MonoBehaviour
{
    private void OnCollisionEnter(Collision col)
    {
        FloorIsLavaAgent agent = col.gameObject.GetComponent<FloorIsLavaAgent>();
        if (agent != null)
            agent.TouchedLava();
    }
}
```

---

### `EndPlatformTrigger.cs`

Attach this to the `GoalZone` child of `Platform_End`.

```csharp
using UnityEngine;

public class EndPlatformTrigger : MonoBehaviour
{
    private void OnTriggerEnter(Collider col)
    {
        FloorIsLavaAgent agent = col.GetComponent<FloorIsLavaAgent>();
        if (agent != null)
            agent.ReachedGoal();
    }
}
```

---

## Agent Configuration

Select the **Agent** object in the Inspector and add:

| Component | Settings |
|-----------|----------|
| `FloorIsLavaAgent` | Area → `FloorIsLavaArea` |
| `Ray Perception Sensor 3D` | Rays Per Direction: **5**, Max Ray Degrees: **70**, Ray Length: **10**, Detectable Tags: `Platform`, `Lava` |
| `Behavior Parameters` | Behavior Name: `FloorIsLava`, Vector Obs Size: **14**, Continuous Actions: **3**, Discrete Actions: **0** |

Select `FloorIsLavaArea` and add `PlatformArea`:
- Start Platform → `Platform_Start`
- End Platform → `Platform_End`
- Middle Platforms → `[Platform_1, Platform_2, Platform_3]`
- Ground Layer → `Ground`

Add `LavaTile` to the **Lava** plane.
Add `EndPlatformTrigger` to the **GoalZone** child of `Platform_End`.

---

## Curriculum: Ramping Difficulty

`PlatformArea.difficulty` (0→1) scales the gap and height variance. Increase it manually between training phases once the agent plateaus:

| Phase | Difficulty | Gap | Height Variance | Description |
|-------|-----------|-----|-----------------|-------------|
| 1 | 0.0 | 2.0u | 0.0u | One short jump, flat — agent learns to jump at all |
| 2 | 0.4 | 3.0u | 0.6u | Moderate gaps, slight height change |
| 3 | 0.7 | 3.8u | 1.0u | Longer jumps with real height variance |
| 4 | 1.0 | 4.5u | 1.5u | Full difficulty — near max jump range |

Change `difficulty` in the Inspector between runs, or wire it up via `EnvironmentParametersChannel` for programmatic control.

---

## Build the Binary

**IMPORTANT**: Before building, make sure `Behavior Parameters > Behavior Type = Default` on the Agent. Heuristic Only breaks Python training.

**File → Build Settings → select your platform → Build**

Binary is at: `/Users/ssongirk/Projects/unity-rl/FloorIsLavaBinary.app`

---

## Python Side (already added to this repo)

The following files have been added:

| File | Purpose |
|------|---------|
| `rlkit/src/rlkit/envs/floorlava.py` | TorchRL env wrapper + curriculum env factory |
| `rlkit/src/rlkit/envs/transforms/curriculum.py` | CurriculumTransform — auto-ramps difficulty |
| `configs/env/floorlava.yaml` | Base env config |
| `configs/env/floorlava_curriculum.yaml` | Curriculum env config (used for training) |
| `configs/experiment/floorlava/floorlava_ppo.yaml` | PPO training hyperparameters |
| `FloorIsLavaAgent.cs` | Latest C# agent script (copy into Unity) |

`FloorIsLava` and `FloorIsLavaCurriculum` are both registered in `rlkit/src/rlkit/envs/envs.py`.

**Note**: `rlkit` must be installed before running anything: `conda run -n mlagents pip install -e rlkit`

### Verify Observation Dimension

Total observations = 14 manual + raycast sensor output.

With the recommended Ray Perception Sensor settings (5 rays/direction, 2 detectable tags):
- Total rays: `2*5 + 1 = 11`
- Values per ray: `n_tags + 2 = 4`
- Ray obs total: `11 * 4 = 44`
- **Expected total: 14 + 44 = 58**

Verify after building:

```python
from rlkit.envs import UnityEnv

env = UnityEnv("FloorIsLava", path="/path/to/FloorIsLava.app", graphics=False)
print(env.observation_spec)
env.close()
```

Update `dim:` in `configs/env/floorlava.yaml` if it differs.

---

## Training

```bash
conda activate mlagents

python run_experiment.py -cn floorlava_ppo \
  run_name=run1 \
  env.params.path=/Users/ssongirk/Projects/unity-rl/FloorIsLavaBinary.app
```

Watch for `[Curriculum] difficulty -> X.XX` in the logs — this confirms the automatic curriculum is working.

---

## Evaluation

```bash
python play.py FloorIsLava ppo conf1 run1 --graphics --env_path /Users/ssongirk/Projects/unity-rl/FloorIsLavaBinary.app
```

---

## Reward Design Summary

| Event | Reward |
|-------|--------|
| Each step survived | +0.001 |
| Progress toward goal (per step) | +(prev\_dist - curr\_dist) * 0.5 |
| Reaching end platform | +5.0 + episode end |
| Touching lava | -1.0 + episode end |
| Falling out of bounds (y < -5) | -1.0 + episode end |

---

## Upgrading Beyond mlagents 1.1.0

If you want to use Unity 6 or newer ML-Agents features (mixed discrete+continuous actions, Sentis inference backend, dynamic training areas), the upgrade path is:

- Python: `mlagents` 3.0+ (requires significant changes to this repo's TorchRL integration)
- Unity: `com.unity.ml-agents` 3.0+ (Sentis replaces Barracuda for inference)
- Retrain from scratch — model checkpoints are not compatible across major versions

Stick with `mlagents==1.1.0` + `com.unity.ml-agents 1.1.0` for now unless you plan to overhaul the training stack.
